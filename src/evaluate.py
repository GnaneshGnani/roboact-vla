import argparse
import json

import torch
import tqdm
from torch.utils.data import DataLoader

from src.config import load_config
from src.config import project_path
from src.config import write_json
from src.dataset import RoboActFeatureDataset
from src.dataset import collate_samples
from src.model import RoboActPolicy
from src.model import action_loss
from src.model import action_metrics
from src.model import decode_action_prediction
from src.train import autocast_context
from src.train import move_batch


def parse_args():
    parser = argparse.ArgumentParser(description = "Evaluate a RoboAct-VLA checkpoint.")
    parser.add_argument("--config", type = str, default = "artifacts/runs/droid100_open_loop/config.json")
    parser.add_argument("--checkpoint", type = str, default = "artifacts/runs/droid100_open_loop/checkpoints/best.pt")
    parser.add_argument("--split", type = str, default = None)
    parser.add_argument("--name", type = str, default = None)
    parser.add_argument("--output-path", type = str, default = None)
    parser.add_argument("--predictions-path", type = str, default = None)
    parser.add_argument("--max-batches", type = int, default = None)
    parser.add_argument("--mask-state", action = "store_true")
    parser.add_argument("--mask-video", action = "store_true")
    parser.add_argument("--mask-text", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def add_task_metrics(bucket, task_index, metrics, loss, batch_size):
    task = bucket.setdefault(int(task_index), {
        "samples": 0,
        "loss": 0.0,
        "action_l1": 0.0,
        "continuous_l1": 0.0,
        "continuous_mse": 0.0,
        "gripper_accuracy": 0.0,
        "gripper_bce": 0.0,
    })
    task["samples"] += int(batch_size)
    task["loss"] += float(loss) * float(batch_size)
    for key, value in metrics.items():
        task[key] += float(value) * float(batch_size)


def finalize_metrics(sums):
    samples = max(1.0, float(sums["samples"]))
    result = {"samples": int(sums["samples"])}
    for key, value in sums.items():
        if key != "samples":
            result[key] = float(value) / samples
    return result


def apply_input_masks(batch, args):
    if args.mask_state:
        batch["state"] = torch.zeros_like(batch["state"])
    if args.mask_video:
        batch["video_features"] = torch.zeros_like(batch["video_features"])
    if args.mask_text:
        batch["text_feature"] = torch.zeros_like(batch["text_feature"])
    return batch


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    eval_config = config["evaluation"]
    split = args.split or eval_config["split"]
    output_path = project_path(args.output_path or eval_config["output_path"])
    predictions_path = project_path(args.predictions_path or eval_config["predictions_path"])
    max_batches = args.max_batches if args.max_batches is not None else eval_config.get("max_batches")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = RoboActFeatureDataset(config, split)
    loader = DataLoader(
        dataset,
        batch_size = int(eval_config["batch_size"]),
        shuffle = False,
        num_workers = int(eval_config["num_workers"]),
        pin_memory = True,
        collate_fn = collate_samples,
        persistent_workers = int(eval_config["num_workers"]) > 0,
    )

    model = RoboActPolicy(config).to(device)
    checkpoint = load_checkpoint(project_path(args.checkpoint))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    sums = {
        "samples": 0,
        "loss": 0.0,
        "action_l1": 0.0,
        "continuous_l1": 0.0,
        "continuous_mse": 0.0,
        "gripper_accuracy": 0.0,
        "gripper_bce": 0.0,
    }
    task_sums = {}
    examples = []
    num_examples = int(eval_config["num_examples"])
    model_config = config["model"]

    predictions_path.parent.mkdir(parents = True, exist_ok = True)
    with predictions_path.open("w", encoding = "utf-8") as pred_handle:
        iterator = tqdm.tqdm(enumerate(loader), total = len(loader), desc = "Evaluating", unit = "batch")
        with torch.no_grad():
            for batch_index, batch in iterator:
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                raw_batch = batch
                batch = move_batch(batch, device)
                batch = apply_input_masks(batch, args)
                with autocast_context(device, config["training"].get("dtype", "bfloat16")):
                    prediction = model(batch["video_features"], batch["state"], batch["text_feature"])
                    loss = action_loss(
                        prediction,
                        batch["action"],
                        bool(model_config.get("use_gripper_bce", True)),
                        float(model_config.get("gripper_loss_weight", 0.25)),
                    )
                metrics = action_metrics(prediction.float(), batch["action"], bool(model_config.get("use_gripper_bce", True)))
                batch_size = int(batch["action"].shape[0])
                decoded = decode_action_prediction(prediction.float(), bool(model_config.get("use_gripper_bce", True)))

                sums["samples"] += batch_size
                sums["loss"] += float(loss.item()) * float(batch_size)
                for key, value in metrics.items():
                    sums[key] += float(value.item()) * float(batch_size)

                for row_index in range(batch_size):
                    row_task = int(raw_batch["task_index"][row_index].item())
                    row_metrics = {
                        key: float(value.item()) for key, value in action_metrics(
                            prediction[row_index:row_index + 1].float(),
                            batch["action"][row_index:row_index + 1],
                            bool(model_config.get("use_gripper_bce", True)),
                        ).items()
                    }
                    row_loss = action_loss(
                        prediction[row_index:row_index + 1],
                        batch["action"][row_index:row_index + 1],
                        bool(model_config.get("use_gripper_bce", True)),
                        float(model_config.get("gripper_loss_weight", 0.25)),
                    )
                    add_task_metrics(task_sums, row_task, row_metrics, float(row_loss.item()), 1)
                    record = {
                        "global_index": int(raw_batch["global_index"][row_index].item()),
                        "task_index": row_task,
                        "task_text": raw_batch["task_text"][row_index],
                        "target_action": [float(value) for value in batch["action"][row_index].cpu().tolist()],
                        "predicted_action": [float(value) for value in decoded[row_index].cpu().tolist()],
                    }
                    pred_handle.write(json.dumps(record, sort_keys = True) + "\n")
                    if len(examples) < num_examples:
                        examples.append(record)

    report = finalize_metrics(sums)
    per_task = {}
    for task_index, values in task_sums.items():
        per_task[str(task_index)] = finalize_metrics(values)
    report.update({
        "name": args.name,
        "split": split,
        "checkpoint": str(project_path(args.checkpoint)),
        "dataset_rows": len(dataset),
        "input_masks": {
            "state": bool(args.mask_state),
            "video": bool(args.mask_video),
            "text": bool(args.mask_text),
        },
        "per_task": per_task,
        "examples": examples,
    })
    write_json(output_path, report)
    print(report)


if __name__ == "__main__":
    main()
