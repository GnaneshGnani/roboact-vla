import argparse
import json
import time

import torch
import tqdm
from torch.utils.data import DataLoader

from src.config import load_config
from src.config import project_path
from src.config import write_json
from src.dataset import RoboActFeatureDataset
from src.dataset import collate_samples
from src.diffusion_policy import ActionDiffusionScheduler
from src.diffusion_policy import DiffusionPolicy
from src.diffusion_policy import diffusion_loss
from src.diffusion_policy import first_action_metrics
from src.diffusion_policy import sample_action_chunks
from src.train import autocast_context


def parse_args():
    parser = argparse.ArgumentParser(description = "Evaluate a RoboAct diffusion policy checkpoint.")
    parser.add_argument("--config", type = str, default = "artifacts/runs/droid100_diffusion_policy/config.json")
    parser.add_argument("--checkpoint", type = str, default = "artifacts/runs/droid100_diffusion_policy/checkpoints/best.pt")
    parser.add_argument("--split", type = str, default = None)
    parser.add_argument("--name", type = str, default = None)
    parser.add_argument("--output-path", type = str, default = None)
    parser.add_argument("--predictions-path", type = str, default = None)
    parser.add_argument("--max-batches", type = int, default = None)
    parser.add_argument("--num-inference-steps", type = int, default = None)
    parser.add_argument("--mask-state", action = "store_true")
    parser.add_argument("--mask-video", action = "store_true")
    parser.add_argument("--mask-text", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def move_batch(batch, device):
    return {
        "video_features": batch["video_features"].to(device, non_blocking = True),
        "state": batch["state"].to(device, non_blocking = True),
        "action": batch["action"].to(device, non_blocking = True),
        "action_chunk": batch["action_chunk"].to(device, non_blocking = True),
        "text_feature": batch["text_feature"].to(device, non_blocking = True),
        "task_index": batch["task_index"].to(device, non_blocking = True),
        "global_index": batch["global_index"].to(device, non_blocking = True),
        "task_text": batch["task_text"],
    }


def apply_input_masks(batch, args):
    if args.mask_state:
        batch["state"] = torch.zeros_like(batch["state"])
    if args.mask_video:
        batch["video_features"] = torch.zeros_like(batch["video_features"])
    if args.mask_text:
        batch["text_feature"] = torch.zeros_like(batch["text_feature"])
    return batch


def add_task_metrics(bucket, task_index, metrics, loss, batch_size):
    task = bucket.setdefault(int(task_index), {
        "samples": 0,
        "loss": 0.0,
        "action_l1": 0.0,
        "continuous_l1": 0.0,
        "continuous_mse": 0.0,
        "gripper_accuracy": 0.0,
        "chunk_l1": 0.0,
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


def build_scheduler(config, device):
    diffusion_config = config.get("diffusion", {})
    scheduler = ActionDiffusionScheduler(
        num_train_timesteps = int(diffusion_config.get("num_train_timesteps", 64)),
        beta_start = float(diffusion_config.get("beta_start", 0.0001)),
        beta_end = float(diffusion_config.get("beta_end", 0.02)),
    )
    return scheduler.to(device)


def decode_first_action(prediction_chunk):
    prediction = prediction_chunk[:, 0, :]
    gripper = (prediction[:, -1:] > 0.5).float()
    return torch.cat([prediction[:, :-1], gripper], dim = -1)


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    eval_config = config["evaluation"]
    diffusion_config = config.get("diffusion", {})
    split = args.split or eval_config["split"]
    output_path = project_path(args.output_path or eval_config["output_path"])
    predictions_path = project_path(args.predictions_path or eval_config["predictions_path"])
    max_batches = args.max_batches if args.max_batches is not None else eval_config.get("max_batches")
    num_inference_steps = args.num_inference_steps or int(diffusion_config.get("num_eval_steps", 16))
    clip_sample = bool(diffusion_config.get("clip_sample", True))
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

    model = DiffusionPolicy(config).to(device)
    scheduler = build_scheduler(config, device)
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
        "chunk_l1": 0.0,
        "sampling_seconds": 0.0,
    }
    processed_batches = 0
    task_sums = {}
    examples = []
    num_examples = int(eval_config["num_examples"])

    predictions_path.parent.mkdir(parents = True, exist_ok = True)
    with predictions_path.open("w", encoding = "utf-8") as pred_handle:
        iterator = tqdm.tqdm(enumerate(loader), total = len(loader), desc = "Evaluating diffusion policy", unit = "batch")
        with torch.no_grad():
            for batch_index, batch in iterator:
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                raw_batch = batch
                batch = move_batch(batch, device)
                batch = apply_input_masks(batch, args)
                with autocast_context(device, config["training"].get("dtype", "bfloat16")):
                    loss = diffusion_loss(model, scheduler, batch, device)
                    start_time = time.time()
                    prediction_chunk = sample_action_chunks(
                        model,
                        scheduler,
                        batch,
                        num_inference_steps,
                        clip_sample,
                    )
                    sampling_seconds = time.time() - start_time
                metrics = first_action_metrics(prediction_chunk.float(), batch["action_chunk"].float())
                decoded = decode_first_action(prediction_chunk.float())
                batch_size = int(batch["action_chunk"].shape[0])

                sums["samples"] += batch_size
                sums["loss"] += float(loss.item()) * float(batch_size)
                sums["sampling_seconds"] += float(sampling_seconds)
                processed_batches += 1
                for key, value in metrics.items():
                    sums[key] += float(value.item()) * float(batch_size)

                for row_index in range(batch_size):
                    row_task = int(raw_batch["task_index"][row_index].item())
                    row_metrics = {
                        key: float(value.item()) for key, value in first_action_metrics(
                            prediction_chunk[row_index:row_index + 1].float(),
                            batch["action_chunk"][row_index:row_index + 1].float(),
                        ).items()
                    }
                    add_task_metrics(task_sums, row_task, row_metrics, float(loss.item()), 1)
                    record = {
                        "global_index": int(raw_batch["global_index"][row_index].item()),
                        "task_index": row_task,
                        "task_text": raw_batch["task_text"][row_index],
                        "target_action": [float(value) for value in batch["action"][row_index].cpu().tolist()],
                        "predicted_action": [float(value) for value in decoded[row_index].cpu().tolist()],
                        "target_action_chunk": [
                            [float(value) for value in row] for row in batch["action_chunk"][row_index].cpu().tolist()
                        ],
                        "predicted_action_chunk": [
                            [float(value) for value in row] for row in prediction_chunk[row_index].float().cpu().tolist()
                        ],
                    }
                    pred_handle.write(json.dumps(record, sort_keys = True) + "\n")
                    if len(examples) < num_examples:
                        examples.append(record)

    report = finalize_metrics(sums)
    report.pop("sampling_seconds", None)
    report["sampling_seconds_total"] = float(sums["sampling_seconds"])
    report["sampling_seconds_per_batch"] = float(sums["sampling_seconds"]) / max(1, processed_batches)
    report["sampling_steps"] = int(num_inference_steps)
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
