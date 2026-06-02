import argparse
import json

import torch

from src.config import load_config
from src.config import project_path
from src.dataset import RoboActFeatureDataset
from src.dataset import collate_samples
from src.model import RoboActPolicy
from src.model import decode_action_prediction


def parse_args():
    parser = argparse.ArgumentParser(description = "Run RoboAct-VLA inference for one prepared sample.")
    parser.add_argument("--config", type = str, default = "artifacts/runs/droid100_open_loop/config.json")
    parser.add_argument("--checkpoint", type = str, default = "artifacts/runs/droid100_open_loop/checkpoints/best.pt")
    parser.add_argument("--split", type = str, default = "test")
    parser.add_argument("--index", type = int, default = 0)
    parser.add_argument("--output-path", type = str, default = "reports/inference_example.json")
    return parser.parse_args()


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def move_batch(batch, device):
    return {
        "video_features": batch["video_features"].to(device),
        "state": batch["state"].to(device),
        "action": batch["action"].to(device),
        "text_feature": batch["text_feature"].to(device),
        "task_index": batch["task_index"].to(device),
        "global_index": batch["global_index"].to(device),
        "task_text": batch["task_text"],
    }


def main():
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RoboActFeatureDataset(config, args.split)
    sample = dataset[int(args.index)]
    batch = move_batch(collate_samples([sample]), device)
    model = RoboActPolicy(config).to(device)
    checkpoint = load_checkpoint(project_path(args.checkpoint))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.no_grad():
        prediction = model(batch["video_features"], batch["state"], batch["text_feature"])
    decoded = decode_action_prediction(prediction.float(), bool(config["model"].get("use_gripper_bce", True)))
    record = {
        "split": args.split,
        "index": int(args.index),
        "global_index": int(batch["global_index"][0].item()),
        "task_index": int(batch["task_index"][0].item()),
        "task_text": batch["task_text"][0],
        "target_action": [float(value) for value in batch["action"][0].cpu().tolist()],
        "predicted_action": [float(value) for value in decoded[0].cpu().tolist()],
    }
    output_path = project_path(args.output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    output_path.write_text(json.dumps(record, indent = 2, sort_keys = True), encoding = "utf-8")
    print(record)


if __name__ == "__main__":
    main()
