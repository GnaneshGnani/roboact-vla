import argparse
import json

import pandas as pd

from src.config import load_config
from src.config import project_path
from src.config import write_json


def parse_args():
    parser = argparse.ArgumentParser(description = "Inspect prepared DROID metadata.")
    parser.add_argument("--config", type = str, default = "configs/droid100_open_loop.yaml")
    parser.add_argument("--output-path", type = str, default = "reports/droid100_dataset_inspection.md")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def summarize_actions(frame_table):
    actions = frame_table["action"].tolist()
    action_frame = pd.DataFrame(actions)
    return {
        "mean": [float(value) for value in action_frame.mean().tolist()],
        "std": [float(value) for value in action_frame.std().tolist()],
        "min": [float(value) for value in action_frame.min().tolist()],
        "max": [float(value) for value in action_frame.max().tolist()],
    }


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    data_config = config["data"]
    frames_path = project_path(data_config["frames_path"])
    tasks_path = project_path(data_config["tasks_path"])
    splits_path = project_path(data_config["splits_path"])
    frame_table = pd.read_parquet(frames_path)
    tasks = json.loads(tasks_path.read_text(encoding = "utf-8"))
    splits = json.loads(splits_path.read_text(encoding = "utf-8"))

    episodes_per_task = frame_table.groupby("task_index")["episode_index"].nunique().sort_values(ascending = False)
    top_tasks = []
    for task_index, count in episodes_per_task.head(10).items():
        top_tasks.append({
            "task_index": int(task_index),
            "task": tasks.get(str(int(task_index)), "task %d" % int(task_index)),
            "episodes": int(count),
        })

    report = {
        "num_frames": int(len(frame_table)),
        "num_episodes": int(frame_table["episode_index"].nunique()),
        "num_tasks": int(len(tasks)),
        "split_rows": {name: len(indices) for name, indices in splits.items()},
        "episode_lengths": {
            "min": int(frame_table.groupby("episode_index").size().min()),
            "median": float(frame_table.groupby("episode_index").size().median()),
            "max": int(frame_table.groupby("episode_index").size().max()),
        },
        "action_summary": summarize_actions(frame_table),
        "top_tasks": top_tasks,
    }
    write_json(project_path("artifacts/dataset_inspection.json"), report)

    output_path = project_path(args.output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    lines = [
        "# DROID 100 Dataset Inspection",
        "",
        "- Frames: %d" % report["num_frames"],
        "- Episodes: %d" % report["num_episodes"],
        "- Tasks: %d" % report["num_tasks"],
        "- Split rows: train=%d, val=%d, test=%d" % (
            report["split_rows"]["train"],
            report["split_rows"]["val"],
            report["split_rows"]["test"],
        ),
        "- Episode length: min=%d, median=%.1f, max=%d" % (
            report["episode_lengths"]["min"],
            report["episode_lengths"]["median"],
            report["episode_lengths"]["max"],
        ),
        "",
        "## Top Tasks",
        "",
    ]
    for item in top_tasks:
        lines.append("- `%d`: %s (%d episodes)" % (item["task_index"], item["task"], item["episodes"]))
    output_path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    print(report)


if __name__ == "__main__":
    main()
