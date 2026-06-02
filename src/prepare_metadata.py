import argparse
import json
import random
from pathlib import Path

import pandas as pd
import tqdm

from src.config import load_config
from src.config import project_path
from src.config import write_json


def parse_args():
    parser = argparse.ArgumentParser(description = "Prepare DROID frame metadata and episode splits.")
    parser.add_argument("--config", type = str, default = "configs/droid100_open_loop.yaml")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def load_info(snapshot_dir):
    info_path = snapshot_dir / "meta" / "info.json"
    return json.loads(info_path.read_text(encoding = "utf-8"))


def load_tasks(snapshot_dir):
    tasks_path = snapshot_dir / "meta" / "tasks.parquet"
    jsonl_path = snapshot_dir / "meta" / "tasks.jsonl"
    if tasks_path.exists():
        tasks_df = pd.read_parquet(tasks_path)
    elif jsonl_path.exists():
        tasks_df = pd.read_json(jsonl_path, lines = True)
    else:
        return {}

    id_column = None
    for candidate in ["task_index", "task_id", "index", "id"]:
        if candidate in tasks_df.columns:
            id_column = candidate
            break
    text_column = None
    for candidate in ["task", "instruction", "language_instruction", "description", "text"]:
        if candidate in tasks_df.columns:
            text_column = candidate
            break

    if id_column is None:
        tasks_df = tasks_df.reset_index(names = "task_index")
        id_column = "task_index"
    use_index_text = False
    if text_column is None:
        use_index_text = True

    task_map = {}
    for index_value, row in tasks_df.iterrows():
        task_id = int(row[id_column])
        task_text = str(index_value) if use_index_text else str(row[text_column])
        if not task_text or task_text == "nan":
            task_text = "task %d" % task_id
        task_map[str(task_id)] = task_text
    return task_map


def read_frame_table(snapshot_dir):
    parquet_paths = sorted((snapshot_dir / "data").glob("**/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError("No data parquet files found under %s" % (snapshot_dir / "data"))
    tables = []
    for path in tqdm.tqdm(parquet_paths, desc = "Reading parquet shards", unit = "file"):
        table = pd.read_parquet(path)
        table["source_parquet"] = str(path.relative_to(snapshot_dir))
        tables.append(table)
    frame_table = pd.concat(tables, ignore_index = True)
    if "index" not in frame_table.columns:
        frame_table["index"] = list(range(len(frame_table)))
    frame_table = frame_table.sort_values("index").reset_index(drop = True)
    frame_table["global_index"] = frame_table["index"].astype("int64")
    return frame_table


def add_episode_bounds(frame_table):
    grouped = frame_table.groupby("episode_index")["global_index"]
    starts = grouped.transform("min")
    ends = grouped.transform("max")
    frame_table["episode_start_index"] = starts.astype("int64")
    frame_table["episode_end_index"] = ends.astype("int64")
    return frame_table


def select_episode_range(frame_table, start, end, max_samples, seed):
    mask = (frame_table["episode_index"] >= int(start)) & (frame_table["episode_index"] < int(end))
    indices = frame_table.index[mask].tolist()
    if max_samples is not None and int(max_samples) < len(indices):
        rng = random.Random(int(seed))
        indices = sorted(rng.sample(indices, int(max_samples)))
    return indices


def build_splits(frame_table, data_config):
    seed = int(data_config["seed"])
    return {
        "train": select_episode_range(
            frame_table,
            data_config["train_episode_start"],
            data_config["train_episode_end"],
            data_config.get("max_train_samples"),
            seed,
        ),
        "val": select_episode_range(
            frame_table,
            data_config["val_episode_start"],
            data_config["val_episode_end"],
            data_config.get("max_val_samples"),
            seed + 1,
        ),
        "test": select_episode_range(
            frame_table,
            data_config["test_episode_start"],
            data_config["test_episode_end"],
            data_config.get("max_test_samples"),
            seed + 2,
        ),
    }


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    data_config = config["data"]
    snapshot_dir = project_path(data_config["snapshot_dir"])
    processed_dir = project_path(data_config["processed_dir"])
    processed_dir.mkdir(parents = True, exist_ok = True)

    info = load_info(snapshot_dir)
    task_map = load_tasks(snapshot_dir)
    frame_table = add_episode_bounds(read_frame_table(snapshot_dir))
    if not task_map:
        task_ids = sorted(int(value) for value in frame_table["task_index"].unique().tolist())
        task_map = {str(task_id): "task %d" % task_id for task_id in task_ids}

    splits = build_splits(frame_table, data_config)
    frames_path = project_path(data_config["frames_path"])
    tasks_path = project_path(data_config["tasks_path"])
    splits_path = project_path(data_config["splits_path"])
    frames_path.parent.mkdir(parents = True, exist_ok = True)
    frame_table.to_parquet(frames_path, index = False)
    write_json(tasks_path, task_map)
    write_json(splits_path, splits)

    report = {
        "repo_id": data_config["repo_id"],
        "total_episodes": int(info.get("total_episodes", frame_table["episode_index"].nunique())),
        "total_frames": int(len(frame_table)),
        "total_tasks": int(len(task_map)),
        "fps": info.get("fps"),
        "image_keys": data_config["image_keys"],
        "split_rows": {name: len(indices) for name, indices in splits.items()},
        "episode_ranges": {
            "train": [int(data_config["train_episode_start"]), int(data_config["train_episode_end"])],
            "val": [int(data_config["val_episode_start"]), int(data_config["val_episode_end"])],
            "test": [int(data_config["test_episode_start"]), int(data_config["test_episode_end"])],
        },
    }
    write_json(project_path("artifacts/metadata_report.json"), report)
    print(report)


if __name__ == "__main__":
    main()
