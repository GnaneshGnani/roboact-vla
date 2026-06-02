import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import project_path
from src.config import safe_name


def load_json(path):
    path = project_path(path)
    return json.loads(path.read_text(encoding = "utf-8"))


def stack_column(values, dtype):
    return np.stack([np.asarray(value, dtype = dtype) for value in values], axis = 0)


def load_task_features(path, feature_dim):
    task_path = project_path(path)
    if not task_path.exists():
        return {}, {}
    payload = np.load(task_path, allow_pickle = True)
    task_ids = payload["task_ids"].astype(np.int64).tolist()
    features = payload["features"].astype(np.float32)
    texts = payload["texts"].tolist()
    feature_map = {int(task_id): features[index] for index, task_id in enumerate(task_ids)}
    text_map = {int(task_id): str(texts[index]) for index, task_id in enumerate(task_ids)}
    return feature_map, text_map


class RoboActFeatureDataset(Dataset):
    def __init__(self, config, split):
        self.config = config
        self.split = split
        self.data_config = config["data"]
        self.model_config = config["model"]
        self.feature_dim = int(self.model_config["feature_dim"])
        self.frames_per_sample = int(self.model_config["frames_per_sample"])
        self.frame_stride = int(self.model_config["frame_stride"])
        self.action_horizon = int(self.model_config.get("action_horizon", 1))
        self.use_images = bool(self.model_config.get("use_images", True))
        self.use_text = bool(self.model_config.get("use_text", True))

        frame_table = pd.read_parquet(project_path(self.data_config["frames_path"]))
        splits = load_json(self.data_config["splits_path"])
        indices = splits[split]
        self.table = frame_table.iloc[indices].reset_index(drop = True)
        self.global_indices = self.table["global_index"].to_numpy(dtype = np.int64)
        self.episode_starts = self.table["episode_start_index"].to_numpy(dtype = np.int64)
        self.episode_ends = self.table["episode_end_index"].to_numpy(dtype = np.int64)
        self.task_indices = self.table["task_index"].to_numpy(dtype = np.int64)
        self.states = stack_column(self.table["observation.state"].tolist(), np.float32)
        self.actions = stack_column(self.table["action"].tolist(), np.float32)
        self.global_to_local = {
            int(global_index): index for index, global_index in enumerate(self.global_indices.tolist())
        }

        self.image_keys = list(self.data_config["image_keys"]) if self.use_images else []
        self.video_features = {}
        features_dir = project_path(self.data_config["features_dir"])
        for image_key in self.image_keys:
            path = features_dir / ("%s.npy" % safe_name(image_key))
            if not path.exists():
                raise FileNotFoundError("Missing feature file: %s" % path)
            self.video_features[image_key] = np.load(path, mmap_mode = "r")

        task_feature_path = features_dir / "task_features.npz"
        self.task_feature_map, self.task_text_map = load_task_features(task_feature_path, self.feature_dim)
        task_texts = load_json(self.data_config["tasks_path"])
        for key, value in task_texts.items():
            self.task_text_map.setdefault(int(key), value)

    def __len__(self):
        return len(self.table)

    def window_indices(self, index):
        current = int(self.global_indices[index])
        episode_start = int(self.episode_starts[index])
        indices = []
        for frame_position in range(self.frames_per_sample):
            offset = (self.frames_per_sample - 1 - frame_position) * self.frame_stride
            frame_index = max(episode_start, current - offset)
            indices.append(frame_index)
        return indices

    def image_window(self, index):
        if not self.use_images:
            return np.zeros((0, self.frames_per_sample, self.feature_dim), dtype = np.float32)
        indices = self.window_indices(index)
        windows = []
        for image_key in self.image_keys:
            windows.append(np.asarray(self.video_features[image_key][indices], dtype = np.float32))
        return np.stack(windows, axis = 0)

    def task_feature(self, task_index):
        feature = self.task_feature_map.get(int(task_index))
        if feature is None:
            return np.zeros((self.feature_dim,), dtype = np.float32)
        return np.asarray(feature, dtype = np.float32)

    def task_text(self, task_index):
        return self.task_text_map.get(int(task_index), "task %d" % int(task_index))

    def action_chunk(self, index):
        current = int(self.global_indices[index])
        episode_end = int(self.episode_ends[index])
        indices = []
        for offset in range(self.action_horizon):
            global_index = min(episode_end - 1, current + offset)
            indices.append(self.global_to_local.get(global_index, index))
        return self.actions[indices]

    def __getitem__(self, index):
        task_index = int(self.task_indices[index])
        return {
            "video_features": torch.from_numpy(self.image_window(index)),
            "state": torch.from_numpy(self.states[index]),
            "action": torch.from_numpy(self.actions[index]),
            "action_chunk": torch.from_numpy(self.action_chunk(index)),
            "text_feature": torch.from_numpy(self.task_feature(task_index)),
            "task_index": torch.tensor(task_index, dtype = torch.long),
            "global_index": torch.tensor(int(self.global_indices[index]), dtype = torch.long),
            "task_text": self.task_text(task_index),
        }


def collate_samples(samples):
    return {
        "video_features": torch.stack([sample["video_features"] for sample in samples], dim = 0),
        "state": torch.stack([sample["state"] for sample in samples], dim = 0),
        "action": torch.stack([sample["action"] for sample in samples], dim = 0),
        "action_chunk": torch.stack([sample["action_chunk"] for sample in samples], dim = 0),
        "text_feature": torch.stack([sample["text_feature"] for sample in samples], dim = 0),
        "task_index": torch.stack([sample["task_index"] for sample in samples], dim = 0),
        "global_index": torch.stack([sample["global_index"] for sample in samples], dim = 0),
        "task_text": [sample["task_text"] for sample in samples],
    }
