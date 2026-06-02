import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import yaml


PROJECT_DIR = Path(__file__).resolve().parent.parent


DEFAULT_CONFIG = {
    "data": {
        "repo_id": "lerobot/droid_100",
        "revision": None,
        "cache_dir": "data/hf_cache",
        "snapshot_dir": "data/droid_100_snapshot",
        "processed_dir": "data/processed",
        "features_dir": "data/features/clip_vit_base_patch32",
        "frames_path": "data/processed/frames.parquet",
        "tasks_path": "data/processed/tasks.json",
        "splits_path": "data/processed/splits.json",
        "image_keys": [
            "observation.images.exterior_image_1_left",
            "observation.images.exterior_image_2_left",
            "observation.images.wrist_image_left",
        ],
        "train_episode_start": 0,
        "train_episode_end": 80,
        "val_episode_start": 80,
        "val_episode_end": 90,
        "test_episode_start": 90,
        "test_episode_end": 100,
        "max_train_samples": None,
        "max_val_samples": None,
        "max_test_samples": None,
        "seed": 1337,
    },
    "features": {
        "clip_model_name": "openai/clip-vit-base-patch32",
        "feature_dim": 512,
        "batch_size": 128,
        "dtype": "float16",
        "image_size": 224,
        "overwrite": False,
    },
    "model": {
        "feature_dim": 512,
        "state_dim": 7,
        "action_dim": 7,
        "hidden_dim": 512,
        "n_layer": 4,
        "n_head": 8,
        "dropout": 0.1,
        "frames_per_sample": 4,
        "frame_stride": 2,
        "use_images": True,
        "use_state": True,
        "use_text": True,
        "use_gripper_bce": True,
        "gripper_loss_weight": 0.25,
    },
    "training": {
        "run_dir": "artifacts/runs/droid100_open_loop",
        "batch_size": 64,
        "gradient_accumulation_steps": 1,
        "max_steps": 1500,
        "learning_rate": 0.0003,
        "min_lr": 0.00003,
        "warmup_steps": 100,
        "weight_decay": 0.05,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_interval": 250,
        "eval_batches": 64,
        "checkpoint_interval": 250,
        "keep_last_checkpoints": 3,
        "num_workers": 0,
        "pin_memory": True,
        "dtype": "bfloat16",
        "compile": False,
        "seed": 1337,
    },
    "evaluation": {
        "split": "test",
        "batch_size": 128,
        "num_workers": 0,
        "max_batches": None,
        "num_examples": 32,
        "output_path": "reports/droid100_test_eval.json",
        "predictions_path": "reports/droid100_test_predictions.jsonl",
    },
}


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_raw_config(path):
    path = Path(path)
    text = path.read_text(encoding = "utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def parse_value(raw_value):
    try:
        return json.loads(raw_value)
    except ValueError:
        return raw_value


def apply_override(config, override):
    if "=" not in override:
        raise ValueError("Override must contain one key/value separator: %s" % override)
    dotted_key, raw_value = override.split("=", 1)
    parts = dotted_key.split(".")
    target = config
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = parse_value(raw_value)


def load_config(path = None, overrides = None):
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        deep_update(config, load_raw_config(path))
    for override in overrides or []:
        apply_override(config, override)
    return config


def namespace_from_dict(values):
    converted = {}
    for key, value in values.items():
        if isinstance(value, dict):
            converted[key] = namespace_from_dict(value)
        else:
            converted[key] = value
    return SimpleNamespace(**converted)


def model_config(config):
    return namespace_from_dict(config["model"])


def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(config, indent = 2, sort_keys = True), encoding = "utf-8")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload, indent = 2, sort_keys = True), encoding = "utf-8")


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding = "utf-8"))


def env_int(name, default):
    value = os.environ.get(name)
    return default if value is None else int(value)


def safe_name(value):
    return value.replace("/", "_").replace(".", "_").replace("-", "_")
