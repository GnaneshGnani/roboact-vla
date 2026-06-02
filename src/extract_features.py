import argparse
import contextlib
import json
import os
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import tqdm
from torch.distributed import destroy_process_group
from torch.distributed import init_process_group
from transformers import CLIPModel
from transformers import CLIPTokenizerFast

from src.config import env_int
from src.config import load_config
from src.config import project_path
from src.config import safe_name
from src.config import write_json


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser(description = "Extract frozen CLIP features from DROID videos and task text.")
    parser.add_argument("--config", type = str, default = "configs/droid100_open_loop.yaml")
    parser.add_argument("--image-key", action = "append", default = None)
    parser.add_argument("--text-only", action = "store_true")
    parser.add_argument("--images-only", action = "store_true")
    parser.add_argument("--overwrite", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def setup_distributed():
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        init_process_group(backend = backend)
        rank = env_int("RANK", 0)
        local_rank = env_int("LOCAL_RANK", 0)
        world_size = env_int("WORLD_SIZE", 1)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return distributed, rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def cleanup_distributed(distributed):
    if distributed:
        destroy_process_group()


def barrier(distributed):
    if distributed:
        dist.barrier()


def autocast_context(device, dtype_name):
    if device.type != "cuda" or dtype_name == "float32":
        return contextlib.nullcontext()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return torch.autocast(device_type = "cuda", dtype = dtype_map.get(dtype_name, torch.float16))


def load_clip(model_name, device):
    model = CLIPModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
    return model, tokenizer


def preprocess_images(images, image_size, device):
    batch = torch.from_numpy(np.stack(images, axis = 0)).permute(0, 3, 1, 2).float()
    batch = batch / 255.0
    batch = F.interpolate(batch, size = (image_size, image_size), mode = "bicubic", align_corners = False)
    mean = CLIP_MEAN.to(batch.device)
    std = CLIP_STD.to(batch.device)
    batch = (batch - mean) / std
    return batch.to(device, non_blocking = True)


def encode_image_batch(model, images, image_size, device, dtype_name):
    pixel_values = preprocess_images(images, image_size, device)
    with torch.no_grad():
        with autocast_context(device, dtype_name):
            features = model.get_image_features(pixel_values = pixel_values)
    if hasattr(features, "pooler_output"):
        projection = getattr(model, "visual_projection", None)
        if projection is not None and features.pooler_output.shape[-1] == projection.in_features:
            pooled = features.pooler_output.to(dtype = projection.weight.dtype)
            features = projection(pooled)
        else:
            features = features.pooler_output
    if isinstance(features, tuple):
        features = features[0]
    features = F.normalize(features.float(), dim = -1)
    return features.detach().cpu().numpy().astype(np.float16)


def encode_texts(model, tokenizer, texts, device, dtype_name):
    tokens = tokenizer(
        texts,
        padding = True,
        truncation = True,
        max_length = 77,
        return_tensors = "pt",
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    with torch.no_grad():
        with autocast_context(device, dtype_name):
            features = model.get_text_features(**tokens)
    if hasattr(features, "pooler_output"):
        projection = getattr(model, "text_projection", None)
        if projection is not None and features.pooler_output.shape[-1] == projection.in_features:
            pooled = features.pooler_output.to(dtype = projection.weight.dtype)
            features = projection(pooled)
        else:
            features = features.pooler_output
    if isinstance(features, tuple):
        features = features[0]
    features = F.normalize(features.float(), dim = -1)
    return features.detach().cpu().numpy().astype(np.float16)


def feature_path(features_dir, image_key):
    return features_dir / ("%s.npy" % safe_name(image_key))


def read_json_if_exists(path):
    if path.exists():
        return json.loads(path.read_text(encoding = "utf-8"))
    return None


def video_paths(snapshot_dir, image_key):
    root = snapshot_dir / "videos" / image_key
    return sorted(root.glob("**/*.mp4"))


def extract_video_features(model, image_key, config, frame_count, device, rank):
    data_config = config["data"]
    feature_config = config["features"]
    snapshot_dir = project_path(data_config["snapshot_dir"])
    features_dir = project_path(data_config["features_dir"])
    features_dir.mkdir(parents = True, exist_ok = True)
    output_path = feature_path(features_dir, image_key)
    meta_path = output_path.with_suffix(".json")
    overwrite = bool(feature_config.get("overwrite", False))

    if output_path.exists() and meta_path.exists() and not overwrite:
        print("[skip] %s features already exist" % image_key, flush = True)
        return json.loads(meta_path.read_text(encoding = "utf-8"))

    paths = video_paths(snapshot_dir, image_key)
    if not paths:
        raise FileNotFoundError("No MP4 files found for image key %s" % image_key)

    feature_dim = int(feature_config["feature_dim"])
    batch_size = int(feature_config["batch_size"])
    image_size = int(feature_config["image_size"])
    dtype_name = feature_config.get("dtype", "float16")
    mmap = np.lib.format.open_memmap(output_path, mode = "w+", dtype = np.float16, shape = (frame_count, feature_dim))
    cursor = 0
    pending = []

    iterator = paths
    if rank == 0:
        iterator = tqdm.tqdm(paths, desc = "Videos %s" % image_key, unit = "file")
    for path in iterator:
        container = av.open(str(path))
        for frame in container.decode(video = 0):
            if cursor >= frame_count:
                break
            pending.append(frame.to_ndarray(format = "rgb24"))
            if len(pending) >= batch_size:
                encoded = encode_image_batch(model, pending, image_size, device, dtype_name)
                end = cursor + encoded.shape[0]
                mmap[cursor:end] = encoded
                cursor = end
                pending = []
        container.close()

    if pending:
        encoded = encode_image_batch(model, pending, image_size, device, dtype_name)
        end = min(frame_count, cursor + encoded.shape[0])
        mmap[cursor:end] = encoded[:end - cursor]
        cursor = end

    mmap.flush()
    if cursor != frame_count:
        raise RuntimeError("Decoded %d frames for %s, expected %d" % (cursor, image_key, frame_count))

    report = {
        "image_key": image_key,
        "feature_path": str(output_path),
        "num_frames": int(frame_count),
        "feature_dim": int(feature_dim),
        "dtype": "float16",
        "source_videos": [str(path.relative_to(snapshot_dir)) for path in paths],
    }
    write_json(meta_path, report)
    print("[done] %s features -> %s" % (image_key, output_path), flush = True)
    return report


def extract_task_features(model, tokenizer, config, device):
    data_config = config["data"]
    feature_config = config["features"]
    tasks_path = project_path(data_config["tasks_path"])
    features_dir = project_path(data_config["features_dir"])
    features_dir.mkdir(parents = True, exist_ok = True)
    output_path = features_dir / "task_features.npz"
    meta_path = features_dir / "task_features.json"
    overwrite = bool(feature_config.get("overwrite", False))

    if output_path.exists() and meta_path.exists() and not overwrite:
        print("[skip] task text features already exist", flush = True)
        return json.loads(meta_path.read_text(encoding = "utf-8"))

    task_map = json.loads(tasks_path.read_text(encoding = "utf-8"))
    task_items = sorted((int(key), value) for key, value in task_map.items())
    task_ids = [item[0] for item in task_items]
    texts = [item[1] for item in task_items]
    features = encode_texts(model, tokenizer, texts, device, feature_config.get("dtype", "float16"))
    np.savez_compressed(
        output_path,
        task_ids = np.asarray(task_ids, dtype = np.int64),
        features = features,
        texts = np.asarray(texts),
    )
    report = {
        "feature_path": str(output_path),
        "num_tasks": len(task_ids),
        "feature_dim": int(features.shape[1]),
    }
    write_json(meta_path, report)
    print("[done] task text features -> %s" % output_path, flush = True)
    return report


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    if args.overwrite:
        config["features"]["overwrite"] = True
    distributed, rank, world_size, device = setup_distributed()
    reports = []

    try:
        frame_table = pd.read_parquet(project_path(config["data"]["frames_path"]))
        frame_count = int(len(frame_table))
        model, tokenizer = load_clip(config["features"]["clip_model_name"], device)

        if not args.images_only and rank == 0:
            reports.append(extract_task_features(model, tokenizer, config, device))
        barrier(distributed)

        if not args.text_only:
            image_keys = args.image_key or config["data"]["image_keys"]
            assigned_keys = [key for index, key in enumerate(image_keys) if index % world_size == rank]
            for image_key in assigned_keys:
                reports.append(extract_video_features(model, image_key, config, frame_count, device, rank))
        barrier(distributed)

        if rank == 0:
            features_dir = project_path(config["data"]["features_dir"])
            all_reports = []
            task_report = read_json_if_exists(features_dir / "task_features.json")
            if task_report is not None:
                all_reports.append(task_report)
            for image_key in config["data"]["image_keys"]:
                image_report = read_json_if_exists(feature_path(features_dir, image_key).with_suffix(".json"))
                if image_report is not None:
                    all_reports.append(image_report)
            write_json(project_path("artifacts/feature_extraction_report.json"), {"reports": all_reports})
    finally:
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
