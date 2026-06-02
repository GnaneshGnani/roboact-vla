import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from src.config import load_config
from src.config import project_path
from src.config import write_json


def parse_args():
    parser = argparse.ArgumentParser(description = "Cache the DROID LeRobot dataset snapshot.")
    parser.add_argument("--config", type = str, default = "configs/droid100_open_loop.yaml")
    parser.add_argument("--metadata-only", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def build_allow_patterns(metadata_only):
    patterns = [
        "meta/*",
        "data/**/*.parquet",
        "README.md",
    ]
    if not metadata_only:
        patterns.append("videos/**/*.mp4")
    return patterns


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    data_config = config["data"]
    cache_dir = project_path(data_config["cache_dir"])
    snapshot_dir = project_path(data_config["snapshot_dir"])
    cache_dir.mkdir(parents = True, exist_ok = True)
    snapshot_dir.parent.mkdir(parents = True, exist_ok = True)
    os.environ.setdefault("HF_HOME", str(cache_dir))

    snapshot_path = snapshot_download(
        repo_id = data_config["repo_id"],
        repo_type = "dataset",
        revision = data_config.get("revision"),
        cache_dir = str(cache_dir),
        local_dir = str(snapshot_dir),
        local_dir_use_symlinks = False,
        allow_patterns = build_allow_patterns(args.metadata_only),
    )

    files = [path for path in Path(snapshot_path).rglob("*") if path.is_file()]
    report = {
        "repo_id": data_config["repo_id"],
        "snapshot_path": str(snapshot_path),
        "metadata_only": bool(args.metadata_only),
        "num_files": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
    }
    write_json(project_path("artifacts/dataset_cache_report.json"), report)
    print(report)


if __name__ == "__main__":
    main()
