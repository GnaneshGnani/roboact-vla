import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.distributed import destroy_process_group
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.config import env_int
from src.config import load_config
from src.config import project_path
from src.config import save_config
from src.config import write_json
from src.dataset import RoboActFeatureDataset
from src.dataset import collate_samples
from src.diffusion_policy import ActionDiffusionScheduler
from src.diffusion_policy import DiffusionPolicy
from src.diffusion_policy import diffusion_loss
from src.diffusion_policy import first_action_metrics
from src.diffusion_policy import sample_action_chunks
from src.train import autocast_context
from src.train import count_parameters
from src.train import get_lr
from src.train import latest_checkpoint_path
from src.train import prune_checkpoints
from src.train import reduce_sum


def parse_args():
    parser = argparse.ArgumentParser(description = "Train a RoboAct diffusion policy over action chunks.")
    parser.add_argument("--config", type = str, default = "configs/droid100_diffusion_policy.yaml")
    parser.add_argument("--resume", type = str, default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--run-dir", type = str, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def setup_distributed():
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        init_process_group(backend = "nccl")
        rank = env_int("RANK", 0)
        local_rank = env_int("LOCAL_RANK", 0)
        world_size = env_int("WORLD_SIZE", 1)
        torch.cuda.set_device(local_rank)
        return distributed, rank, local_rank, world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def cleanup_distributed(distributed):
    if distributed:
        destroy_process_group()


def barrier(distributed):
    if distributed:
        dist.barrier()


def build_run_dir(config, override_run_dir):
    run_dir = override_run_dir or config["training"].get("run_dir")
    if run_dir is None:
        run_dir = "artifacts/runs/diffusion_policy_%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
    return project_path(run_dir)


def append_jsonl(record, path):
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("a", encoding = "utf-8") as handle:
        handle.write(json.dumps(record, sort_keys = True) + "\n")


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


def save_checkpoint(path, model, optimizer, step, config, history, best_val_loss):
    module = model.module if hasattr(model, "module") else model
    payload = {
        "model_state": module.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": int(step),
        "config": config,
        "history": history,
        "best_val_loss": best_val_loss,
    }
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, path)
    torch.save(payload, path.parent / "latest.pt")


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def build_loader(config, split, distributed, rank, world_size, batch_size, shuffle):
    training = config["training"]
    dataset = RoboActFeatureDataset(config, split)
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas = world_size,
            rank = rank,
            shuffle = shuffle,
            drop_last = False,
        )
    loader = DataLoader(
        dataset,
        batch_size = int(batch_size),
        shuffle = shuffle and sampler is None,
        sampler = sampler,
        num_workers = int(training["num_workers"]),
        pin_memory = bool(training.get("pin_memory", True)),
        collate_fn = collate_samples,
        drop_last = split == "train",
        persistent_workers = int(training["num_workers"]) > 0,
    )
    return dataset, loader, sampler


def next_batch(loader, loader_iter, sampler, epoch):
    try:
        return next(loader_iter), loader_iter, epoch
    except StopIteration:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        loader_iter = iter(loader)
        return next(loader_iter), loader_iter, epoch


def build_scheduler(config, device):
    diffusion_config = config.get("diffusion", {})
    scheduler = ActionDiffusionScheduler(
        num_train_timesteps = int(diffusion_config.get("num_train_timesteps", 64)),
        beta_start = float(diffusion_config.get("beta_start", 0.0001)),
        beta_end = float(diffusion_config.get("beta_end", 0.02)),
    )
    return scheduler.to(device)


def evaluate_model(model, scheduler, loader, config, device, dtype_name, world_size, max_batches, master_process, description):
    was_training = model.training
    model.eval()
    diffusion_config = config.get("diffusion", {})
    num_inference_steps = int(diffusion_config.get("num_eval_steps", 16))
    clip_sample = bool(diffusion_config.get("clip_sample", True))
    sums = {
        "loss": 0.0,
        "action_l1": 0.0,
        "continuous_l1": 0.0,
        "continuous_mse": 0.0,
        "gripper_accuracy": 0.0,
        "chunk_l1": 0.0,
        "samples": 0.0,
    }
    iterator = enumerate(loader)
    total = len(loader) if max_batches is None else min(len(loader), int(max_batches))
    if master_process:
        iterator = tqdm.tqdm(iterator, total = total, desc = description, unit = "batch", leave = False)
    with torch.no_grad():
        for batch_index, batch in iterator:
            if max_batches is not None and batch_index >= int(max_batches):
                break
            batch = move_batch(batch, device)
            with autocast_context(device, dtype_name):
                loss = diffusion_loss(model, scheduler, batch, device)
                prediction = sample_action_chunks(model, scheduler, batch, num_inference_steps, clip_sample)
            metrics = first_action_metrics(prediction.float(), batch["action_chunk"].float())
            batch_size = float(batch["action_chunk"].shape[0])
            sums["loss"] += float(loss.item()) * batch_size
            for key, value in metrics.items():
                sums[key] += float(value.item()) * batch_size
            sums["samples"] += batch_size

    total_samples = reduce_sum(sums["samples"], device, world_size)
    reduced = {}
    for key, value in sums.items():
        if key == "samples":
            continue
        reduced[key] = reduce_sum(value, device, world_size) / max(1.0, total_samples)
    reduced["samples"] = total_samples
    if was_training:
        model.train()
    return reduced


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    training = config["training"]
    model_config = config["model"]
    run_dir = build_run_dir(config, args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    metrics_path = run_dir / "metrics.jsonl"
    history_path = run_dir / "history.json"
    run_summary_path = run_dir / "run_summary.json"

    distributed, rank, local_rank, world_size, device = setup_distributed()
    master_process = rank == 0
    seed = int(training["seed"]) + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_dataset, train_loader, train_sampler = build_loader(
        config,
        "train",
        distributed,
        rank,
        world_size,
        int(training["batch_size"]),
        True,
    )
    val_dataset, val_loader, _ = build_loader(
        config,
        "val",
        distributed,
        rank,
        world_size,
        int(training["batch_size"]),
        False,
    )

    resume_path = None
    if args.resume is not None:
        resume_path = project_path(args.resume)
    elif not args.no_auto_resume:
        resume_path = latest_checkpoint_path(run_dir)

    model = DiffusionPolicy(config).to(device)
    scheduler = build_scheduler(config, device)
    resume_checkpoint = None
    if resume_path is not None and resume_path.exists():
        resume_checkpoint = load_checkpoint(resume_path)
        model.load_state_dict(resume_checkpoint["model_state"])
        if master_process:
            print("[resume] %s at step %d" % (resume_path, int(resume_checkpoint.get("step", 0))), flush = True)

    if bool(training.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)
    if distributed:
        find_unused_parameters = not (
            bool(model_config.get("use_images", True))
            and bool(model_config.get("use_state", True))
            and bool(model_config.get("use_text", True))
        )
        model = DDP(model, device_ids = [local_rank], find_unused_parameters = find_unused_parameters)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = float(training["learning_rate"]),
        betas = (float(training["beta1"]), float(training["beta2"])),
        weight_decay = float(training["weight_decay"]),
    )

    start_step = 0
    history = []
    best_val_loss = None
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        start_step = int(resume_checkpoint.get("step", 0))
        history = list(resume_checkpoint.get("history", []))
        best_val_loss = resume_checkpoint.get("best_val_loss")

    if master_process:
        run_dir.mkdir(parents = True, exist_ok = True)
        save_config(config, run_dir / "config.json")
        write_json(run_dir / "data_summary.json", {
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "world_size": world_size,
            "batch_size_per_rank": int(training["batch_size"]),
            "global_batch_size": int(training["batch_size"]) * world_size * int(training["gradient_accumulation_steps"]),
            "action_horizon": int(model_config.get("action_horizon", 4)),
        })

    barrier(distributed)
    train_iter = iter(train_loader)
    epoch = 0
    start_time = time.time()
    max_steps = int(training["max_steps"])
    progress = range(start_step, max_steps)
    if master_process:
        progress = tqdm.tqdm(progress, initial = start_step, total = max_steps, desc = "Diffusion policy training", unit = "step")

    for step in progress:
        model.train()
        lr = get_lr(step, training)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none = True)

        loss_accum = 0.0
        micro_steps = int(training["gradient_accumulation_steps"])
        for _ in range(micro_steps):
            batch, train_iter, epoch = next_batch(train_loader, train_iter, train_sampler, epoch)
            batch = move_batch(batch, device)
            with autocast_context(device, training.get("dtype", "bfloat16")):
                loss = diffusion_loss(model, scheduler, batch, device)
                scaled_loss = loss / float(micro_steps)
            scaled_loss.backward()
            loss_accum += float(loss.detach().item()) / float(micro_steps)

        if float(training["grad_clip"]) > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]))
        optimizer.step()

        record = {
            "step": step + 1,
            "lr": lr,
            "train_loss": reduce_sum(loss_accum, device, world_size) / float(world_size),
        }

        should_eval = (step + 1) % int(training["eval_interval"]) == 0 or step + 1 == max_steps
        if should_eval:
            val_metrics = evaluate_model(
                model,
                scheduler,
                val_loader,
                config,
                device,
                training.get("dtype", "bfloat16"),
                world_size,
                training.get("eval_batches"),
                master_process,
                "Validation",
            )
            for key, value in val_metrics.items():
                record["val_%s" % key] = value
            val_loss = val_metrics["loss"]
            is_best = best_val_loss is None or val_loss < float(best_val_loss)
            if is_best:
                best_val_loss = val_loss
            if master_process and is_best:
                save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, step + 1, config, history, best_val_loss)

        should_checkpoint = (step + 1) % int(training["checkpoint_interval"]) == 0 or step + 1 == max_steps
        if master_process:
            history.append(record)
            append_jsonl(record, metrics_path)
            write_json(history_path, history)
            if should_checkpoint:
                save_checkpoint(
                    checkpoint_dir / ("ckpt_step_%06d.pt" % (step + 1)),
                    model,
                    optimizer,
                    step + 1,
                    config,
                    history,
                    best_val_loss,
                )
                prune_checkpoints(checkpoint_dir, int(training["keep_last_checkpoints"]))
            if isinstance(progress, tqdm.tqdm):
                progress.set_postfix(loss = record["train_loss"], lr = lr)

    elapsed = time.time() - start_time
    if master_process:
        summary = {
            "run_dir": str(run_dir),
            "world_size": world_size,
            "model_parameters": count_parameters(model),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "steps_completed": max_steps,
            "elapsed_seconds": elapsed,
            "steps_per_second": float(max_steps - start_step) / max(1.0, elapsed),
            "best_val_loss": best_val_loss,
            "final_record": history[-1] if history else None,
        }
        write_json(run_summary_path, summary)
        print(summary, flush = True)

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()

