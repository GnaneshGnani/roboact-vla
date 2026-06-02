# RoboAct-VLA

RoboAct-VLA is a video-language-action behavior cloning project for robot manipulation. It uses DROID 100 in LeRobot format, caches frozen CLIP video/text features, and trains a temporal transformer action policy over multi-camera frame windows, task language, and robot state.

## Pipeline

```bash
cd /fs/nexus-scratch/gnanesh/roboact-vla

python3 -m src.download_data \
  --config configs/droid100_open_loop.yaml

python3 -m src.prepare_metadata \
  --config configs/droid100_open_loop.yaml

python3 -m src.inspect_dataset \
  --config configs/droid100_open_loop.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=3 -m src.extract_features \
  --config configs/droid100_open_loop.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train \
  --config configs/droid100_open_loop.yaml
```

## Evaluation

```bash
python3 -m src.evaluate \
  --config artifacts/runs/droid100_open_loop/config.json \
  --checkpoint artifacts/runs/droid100_open_loop/checkpoints/best.pt \
  --split test \
  --output-path reports/droid100_test_eval.json \
  --predictions-path reports/droid100_test_predictions.jsonl

python3 -m src.report \
  --run-dir artifacts/runs/droid100_open_loop \
  --eval-report reports/droid100_test_eval.json \
  --output-path reports/roboact_vla_report.md
```

## Ablations

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train \
  --config configs/droid100_no_text.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train \
  --config configs/droid100_no_video.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train \
  --config configs/droid100_single_frame.yaml
```

Current state-shortcut diagnostics:

```bash
/fs/nexus-scratch/gnanesh/run_logs/roboact_vla/run_extra_scavenger_a5000.sh
```

This runs masked full-checkpoint evals plus no-state and video-only training.
The initial DROID100 result shows no-video outperforming full, so these
diagnostics are required before claiming video helps.

## Diffusion Policy Phase

Diffusion policy is implemented inside this repo, not as a separate project, so
it can reuse the same DROID100 splits, cached CLIP features, and deterministic
behavior-cloning baselines.

Train the default action-chunk diffusion policy:

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train_diffusion_policy \
  --config configs/droid100_diffusion_policy.yaml
```

Evaluate it on held-out episodes:

```bash
python3 -m src.evaluate_diffusion_policy \
  --config artifacts/runs/droid100_diffusion_policy/config.json \
  --checkpoint artifacts/runs/droid100_diffusion_policy/checkpoints/best.pt \
  --split test \
  --output-path reports/droid100_diffusion_policy_eval.json \
  --predictions-path reports/droid100_diffusion_policy_predictions.jsonl
```

Key diffusion ablations:

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train_diffusion_policy \
  --config configs/droid100_diffusion_no_state.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train_diffusion_policy \
  --config configs/droid100_diffusion_video_only.yaml

python3 -m torch.distributed.run --standalone --nproc_per_node=8 -m src.train_diffusion_policy \
  --config configs/droid100_diffusion_horizon8.yaml
```

## Resume

Training auto-resumes from `checkpoints/latest.pt` in the configured run directory. Use `--resume path/to/checkpoint.pt` to force a specific checkpoint, or `--no-auto-resume` to start over.

## Claim Boundary

This project demonstrates open-loop VLA-style behavior cloning and action
diffusion on real robot videos. It does not claim closed-loop deployment
success unless a later LIBERO or real-robot evaluation is added.

The manual failure review is stored at `reports/manual_failure_review.md`. It
documents the state shortcut, hardest tasks, and why the current result should
not be overclaimed as evidence that video improves the state-conditioned
DROID100 benchmark.
