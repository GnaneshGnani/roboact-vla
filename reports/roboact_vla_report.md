# RoboAct-VLA Report

## Scope

RoboAct-VLA trains open-loop video-language-action policies on DROID 100. The visual encoder is frozen CLIP, frame features are cached once, and the trainable policies learn temporal fusion over camera-frame tokens, task text features, and robot state.

The project includes deterministic behavior cloning and an action-chunk diffusion policy phase. This is evidence for video-temporal robot policy training and VLA-style action prediction. It is not a claim of closed-loop robot deployment.

## Runs

| run | steps | best val loss | final train loss | params | world size |
| --- | ---: | ---: | ---: | ---: | ---: |
| droid100_open_loop | 1500 | 0.06329 | 0.01806 | 14202887 | 8 |
| droid100_diffusion_policy | 1500 | 0.18581 | 0.10683 | 21302791 | 8 |

## Evaluation

| eval | split | samples | loss | action L1 | chunk L1 | continuous L1 | continuous MSE | gripper acc | sampling steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| droid100_test_eval | test | 3998 | 0.07625 | 0.17016 |  | 0.17935 | 0.06236 | 0.90645 |  |
| droid100_no_video_eval | test | 3998 | 0.06593 | 0.16456 |  | 0.17453 | 0.06081 | 0.94247 |  |
| no_state | test | 3998 | 0.23978 | 0.18730 |  | 0.17613 | 0.06204 | 0.75563 |  |
| video_only | test | 3998 | 0.17777 | 0.18602 |  | 0.17701 | 0.06331 | 0.77914 |  |
| diffusion_policy | test | 3998 | 0.19985 | 0.27537 | 0.27969 | 0.29944 | 0.15085 | 0.90620 | 16 |

## Plots

- `artifacts/runs/droid100_open_loop/loss_curve.png`
- `artifacts/runs/droid100_diffusion_policy/loss_curve.png`

## Useful Ablations

- Full: video + state + task text.
- No text: video + state only, tests whether task conditioning matters.
- No video: state + task text only, tests whether visual context is actually used.
- Single frame: state + text + one frame, tests temporal window value.
- Masked evals: evaluate the full checkpoint with state/video/text features zeroed at test time to measure reliance on each input.
- No-state and video-only runs: train policies with robot state removed, so visual features cannot be bypassed by proprioceptive state.
- Diffusion policy: train a denoising model over future action chunks instead of a deterministic one-step action head.
- Diffusion horizon and sampling-step ablations: test multimodal action modeling, latency, and action-chunk prediction quality.

## Interpretation

The initial DROID 100 ablations show that robot state is a strong shortcut: the no-video policy can outperform the full policy. The correct interpretation is that the open-loop DROID 100 setup proves a real VLA pipeline, but the state-conditioned benchmark does not by itself prove that video is necessary. Masked and no-state diagnostics are included to make this claim boundary explicit.

Full action L1 is `0.17016`, while no-video action L1 is `0.16456`; lower is better, so robot state is sufficient for much of this open-loop benchmark.

When state is removed during training, video-only action L1 is `0.18602` and video+text no-state action L1 is `0.18730`. This is a weak positive visual signal, but it is not strong enough to claim video improves the original state-conditioned setup.

## Claim Boundary

The project demonstrates open-loop VLA-style behavior cloning on real robot videos. A stronger next step would add closed-loop simulation evaluation in LIBERO or a LeRobot-compatible environment.
