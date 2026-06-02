# RoboAct-VLA Manual Failure Review

Manual review sources:

- `reports/droid100_test_predictions.jsonl`
- `reports/droid100_no_video_predictions.jsonl`
- `reports/droid100_video_only_predictions.jsonl`
- `reports/roboact_vla_report.md`

## Summary

The full model is a valid open-loop VLA pipeline, but DROID100 is strongly
state-shortcut dominated. The no-video policy has lower action L1 than the full
policy, and masking state hurts far more than masking video.

Key held-out results:

- Full action L1: `0.17016`
- No-video action L1: `0.16456`
- Full with state masked: `0.22265`
- No-state action L1: `0.18730`
- Video-only action L1: `0.18602`

## Task-Level Failure Read

| run | hardest task by mean action L1 | mean action L1 | read |
| --- | --- | ---: | --- |
| full | `task 45` multi-object stove/counter manipulation | `0.20094` | Long-horizon multi-object task is hardest for the open-loop predictor. |
| no-video | `task 45` multi-object stove/counter manipulation | `0.18905` | State alone is still strong, confirming the shortcut. |
| video-only | `task 45` multi-object stove/counter manipulation | `0.22351` | Removing state exposes the visual-temporal difficulty. |

Worst full-model individual errors cluster around task `46`, "Take the blocks
out of the gift disappointed", where target continuous actions are large while
the policy predicts smaller, smoother actions. The gripper head is usually less
of the problem than continuous motion magnitude and direction.

## Claim Boundary

The project should claim open-loop robot action modeling with video, language,
and state inputs. It should not claim that video improves the original
state-conditioned DROID100 benchmark, and it should not claim closed-loop
robotics success without a LIBERO or LeRobot-compatible simulation eval.
