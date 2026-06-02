# Datasets

## Primary Dataset

RoboAct-VLA starts with `lerobot/droid_100`, a compact LeRobot-format subset of DROID.

- Repository: https://huggingface.co/datasets/lerobot/droid_100
- Size: about 464 MB
- Episodes: 100
- Frames: 32,212
- Cameras: `observation.images.exterior_image_1_left`, `observation.images.exterior_image_2_left`, `observation.images.wrist_image_left`
- State: 7-D robot state
- Action: 7-D robot action
- Tasks: 47 task IDs with natural-language task strings

The original DROID dataset is much larger: the official documentation lists 76k trajectories / 350 hours, with RLDS and raw video releases. The small LeRobot subset is used first so the code can be validated on the available single-node A5000/A6000/L40S allocations.

## Split

The default split is episode based:

- Train: episodes `[0, 80)`
- Validation: episodes `[80, 90)`
- Test: episodes `[90, 100)`

This avoids mixing frames from the same episode across train and evaluation.

## Representation

The training path caches frozen CLIP frame features for every selected camera stream. This makes training fast enough for repeated ablations while preserving a real video-to-policy pipeline:

1. Download LeRobot/DROID files.
2. Prepare frame metadata and episode splits.
3. Decode MP4 frames once.
4. Encode frame features with frozen CLIP.
5. Train a temporal action policy over camera-frame features, task text features, and robot state.

## Claim Boundary

This is an open-loop behavior cloning dataset. It supports claims about video-temporal action prediction and VLA-style policy training, not closed-loop robot deployment.
