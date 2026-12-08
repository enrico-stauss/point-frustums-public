---
type: decision
status: active
date: 2026-12-06
description: Camera fusion = ResNet-18 to stride 16 + windowed cross-attention after the point encoder; optional; mini only until the user's go
related: [../findings/2026-12-06-fusion-projection-verified.md]
superseded_by:
---

# Camera (and radar) fusion design

## Decision

- Image backbone: ImageNet-pretrained ResNet-18 cut after layer3 (stride 16).
- Fusion once, right after the point encoder and before the FPN: each frustum cell cross-attends to image features around its projection in every camera that sees it.
- Radar: 5 radars x 6 sweeps, range-aware attention per azimuth column with a sink.
- Fusion stays optional in the config; off = the current model unchanged. Geometric lidar augmentations must update the camera extrinsics.
- Develop and test on v1.0-mini only. The trainval camera download and the streamed-dataset extension wait for the user's go.

Branch `camera-fusion` (worktree `training_logs/code-fusion`), not trained beyond `fast_dev_run`.

## Why

Image evidence at lidar resolution without changing the lidar pipeline downstream.

## Rejected

- None recorded.

## Consequences

The streamed dataset has no images or radar yet.

## Reopen when

The user gives the go for trainval cameras.
