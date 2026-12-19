---
type: process
universe: live
status: verified
description: One training step - points to frustums to featuremap to FPN and head, assignment, losses
verified: 2026-12-08 @ 582357e
consumes: [../objects/data/nuscenes-data.md, ../objects/data/augmentations.md]
produces: [../objects/model/point-frustums-runtime.md]
---

# training-step

A batch of point clouds becomes losses for every feature vector of every FPN level.

## Input → Movement → Output

Input: a collated batch (list of point clouds, targets, metadata) after augmentations. Movement: encode frustums, run the FPN and head, assign targets to feature vectors by OT, compute losses on the full featuremap. Output: the summed loss plus logged assignment statistics.

## Why this shape

Assignment depends on the current predictions (OT cost uses classification and IoU of the predicted boxes), so it runs inside the step, under `no_grad`, after the forward pass.

## Steps

1. Augment (train list in `configs/datasets/nuscenes.yaml::augmentations`), collate (`point_frustums/dataloaders/nuscenes.py::partial_collate_fn`).
2. Encode frustums: `point_frustums/models/backbones/frustum_encoder.py::FrustumEncoder.forward`.
3. FPN and head (`point_frustums/models/necks/spherical_coos_fpn.py::FPN`, `point_frustums/models/heads/__init__.py::PointFrustumsHead`).
4. Assign: receptive-field pre-mapping, cost, Sinkhorn (`point_frustums/models/point_frustums.py::_assign_target_index_to_features`).
5. Losses: `get_losses` (`point_frustums/models/point_frustums.py::get_losses`), `sum_losses` (`sum_losses`); `training_step` (`training_step`).

## If you change this

- **Hits:** see [effects](../effects/CONTEXT.md); any step changes comparability with all earlier runs.
- **Does not hit:** `get_detections`, which only feeds metrics and renders.

## Surfaces

| Surface | Role |
|---|---|
| Lightning trainer via `point-frustums fit` | runs it |

## See

- Objects: [frustum-encoder](../objects/model/frustum-encoder.md), [target-assignment](../objects/model/target-assignment.md), [point-frustums-runtime](../objects/model/point-frustums-runtime.md)
