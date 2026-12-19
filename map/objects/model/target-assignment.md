---
type: object
cluster: model
universe: live
status: verified
description: Training target assignment - receptive-field pre-mapping plus unbalanced optimal transport (or points_in_box)
verified: 2026-12-19 @ ot-cost-batched
entity: point_frustums/models/training/target_assignment.py
---

# Target assignment

Decides which feature vectors are positives for which target. Configured by `TargetAssignment` (`strategy: optimal_transport | points_in_box`).

## Why this shape

OTA-style assignment: cost = classification + (1 - IoU) + center distance, supply per target = dynamic k, solved as an *unbalanced* OT problem so a target need not receive exactly k predictions. A receptive-field pre-mapping first restricts candidates to levels whose receptive field matches the target's angular size (bounds = `lower/upper_bound_multiplier`).

## Shape

- Config: `point_frustums/config_dataclasses/point_frustums.py::TargetAssignment` (alpha/beta/gamma weights, kappa, min_k/max_k, epsilon, rho, RF bound multipliers, strategy).
- Pre-mapping: `point_frustums/models/training/target_assignment.py::match_target_projection_to_receptive_field`; the azimuthal distance across the 360° boundary is `min(d, |d - width|)`.
- Problems: `point_frustums/models/point_frustums.py::_optimal_transport_problems` builds demand, supply and cost of all samples in one pass: the targets of the batch are concatenated, each column of the [N, T] matrices reads its own sample's feature vectors, and every quantity (pre-mapping, IoU, cost, dynamic k) is per column. `point_frustums/models/point_frustums.py::_assignment_cost` sums the focal loss over the classes per feature vector (loss against 0 plus, for the labelled class, loss against 1 minus loss against 0), exact for one-hot labels and without the [N, T, n_classes] tensor; [faster cost building](../../findings/2026-12-19-batched-ot-cost.md).
- Solver: [sinkhorn](../ops/sinkhorn.md), one call for all samples of a batch in `point_frustums/models/point_frustums.py::_assign_target_index_to_features`; `_match_transport_plan` decodes each plan.
- Leftover: the Python `sinkhorn` at `point_frustums/models/training/target_assignment.py::sinkhorn` is not called anywhere.
- Dynamic k: `point_frustums/models/training/target_assignment.py::dynamic_k` (`iou_sum` or `quality_mass`, `quality_exponents`), optionally `limit_positives_to_k`.

## Connected to

- **joins:** [box-iou-nms](../ops/box-iou-nms.md) (IoU for the cost), [fpn-neck-head](fpn-neck-head.md) (receptive fields).
- **looks-like-but-is-not:** the NDS matching in [nds-metric](nds-metric.md) (center distance, evaluation only).

## If you change this

- **Hits:** number and quality of positives, the "Missed Targets" metric, every loss; comparability with all earlier runs.
- **Does not hit:** inference (assignment runs only in training and validation loss).

## Surfaces

| Surface | Role |
|---|---|
| `training_logs/ot-screen/` | screening scripts that replay the assignment on checkpoints |

## See

- Source: `point_frustums/models/training/target_assignment.py`, derivation in `point_frustums/ops/csrc/sinkhorn/ReadMe.md`
- Findings: [OT screens](../../findings/2026-11-28-ot-screen-levers.md), [OT stage 2](../../findings/2026-11-29-ot-stage2-runs.md)
