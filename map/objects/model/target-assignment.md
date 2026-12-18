---
type: object
cluster: model
universe: live
status: verified
description: Training target assignment - receptive-field pre-mapping plus unbalanced optimal transport (or points_in_box)
verified: 2026-12-08 @ 582357e
entity: point_frustums/models/training/target_assignment.py
---

# Target assignment

Decides which feature vectors are positives for which target. Configured by `TargetAssignment` (`strategy: optimal_transport | points_in_box`).

## Why this shape

OTA-style assignment: cost = classification + (1 - IoU) + center distance, supply per target = dynamic k, solved as an *unbalanced* OT problem so a target need not receive exactly k predictions. A receptive-field pre-mapping first restricts candidates to levels whose receptive field matches the target's angular size (bounds = `lower/upper_bound_multiplier`).

## Shape

- Config: `point_frustums/config_dataclasses/point_frustums.py:61` (alpha/beta/gamma weights, kappa, min_k/max_k, epsilon, rho, RF bound multipliers, strategy).
- Pre-mapping: `point_frustums/models/training/target_assignment.py:4`.
- Solver: [sinkhorn](../ops/sinkhorn.md), one call for all samples of a batch in `_assign_target_index_to_features` (`point_frustums/models/point_frustums.py:469`); per sample `_optimal_transport_problem` (`:516`) builds demand, supply and cost, `_match_transport_plan` (`:623`) decodes the plan.
- Leftover: the Python `sinkhorn` at `point_frustums/models/training/target_assignment.py:73` is not called anywhere.
- Quality-mass dynamic k (`dynamic_k`, `quality_exponents`, `limit_positives_to_k`) is on branch `ot-quality-mass-k`, not on `main`.

## Connected to

- **owned-by:** [point-frustums-runtime](point-frustums-runtime.md).
- **joins:** [box-iou-nms](../ops/box-iou-nms.md) (IoU for the cost), [fpn-neck-head](fpn-neck-head.md) (receptive fields).
- **looks-like-but-is-not:** the NDS matching in [nds-metric](nds-metric.md) (center distance, evaluation only).

## If you change this

- **Hits:** number and quality of positives, the "Missed Targets" metric, every loss; comparability with all earlier runs.
- **Does not hit:** inference (assignment runs only in training and validation loss).

## Surfaces

| Surface | Role |
|---|---|
| `test/models/training/test_target_assignment.py`, `test/ops/test_sinkhorn.py` | tests |
| `training_logs/ot-screen/` | screening scripts that replay the assignment on checkpoints |

## See

- Source: `point_frustums/models/training/target_assignment.py`, derivation in `point_frustums/ops/csrc/sinkhorn/ReadMe.md`
- Findings: [OT screens](../../findings/2026-11-28-ot-screen-levers.md), [OT stage 2](../../findings/2026-11-29-ot-stage2-runs.md)
