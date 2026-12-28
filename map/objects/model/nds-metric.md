---
type: object
cluster: model
universe: live
status: verified
description: NuScenesDetectionScore torchmetric and the devkit evaluator; optional official class-range filter (MetricRange/*)
verified: 2026-12-28 @ nds-reference-values
entity: point_frustums/metrics/detection/nds.py
---

# NDS metric

`NuScenesDetectionScore` reimplements the nuScenes detection score (mAP over center-distance thresholds plus TP errors mATE, mASE, mAOE, mAVE, mAAE) as a torchmetric; `NuScenesEvaluator` runs the official devkit.

## Why this shape

A torch implementation evaluates every validation epoch without writing submission files; the devkit stays as the reference.

## Shape

- Metric: `point_frustums/metrics/detection/nds.py::NuScenesDetectionScore`; functional parts `point_frustums/metrics/functional/nds.py::_nds_compute_calculate_ap` (AP), `_nds_compute_nds` (NDS).
- Assignment counters: `point_frustums/metrics/detection/featuremap_level_assignments.py::FeaturemapLevelAssignments` (cumulative level counts), `MissedTargets` (cumulative by design).
- `metric_groups()` groups the logged tags into charts for [logging](../tooling/logging.md)'s `LogLayout`.
- Devkit evaluator: `point_frustums/evaluators/nuscenes.py::NuScenesEvaluator`.
- Same values as the devkit's evaluation code, checked in CI on synthetic boxes (`test/metrics/test_nds_official.py`); three deviations below 0.001 on real data are listed in the [finding](../../findings/2026-12-28-nds-equals-the-official-code.md).
- Barrier orientation error is folded modulo pi in `update()`, matching the official devkit (`period = np.pi`); earlier runs used modulo `2*pi` ([finding](../../findings/2026-12-19-nds-barrier-orientation-mod-pi.md)).
- `Metric/*` has no range filter: targets far outside a model's grid still count.
- `class_ranges` (e.g. `NUSCENES_CLASS_RANGES`, the official `detection_cvpr_2019` ranges: 50 m for vehicles, 40 m for pedestrians and cycles, 30 m for cones and barriers) drops targets and detections beyond the range of their class, measured in the ground plane from the origin of the boxes' frame (`filter_by_class_range`). PointFrustums and PointPillars log it as a second validation metric under the tag `MetricRange/` (`MetricRange/NDS/val`, `MetricRange/AP/<class>`): the comparable number when the models' extents differ.
- Unlike the devkit, no filter for boxes without lidar points or inside bike racks.
- Under DDP, `compute()` gathers the list states of all ranks (`dist_reduce_fx="cat"`: one all_gather per state, also with unequal shards), so every rank computes the NDS of the whole split (`test/metrics/test_nds_ddp.py`).

## Connected to

- **looks-like-but-is-not:** the ledger in expmgr (per-object, per-range evaluation, outside the repo).

## If you change this

- **Hits:** every reported NDS/mAP and the comparability of all findings.
- **Does not hit:** training losses.
