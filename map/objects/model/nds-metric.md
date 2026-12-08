---
type: object
cluster: model
universe: live
status: verified
description: NuScenesDetectionScore torchmetric and the devkit evaluator; no range filter
verified: 2026-12-08 @ 582357e
entity: point_frustums/metrics/detection/nds.py
---

# NDS metric

`NuScenesDetectionScore` reimplements the nuScenes detection score (mAP over center-distance thresholds plus TP errors mATE, mASE, mAOE, mAVE, mAAE) as a torchmetric; `NuScenesEvaluator` runs the official devkit.

## Why this shape

A torch implementation evaluates every validation epoch without writing submission files; the devkit stays as the reference.

## Shape

- Metric: `point_frustums/metrics/detection/nds.py:34`; functional parts `point_frustums/metrics/functional/nds.py` (AP `:208`, NDS `:338`).
- Assignment counters: `point_frustums/metrics/detection/featuremap_level_assignments.py:5` (cumulative level counts), `:31` (MissedTargets, cumulative by design).
- Devkit evaluator: `point_frustums/evaluators/nuscenes.py:24`.
- No range filter: targets far outside the model's grid still count (matters for the PointPillars comparison).

## Connected to

- **owned-by:** [point-frustums-runtime](point-frustums-runtime.md).
- **looks-like-but-is-not:** the ledger in expmgr (per-object, per-range evaluation, outside the repo).

## If you change this

- **Hits:** every reported NDS/mAP and the comparability of all findings.
- **Does not hit:** training losses.

## Surfaces

| Surface | Role |
|---|---|
| `test/metrics/test_nds.py` (+ `nds_test_data/`) | checks against devkit results |

## See

- Source: `point_frustums/metrics/detection/nds.py`
