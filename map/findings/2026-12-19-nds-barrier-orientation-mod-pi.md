---
type: finding
status: current
basis: measured
date: 2026-12-19
description: Fixing barrier AOE to modulo pi (official nuScenes devkit) lowers barrier AOE and makes post-fix mAOE and NDS incomparable with earlier runs
related: [../objects/model/nds-metric.md]
superseded_by:
---

# Barrier orientation error modulo pi changes mAOE and NDS comparability

## Result

`NuScenesDetectionScore` previously evaluated `barrier` yaw error modulo `2*pi`, whereas the official `nuscenes-devkit` evaluates barriers modulo `pi` (`period = np.pi` in `nuscenes.eval.detection.algo.accumulate`, because barriers are symmetric under 180-degree rotation).

- On the synthetic unit check (`test_barrier_orientation_error_is_modulo_pi`, now part of `test/metrics/test_nds_official.py`; yaw offsets `pi`, `pi - 0.2`, `0.3` rad), barrier AOE drops from `2.911` rad before the fix to `0.0688` rad after, matching `nuscenes-devkit` (`accumulate` + `calc_tp`) within `1e-8`.
- Because `mAOE` averages across 9 classes (all 10 classes except `traffic_cone`), reducing barrier AOE by `Delta` reduces `mAOE` by `Delta / 9` and raises `NDS` by up to `Delta / 90` whenever barrier recall exceeds `min_recall = 0.1` and `mAOE` contributes to `max(0, 1 - mAOE)`.
- On `v1.0-mini` `mini_val` (`case_01` and `case_02`), `mAOE` and `NDS` are unchanged because `mini_val` contains 0 `barrier` ground-truth boxes.

## How it was measured

- Runs: none (unit test + `v1.0-mini` devkit parity check)
- Code: `fix-nds-barrier-metric-groups` (`point_frustums/metrics/detection/nds.py:200-204`)
- Script and output: `PYTHONPATH=$PWD .venv/bin/python -m pytest test/metrics/ -k "not mps and not metal and not accelerator" -v`

## Caveats

The exact shift in `mAOE` and `NDS` on full `v1.0-trainval` depends on each checkpoint's barrier recall and how often predicted barriers are flipped by 180 degrees; runs with barrier recall below `min_recall = 0.1` still receive the fallback `1.0` barrier AOE and are unaffected.

## Implies

`mAOE` and `NDS` (and `MetricRange/mAOE`, `MetricRange/NDS`) from runs evaluated after this fix merges are not directly comparable with numbers logged before it. To compare across the change, re-evaluate older checkpoints with the fixed metric or compare `mAP`, `mATE`, `mASE`, `mAVE`, and `mAAE`.
