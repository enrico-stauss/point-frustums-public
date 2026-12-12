---
type: finding
status: current
basis: measured
date: 2026-12-11
description: "Duel vert32 (32 beam-aligned rows) vs cmp-max (40 rows): equal mAP, but 40 rows find 1.2 pts more objects (CI +0.5..+1.9), +3.5 pts at 20-30 m, and localize better (AP@1m +9%)"
related: [2026-12-09-beam-geometry-vs-grid.md, 2026-12-06-duel-muon-and-pointpillars.md, 2026-12-01-fpn-level-usage.md, ../decisions/2026-12-09-next-series-baseline.md]
superseded_by:
---

# More polar rows find more objects, although NDS and mAP stay equal

## Result

cmp/vert32 (32 rows of 1.344° over 78.5–121.5°, beam-aligned) against cmp/cmp-max (40 rows of 1° over 80–120°). Everything else is equal. Both runs are at epoch 12 (last.ckpt) and evaluated on the same 600 val frames, which hold 22,742 objects. An object counts as found when a detection within 2 m claims it, at each class's best-F1 threshold.

| | Recall | Precision | F1 | val NDS | val mAP |
|---|---|---|---|---|---|
| vert32 | 33.1 % | 36.0 % | 0.345 | 0.118 | 0.052 |
| cmp-max | 34.3 % | 33.3 % | 0.338 | 0.105 | 0.052 |

- **Recall.** cmp-max finds 1.20 pts more. The 95 % CI is +0.58..+1.80 when resampling frames, and +0.48..+1.93 when resampling blocks of 13 consecutive frames (about one scene).
- **Where.** The gap sits at mid range and in well-observed objects. It is +3.5 pts at 20–30 m (CI +1.9..+5.2) and +1.4 at 30–40 m; it is about 0 below 20 m and beyond 40 m. By points in the box: +2.1 pts with ≥ 100 points, +1.4 with 20–100, about 0 below 20. By class: barrier +2.7 (CI +0.3..+5.2), car +1.0, pedestrian +1.3, traffic cone −0.9 (not significant).
- **Localization.** AP over the 10 classes, re-matched at each nuScenes distance:

  | Match distance | vert32 | cmp-max |
  |---|---|---|
  | 0.5 m | 0.0094 | 0.0099 |
  | 1 m | 0.0319 | 0.0347 |
  | 2 m | 0.0682 | 0.0678 |
  | 4 m | 0.1032 | 0.1016 |
  | Mean | 0.0532 | 0.0535 |

  The 40 rows localize better; the 32 rows produce fewer false positives. The two cancel in the mAP average. They cancel across classes too: car AP 0.205 vs 0.222, pedestrian 0.103 vs 0.092.
- **NDS.** vert32's higher NDS comes from mAAE (0.551 vs 0.663), an attribute error that is unrelated to the grid.

**Polar window.** From 300 random keyframes: 7.8 M points beyond 1.5 m, polar angle measured from the sensor. The share of points each window loses:

| Window | Lost above | Lost below |
|---|---|---|
| 80–120° | 2.68 % | 0.87 % |
| 79–121° | 0.034 % | 0.039 % |
| 78.5–121.5° | 0.002 % | 0.018 % |

**FPN levels on 56 x 480.** l1 to l3 halve both axes. The table gives the primary-level share in % for l0/l1/l2/l3 at ub 4 (600 val frames), from the model's pre-assignment code.

| Class | 32x480, lb 1.6 | 56x480, lb 1.0 | 56x480, lb 1.4 | 56x480, lb 1.6 |
|---|---|---|---|---|
| traffic cone | 90/9/1/0 | 96/4/0/0 | 91/8/1/0 | 88/10/2/0 |
| pedestrian | 87/12/1/0 | 96/4/0/0 | 90/10/1/0 | 86/13/1/0 |
| car | 89/8/3/0 | 86/10/3/0 | 76/18/4/2 | 69/23/6/2 |
| bus | 68/24/5/3 | 69/20/7/4 | 47/36/12/5 | 42/40/12/7 |

With finer rows, an object spans more rows. The pre-assignment compares sizes in pixels, so the same lb moves vehicles to coarser levels. No single lb reproduces the 32x480 shares for both small classes and vehicles.

## How it was measured

- Runs: expmgr `cmp/vert32` and `cmp/cmp-max`, epoch 12 (`last.ckpt`); their object ledgers `training_logs/experiments/cmp/vert32/run/ledgers/last-val-600-1796994699.db` and `training_logs/cmp-max/ledgers/last-val-600-1796068092.db`.
- Duel, bootstrap and AP: `training_logs/grid-rows/duel_vert32_vs_max.py`, output `training_logs/grid-rows/duel_vert32_vs_max.txt`. The script re-matches the stored detections greedily by centre distance per class (nuScenes AP: 101 recall points, recall and precision > 0.1). The mean reproduces the logged val mAP.
- Polar window: `training_logs/grid-rows/polar_window.py` (raw `samples/LIDAR_TOP`), output `polar_window.txt`.
- Levels: `training_logs/next-series/level_shares.py` with the muon32/max config on 56x480. Outputs `levels-56x480.json` (lb 0.8/1.6/2.0) and `levels-56x480-lowlb.json` (lb 1.0/1.2/1.4), next to `levels-32x480.json`.

## Caveats

- **Single seed per run.** The CIs cover frame sampling, not training noise. Still, the gap is consistent across range, point count and match distance.
- **Grid geometry is confounded with grid size.** The 40-row grid differs from the 32-row one in row height (1° vs 1.34°), in beam alignment, in window (80–120° vs 78.5–121.5°) and in map size (40 vs 32 rows of features). The duel cannot say which of these matters.
- **Keyframes only for the polar window.** Past sweeps moved into the current frame smear a bit more.

## Implies

- Beam-aligned rows are not worth the coarser vertical resolution. The [beam-geometry finding](2026-12-09-beam-geometry-vs-grid.md) still holds as a measurement; its recommendation of 32 rows does not.
- The next series uses square 0.75° cells, 56 x 480 over 79–121° ([baseline decision](../decisions/2026-12-09-next-series-baseline.md)).
- On 56x480, lb 1.6 shifts vehicles to coarser levels than on 32x480. The user keeps lb 1.6 (2026-12-11), as it was chosen with finer grids in mind.
