---
type: finding
status: current
basis: measured
date: 2026-12-28
description: Our NDS equals the devkit's to 7e-16 in FP64 and 1.4e-6 in FP32; three known deviations stay below 0.001 on real data
related: [../objects/model/nds-metric.md, 2026-12-19-nds-barrier-orientation-mod-pi.md]
superseded_by:
---

# Our NDS is the official one, up to three small known deviations

## Result

On synthetic boxes (40 seeds; 210 targets and about 300 detections of 10 classes each, with errors, double detections, false positives and unknown velocities) every value of `NuScenesDetectionScore` equals `DetectionEval.evaluate` of the nuscenes-devkit: NDS, mAP, AP per class and threshold, and all errors per class. The largest difference is 6.7e-16 in FP64 and 1.4e-6 in FP32, the precision of trainings.

These cases differ, and the seeds above avoid them:

| Case | Ours | Size |
|---|---|---|
| a recall falls exactly on one of the 101 points of the recall curve | `torch.linspace` rounds some points differently from `np.linspace` | mAP differs by at most 6.6e-4 in FP32 and 1.9e-4 in FP64, with 16 to 440 targets |
| a target has no attribute although its class has some | counts as an attribute error; the devkit leaves it out | 0.18 % of the val targets (mean of the 8 classes), so mAAE at most 0.0018 too high and NDS at most 0.0002 too low |
| a match and a false positive have the same score | the match comes first; the devkit goes by the order of the boxes | mAP +0.005 with only 11 different scores; no such pair among the 60,000 detections of a real ledger |

## How it was measured

- Runs: none for the comparison; the ledger `last-val-600` of `gallium/tfe-neighbors` for the equal scores
- Code: `main` at a3407e7b
- Script and output: `training_logs/nds-official/` (`output.txt`); the comparison itself runs in CI as `test/metrics/test_nds_official.py`

## Caveats

The devkit also drops boxes without lidar or radar points, bicycles and motorcycles in racks, and boxes beyond the range of their class. That happens before the score and is not part of this comparison; only the range filter exists here (`MetricRange/*`).

## Implies

Differences between runs in the logged NDS are not artifacts of our implementation. None of the three deviations is worth a change that would make new runs incomparable with old ones.
