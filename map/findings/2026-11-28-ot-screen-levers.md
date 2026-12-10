---
type: finding
status: current
basis: measured
date: 2026-11-28
description: OT screens - every hyperparameter trades the number of positives against their quality; rho_2, epsilon, min_k dominate
related: [2026-11-29-ot-stage2-runs.md, ../objects/model/target-assignment.md]
superseded_by:
---

# OT hyperparameters trade positive count against quality

## Result

- Strongest levers: the supply penalty rho_2 (rho_1 barely matters), epsilon, min_k; then alpha, gamma. kappa, beta, the RF bounds, max_k (at rho 1) and a stricter threshold barely matter.
- Baseline: 29% of positives on predictions with IoU < 0.1; 0.5% of targets missed (mostly far pedestrians); 12% of targets have no lidar point in the box and still get positives.
- rho 10 with epsilon 0.05 breaks numerically (float32 underflow).
- Screen 2: beta 2 + kappa 2 gives 83 positives/sample, 22% IoU < 0.1, 0.3% missed; adding min_k 1 gives the best quality (66, 13.6%, 1.8%).
- Screen 3 (epoch-2 checkpoint and random init): min_k 1 and epsilon 0.3 miss 7-9% of targets at random init.

## How it was measured

- Runs: epoch-28 checkpoint of `parts12-const-20ep` (screens 1, 2), epoch-2 of `ot-rho10` and random init (screen 3); 100 val samples.
- Script and output: `training_logs/ot-screen/` (`screen2.csv`, `screen3-*.csv`).

## Caveats

Screening on a well-trained checkpoint hid the early-training misses that hurt the low-positive variants: screen on early checkpoints and random init.

## Implies

Variants that cut positives miss targets early in training; see the stage-2 runs.
