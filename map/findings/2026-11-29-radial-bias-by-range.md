---
type: finding
status: current
basis: measured
date: 2026-11-29
description: Far objects (>30 m) keep a +0.4 m radial bias that training does not remove; near bias flips negative
related: [../objects/model/point-frustums-runtime.md]
superseded_by:
---

# Radial bias by range

## Result

Signed radial error mean for 0-10/10-20/20-30/30-40/40-60 m: ot-baseline epoch 4 +0.08/+0.20/+0.41/+0.43/+0.40 (std 0.63-0.95); parts12-const-20ep epoch 28 -0.23/-0.25/+0.02/+0.36/+0.39 (std 0.62-0.85). The near bias flips negative with training (pedestrians -0.45, the front surface); the far bias stays.

## How it was measured

`training_logs/nms-eval/nms_eval.py`, 1200 val samples; errors in `training_logs/nms-eval/errors-{baseline,epoch28}.pt`.

## Caveats

Two checkpoints only.

## Implies

The user considers the radial distance one of the most important losses; a radial error in meters metric was proposed (open question).
