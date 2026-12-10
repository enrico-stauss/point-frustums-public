---
type: finding
status: current
basis: measured
date: 2026-12-03
description: At equal points per box, recall rises steeply with angular extent; the TFE is worst on compact dense objects
related: [../uncertainties/2026-12-03-finer-resolution-vs-stronger-encoder.md]
superseded_by:
---

# Recall depends on angular extent

## Result

No target fits in one frustum (height dominates). With 5-19 points in the box, recall is 3-4% at <= 2 frustums of extent, 15% at 2-3, 37% at 3-4, 48% at 4-8, for all encoders. The TFE is worst on compact dense objects (<= 2 frustums, 20-99 points: 3% vs 18-20%).

## How it was measured

`training_logs/object-errors/compare_extent.log`.

## Caveats

Final checkpoints of cmp-max, cmp-meanstd, cmp-tfe; single seed.

## Implies

Finer resolution and more candidates per small target may matter more than a stronger encoder (hypothesis, see the uncertainty).
