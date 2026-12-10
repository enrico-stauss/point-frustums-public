---
type: finding
status: current
basis: measured
date: 2026-11-29
description: Quality-mass dynamic k means more coverage early (0.9% vs 3.6% missed at init) but more poor positives later
related: [../decisions/2026-11-29-quality-mass-dynamic-k-for-cmp.md, 2026-11-28-entropic-ot-positives-exceed-k.md]
superseded_by:
---

# Quality-mass k behaves like "more coverage"

## Result

On trained checkpoints (even epoch 28) the qualities p^0.5 * IoU^0.5 are low, so quality-mass k is about 11-15 (C barely matters): 4.7-6.6 positives per target vs 3-4 for the baseline, ~50% of positives with IoU < 0.1 vs 29%. At random init it misses 0.9% of targets vs 3.6%.

## How it was measured

- Checkpoints: random init, `ot-rho10` epoch 2, `ot-beta2-kappa2` epoch 4, `parts12-const-20ep` epoch 28.
- Code: `ot-quality-mass-k` (7f142e2, 9d7c9eb). Output: `training_logs/ot-screen/screen4-*.csv`.

## Caveats

Screen only; the training effect is confounded with everything else in the cmp series.

## Implies

Used for the cmp series by the user's choice.
