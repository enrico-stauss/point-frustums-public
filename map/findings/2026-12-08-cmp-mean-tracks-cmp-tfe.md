---
type: finding
status: current
basis: measured
date: 2026-12-08
description: "cmp-mean ends level with cmp-tfe: NDS 0.112 vs 0.101, mAP 0.046 vs 0.044, val loss 7.92 vs 7.77"
related: [../uncertainties/2026-12-08-does-tfe-only-average.md, 2026-12-02-tfe-no-gain-over-max.md]
superseded_by:
---

# Mean pooling tracks the TFE closely

## Result

Losses and metrics of `cmp/cmp-mean` and `cmp-tfe` are nearly the same over training. Final (epoch 11): cmp-mean NDS 0.112, mAP 0.046, val loss 7.92; cmp-tfe NDS 0.101, mAP 0.044, val loss 7.77. The differences are within the noise of the series.

## How it was measured

expmgr comparison of the two runs; final scalars from their metrics databases (cmp-mean finished 2026-12-08).

## Caveats

Similar curves do not prove the same function.

## Implies

A learned mean reaches what the TFE reaches. The attention probe shows the TFE still uses non-uniform attention ([probe](2026-12-08-tfe-attention-is-used.md)): it gains nothing over a mean in aggregate, rather than being a mean.
