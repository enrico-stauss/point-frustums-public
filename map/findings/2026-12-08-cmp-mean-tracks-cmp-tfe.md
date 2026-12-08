---
type: finding
status: current
basis: measured
date: 2026-12-08
description: cmp-mean and cmp-tfe have nearly the same losses and metrics throughout training
related: [../uncertainties/2026-12-08-does-tfe-only-average.md, 2026-12-02-tfe-no-gain-over-max.md]
superseded_by:
---

# Mean pooling tracks the TFE closely

## Result

Losses and metrics of `cmp/cmp-mean` and `cmp-tfe` are nearly the same over training.

## How it was measured

expmgr comparison of the two runs. The run is in its last epoch (5 of 6 validations on 2026-12-08); update with the final values.

## Caveats

Similar curves do not prove the same function.

## Implies

Suggests the TFE mostly averages; the attention probe tests this directly.
