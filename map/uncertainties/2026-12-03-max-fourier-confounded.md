---
type: uncertainty
status: open
date: 2026-12-03
revisit: 2026-12-29
description: cmp-max-fourier vs cmp-max mixes the Fourier features with the max-pooling fix
related: [../findings/2026-12-08-cmp-series-change-effects.md, ../decisions/2026-12-01-max-pooling-fix-without-isolated-run.md, ../findings/2026-12-08-tfe-fourier-worse-fit.md]
resolved_by:
---

# Fourier on max pooling is confounded

## Why it matters

Any difference could be the max fix rather than the features.

## What we know

cmp-max-fourier runs on `encoder-pooling` (with the fix); cmp-max ran without it. The TFE variant (cmp-tfe-fourier) pools by cross attention and was worse than cmp-tfe. cmp-max-fourier was stopped after epoch 4 (2026-12-08): level with cmp-max on NDS (0.0451 vs 0.0454), val loss 9.62 vs 10.47; no final result.

## How to resolve

Accept the confound (the user judged the fix irrelevant), or compare with any later max run that has the fix and no features.

## Resolution
