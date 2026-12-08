---
type: decision
status: active
date: 2026-12-01
description: Fix scatter max pooling (include_self=False, 7320cf8) without an isolated run
related: [../findings/2026-12-01-encoder-capacity-max-vs-meanstd.md, ../uncertainties/2026-12-03-max-fourier-confounded.md]
superseded_by:
---

# Fix the max pooling, no dedicated run

## Decision

`symmetrize_max` initialized the output with zeros, so negative maxima clipped to 0 (49% of pooled maxima in cmp-max). Fixed with `include_self=False` in 7320cf8 on `nms-half-diagonal`. The user considers it irrelevant and wants it committed with the NMS chain, without an isolated run. `main` still has the old behavior (`point_frustums/models/backbones/frustum_encoder.py:45`).

## Why

The user judged the effect irrelevant; max and mean+std already ended close (see the finding), so a run is not worth the GPU time.

## Rejected

- An isolated cmp-max rerun with the fix.

## Consequences

cmp-max, cmp-max-shared, cmp-max-ub4 and cmp-max-lr5 ran with the old max; later forks with the new one. Any comparison across the fix is confounded.

## Reopen when

A max-pooling run beats or trails the baseline by a margin that matters for a decision.
