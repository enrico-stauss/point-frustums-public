---
type: finding
status: current
basis: measured
date: 2026-12-02
description: cmp-tfe reaches NDS 0.101 / mAP 0.044 - no gain over cmp-max, 30% slower; uniform self-attention costs only 0.018 mAP
related: [../uncertainties/2026-12-08-does-tfe-only-average.md, 2026-12-08-cmp-mean-tracks-cmp-tfe.md]
superseded_by:
---

# The TFE does not beat max pooling

## Result

- cmp-tfe final NDS 0.101, mAP 0.044 vs cmp-max 0.105 / 0.052; 30% slower.
- No encoder is better on AOE/AVE: flip-insensitive AOE ~0.65-0.74 rad, flat across points in box; moving AVE 2.6-2.8 vs 3.2 for a zero-velocity baseline.
- Replacing the self attention with uniform weights costs 0.018 mAP; output n95 dimensionality 10.

## How it was measured

Object errors: `training_logs/object-errors/compare.log`.

## Caveats

Single seed. The uniform swap was an early, coarse probe.

## Implies

The TFE might be a learned mean; the attention probe tests this.
