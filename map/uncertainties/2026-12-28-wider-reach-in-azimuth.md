---
type: uncertainty
status: open
date: 2026-12-28
revisit: 2027-01-25
description: "Does attention to more frustums along the azimuth, and none above and below, help where the 3x3 frustums did not?"
related: [../findings/2026-12-28-neighbor-attention-no-gain.md, ../objects/model/frustum-encoder.md]
resolved_by:
---

# Does a wider reach in azimuth help the frustum encoder?

## Why it matters

It decides whether the attention to neighbors is worth keeping, or whether the context between frustums is left to the neck.

## What we know

- The 3x3 frustums gave [no gain](../findings/2026-12-28-neighbor-attention-no-gain.md), on one run and with a coarser radial encoding than the other blocks.
- Hypotheses from the review of that run, none of them tested: objects extend over more columns than rows; the rows above and below add ground and background points; and a fast car crosses far more than one frustum within the sweeps, so a reach of one cannot help the velocity.
- Point pairs per layer, mean of 7 real frames (480 x 56, at most 64 points per frustum), `training_logs/colab-cuda/neighbors/pairs.py`:

| Frustums | own | 1x3 | 1x5 | 1x7 | 3x3 |
|---|---|---|---|---|---|
| Pairs | 4.5M | 13.0M | 21.4M | 29.6M | 31.0M |

Three 1x3 blocks have 39.0M pairs, one 3x3 block and two of the own frustum 40.0M.
- Whole encoder on an M1 Pro, all three blocks with neighbors: 1x3 takes 4 % longer than the own frustum, 1x5 7 %, 3x3 15 %.

- `gallium/tfe-neighbors-h3x2` (1x3 in blocks 1 and 2, own frustum in block 0, trained on an earlier version with separate frustum-relative `rope` in block 0) finished slightly above the baseline at epoch 19: NDS **0.3318** vs. 0.3285, mAP **0.1734** vs. 0.1713 (one run each, so this may still be noise, and its block-0 `longitudinal`/`lateral` encoding cannot be reproduced identically under the single `rope`).

## How to resolve

One training against `gallium/tfe-multiquery-colab-b4` under the single cross-frustum `rope` with wider azimuthal reach—either `attention_windows: [[1, 5], [1, 5], [1, 5]]`, or expanding windows such as `[[1, 1], [1, 3], [1, 5]]`. With 16 channels per head there is room for 8 wavelengths: azimuthal 1 and 6 (or 8) frustums, polar 1 frustum, radial 0.25, 1 and 4 m, timestamp 0.2 and 1 s.

- Better on mAP, and on the AOE of cars, trucks and buses: repeat with a second seed.
- No difference: drop the attention to neighbors and leave the context to the neck.

## Resolution
