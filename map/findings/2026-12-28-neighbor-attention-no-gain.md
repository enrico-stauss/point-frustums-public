---
type: finding
status: current
basis: measured
date: 2026-12-28
description: "One TFE block that attends to the 3x3 frustums gives no gain over the multi-query TFE after 20 epochs (NDS 0.323 vs 0.328, mAP 0.170 vs 0.171, one run each)"
related: [2026-12-25-neighbor-attention-on-t4.md, ../objects/model/frustum-encoder.md, ../uncertainties/2026-12-28-wider-reach-in-azimuth.md]
superseded_by:
---

# Attention to the 3x3 frustums does not improve the detections

## Result

Validation at the end of the training (epoch 19). The only difference is the second of the three encoder blocks:

| Run | NDS | mAP | mATE | mAOE | mAVE | mAAE |
|---|---|---|---|---|---|---|
| `gallium/tfe-multiquery-colab-b4`, own frustum only | 0.3285 | 0.1713 | 0.663 | 0.675 | 0.644 | 0.222 |
| `gallium/tfe-neighbors`, `[frustum, neighbors, frustum]` | 0.3226 | 0.1704 | 0.665 | 0.746 | 0.641 | 0.207 |

- **AP per class:** gains on pedestrians (+0.013) and cars (+0.007), losses on barriers and motorcycles (-0.014 each).
- **The higher mAOE comes mostly from two rare classes.** Construction vehicles (1.73 vs 1.43 rad) and motorcycles (1.21 vs 1.00 rad) make up 79 % of the difference. A random orientation gives 1.57 rad, so neither run has learned theirs, and with an AP of at most 0.05 they rest on few matches. Cars differ by +0.009 rad and trucks by -0.006 rad; buses are worse by 0.061 rad.
- **Velocity** is the same.

## How it was measured

- Runs: expmgr `gallium/tfe-neighbors` and `gallium/tfe-multiquery-colab-b4`, Colab T4, 18,700 steps, no dropout in neck and head. All 485 shared weights start from the same values.
- Code: branch `tfe-neighbor-attention` @ 90a1e0e1 (before its rebase), plus a local copy of the data stream.
- Output: `training_logs/experiments/gallium/<run>/run/metrics.db`, tags `Metric/*`.

## Caveats

- Only one of the three blocks attended to the neighbors. `attention_windows: [[1, 1], [3, 3], [1, 1]]` expresses that window layout directly, but all blocks now share one cross-frustum `rope`—the run's frustum-relative `longitudinal`/`lateral` encoding in blocks 0 and 2 cannot be mixed with neighbor blocks.
- One run each, so differences of this size may be noise.
- The encoding of the neighbor block was not that of the other blocks at a wider reach: its finest radial wavelength was 1 m instead of 0.25 m, and one of its two azimuthal wavelengths was a single frustum, which looks the same in every frustum. The channels per head (16) were used up. The result holds for the 3x3 frustums with this encoding.

## Implies

- `(1, 1)` (own frustum only) stays the default. `attention_windows` is there for a test of a wider reach in azimuth ([open question](../uncertainties/2026-12-28-wider-reach-in-azimuth.md)).
