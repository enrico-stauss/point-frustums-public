---
type: finding
status: current
basis: measured
date: 2026-12-01
description: Max vs mean+std pooling end equal (NDS 0.105/0.117, mAP 0.052/0.050); the encoder uses ~16-24 of 64 dims
related: [../objects/model/frustum-encoder.md, ../decisions/2026-12-01-max-pooling-fix-without-isolated-run.md]
superseded_by:
---

# Pooling choice barely matters; the encoder is far from full

## Result

- cmp-max vs cmp-meanstd final: NDS 0.105 / 0.117, mAP 0.052 / 0.050: no real difference.
- The PointNet-like encoder (11 -> 64 -> 64 per point, ~9k/13k params) uses ~16-24 of 64 dims; a rank-32 projection is free at every stage, rank 16 nearly free. Both converge to the same output dimensionality (n95 18/19).
- Inputs that matter: radial >> z, timestamp, intensity; the delta decorators ~0 except delta_r_min and delta_pol. For mean+std both halves matter about equally.
- Max pooling started from 0: 49% of pooled maxima clipped to 0.

## How it was measured

`training_logs/layer-usage/encoder_usage.py`; output `cmp-{max,meanstd}-encoder.{json,log}`.

## Caveats

Single seed each.

## Implies

Encoder capacity is not the bottleneck at this resolution.
