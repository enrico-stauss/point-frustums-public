---
type: finding
status: current
basis: measured
date: 2026-12-08
description: cmp series geometry - 360x40 frustums of 1x1 deg, 10 sweeps, median 11 points per nonempty frustum
related: [../objects/model/frustum-encoder.md]
superseded_by:
---

# Frustum geometry of the cmp series

## Result

- 360 x 40 frustums of 1 deg x 1 deg (azimuth -180..180, polar 80..120 deg), 10 sweeps.
- Median 11 points per nonempty frustum.
- Frustum width: ~3.5 cm at 2 m, ~1 m at 60 m.
- Timestamps come in multiples of 0.05 s (the sweep spacing).

## How it was measured

cmp experiment configs (`n_splits_azi: 360`, `sweeps: 10`); point counts from the data. `date` is when the statistics were computed.

## Caveats

The `main` default config is 480 x 40 with polar 60..100 deg (`configs/models/point_frustums.yaml` at the time), not this. The segment-attention ReadMe quotes 32-52 points on *average* per nonempty frustum on mini: a mean over a skewed distribution on a different subset; not directly comparable.

## Implies

Within-frustum detail at range is coarse (1 m wide at 60 m); near frustums are tiny.
