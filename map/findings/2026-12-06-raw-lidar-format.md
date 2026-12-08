---
type: finding
status: current
basis: measured
date: 2026-12-06
description: Raw LIDAR_TOP format facts - ring column, 32-point firing blocks, ~40% dummy no-return points the loader drops
related: [../decisions/2026-12-06-object-insertion-synthetic-meshes.md, ../objects/data/nuscenes-data.md]
superseded_by:
---

# Raw nuScenes lidar format

## Result

- The 5th float of a raw `.bin` point is the ring (0-31); points come in firing blocks of 32 sorted by ring, ~1085 blocks per sweep (~0.33 deg).
- No-returns are stored as a dummy point at ~0.43 m (~40% of points), dropped by the loader's 1 m filter; the loader also drops the ring column.
- Sweeps are merged into the reference frame; sweep origins are not stored; the timestamp is float16 in the streamed format.
- Beam elevations: 32 fixed values from -30.67 to 10.67 deg in 1.33 deg steps.

## How it was measured

Raw LIDAR_TOP files of v1.0-mini.

## Caveats

Mini only; raw trainval lidar is not on disk.

## Implies

Insertion synthesizes rays from the beam grid; no re-export needed.
