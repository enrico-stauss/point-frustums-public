---
type: finding
status: superseded
basis: measured
date: 2026-12-09
description: "The 32 beams sit 1.333 deg apart (79.33-120.66 deg polar), 0.33 deg azimuth step per sweep; the 40-row 80-120 grid cuts 2 beams and splits others across rows"
related: [2026-12-11-polar-rows-duel.md, 2026-12-08-frustum-geometry.md, ../decisions/2026-12-09-next-series-baseline.md, ../objects/model/frustum-encoder.md]
superseded_by: 2026-12-11-polar-rows-duel.md
---

# Polar rows should follow the beams; only the azimuth has spare resolution

## Result

**Polar.** The 32 beams of LIDAR_TOP are spaced 1.333° apart (±0.01°). Their median polar angles in the sensor frame run from 79.33° to 120.66°. A single beam's spread is narrow (5–95%: about 0.2° for ring 20, more for the low rings near the vehicle).
- **Today's grid** (40 rows of 1° over 80–120°) holds 30 beams in 40 rows. It cuts the top beam (79.33°) and the bottom beam (120.66°). It also puts some beams exactly on a row edge, so their points split across two rows, and leaves rows with about a third of the typical count.
- **60 rows of 0.667° over 80–120°** put every beam centre exactly on a row edge (80 + 0.667 + 1.333k). Every beam is split between two rows by noise, which adds no vertical information.
- **A beam-aligned grid** (32 rows of 1.333° over 78.67–121.33°) gives exactly one beam per row. With rounder bounds, 32 rows over 78.5–121.5° (1.344°) keep each beam within 0.16° of its row centre. Over the whole train split, the 80–120° window loses 3.27% of the keyframe points (2.41% upward beam, 0.87% downward) and 4.58% of all points.

**Azimuth.** A beam fires 1085 times per sweep, an azimuth step of 0.33°. A 0.75° frustum (480 columns) still holds about 2 firings per beam and sweep, before the 10 sweeps add more. The azimuth can go finer; the polar axis cannot.

## How it was measured

- Raw `data/nuscenes/samples/LIDAR_TOP/*.pcd.bin` (x, y, z, intensity, ring), points beyond 1.5 m.
- 40 random keyframes for the polar angles and 10 for the azimuth step (rings 5, 15, 25).
- The polar angle is taken from the sensor origin, as in the model: `coos: LIDAR_TOP`. The train augmentations rotate about z and flip, which leaves the polar angle unchanged.

## Caveats

- **Keyframes only.** In past sweeps the vehicle has moved, so near points smear somewhat in polar angle. The beam-to-row match is exact only for the current sweep.
- **Hardware.** This applies to nuScenes' HDL-32E only.

## Implies

- ~~Choose the polar grid by the beams (32 rows).~~ Superseded (2026-12-11): the [duel of 32 vs 40 rows](2026-12-11-polar-rows-duel.md) shows that 40 non-aligned rows find more objects than 32 beam-aligned ones. The beam positions measured here still hold; the next series uses square 0.75° cells (56 x 480 over 79–121°, [next-series baseline](../decisions/2026-12-09-next-series-baseline.md)).
- The current cmp grid has been dropping 2 of the 32 beams.
