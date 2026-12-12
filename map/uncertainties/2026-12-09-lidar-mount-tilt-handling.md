---
type: uncertainty
status: open
date: 2026-12-09
revisit: 2026-12-23
description: Should the model see a levelled height (or a levelled frame) instead of the mount-tilted LIDAR_TOP frame, whose ground tilt differs by calibration?
related: [../findings/2026-12-09-ground-tilt-in-lidar-frame.md, ../decisions/2026-12-09-next-series-baseline.md]
resolved_by:
---

# How to handle the lidar mount tilt

## Why it matters

The ground in the model's frame is tilted by +2.2°, +0.3° or +1.3°, depending on the calibration. At 50 m that is up to about 1.9 m of height. The flips and rotations of the training augmentations turn the tilt to every direction, which never happens at val.

## What we know

- The calibration explains the tilt; see the [ground tilt finding](../findings/2026-12-09-ground-tilt-in-lidar-frame.md).
- The beam-aligned polar grid needed the sensor frame: in a levelled frame, the beams cross the polar rows with azimuth. Since 2026-12-11 the grid is no longer beam-aligned (56 x 480, [duel](../findings/2026-12-11-polar-rows-duel.md)), so this argument is weaker.

## How to resolve

1. Cheapest: one run with a levelled height channel (z after the calibration's roll and pitch) in place of, or next to, the sensor z. Grid, targets and augmentations stay unchanged.
2. Measure, without retraining, whether the current model's z error and its false positives on the ground depend on the calibration. A dependence would show the tilt costs accuracy.

## Resolution
