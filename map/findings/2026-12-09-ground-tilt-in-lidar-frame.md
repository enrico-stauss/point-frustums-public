---
type: finding
status: current
basis: measured
date: 2026-12-09
description: "In the LIDAR_TOP frame the ground rises forward by 1.7 deg (median); this is the lidar's mount pitch, which differs by calibration (+2.65 / -0.31 / +1.39 deg) and which the calibration explains"
related: [2026-12-09-beam-geometry-vs-grid.md, ../decisions/2026-12-09-next-series-baseline.md, ../objects/data/augmentations.md]
superseded_by:
---

# The ground is tilted in the model's frame because the lidar is mounted pitched

## Result

Slopes are in degrees. Positive means the ground rises forward or to the left. Medians are over 8617 train samples, with [p10, p90] in brackets.

| | Sensor frame (model) | Ego frame (after calibration) | Global (after ego pose) | Calibrated mount pitch |
|---|---|---|---|---|
| Forward, all | +1.68 [+0.72, +2.48] | −0.22 [−0.76, +0.39] | −0.26 [−1.48, +0.69] | +1.39 / +2.65 |
| Forward, n008, calibration A (4054 samples, 102 scenes) | +2.22 | −0.43 | | +2.65 |
| Forward, n008, calibration B (597 samples, 15 scenes) | +0.27 | +0.58 | | −0.31 |
| Forward, n015 (3966 samples, 100 scenes) | +1.34 | −0.05 | | +1.39 |

- **Constant per calibration.** The forward slope in the sensor frame stays the same within a calibration: the scene medians spread by about 0.3° within a scene and +1.0 to +2.4° across scenes. Removing the calibrated rotation brings it to about −0.2°, so the calibration knows the tilt.
- **What remains is the road.** The residual ego-frame slope and the global-frame slopes vary from scene to scene (p10–p90 of the scene medians: −1.4 to +0.6°).
- **The trend you saw.** In the sensor frame, ground points more than 5 m ahead sit 0.21 m above the plane's centre, and points more than 5 m behind sit 0.25 m below it (medians). At 50 m, 2.2° is a height difference of about 1.9 m.
- **Lateral slope.** The mount roll is small (−0.17 / −0.34°). The lateral slope depends on the vehicle: Boston n008 −0.30°, Singapore n015 +1.09° in the ego frame. The sign follows the side of the road (right-hand vs left-hand traffic), so it is probably road camber or curbs in the fit, not the mount.

## How it was measured

- **Script:** `training_logs/ground-tilt/ground_tilt.py` and `summarize.py`. Output: `training_logs/ground-tilt/train/` (`samples.json`, `report.md`).
- **Data:** all 8617 samples of the streamed train split, keyframe points only.
- **Ground fit:** a RANSAC plane (band 8 cm, normal within 10° of vertical) on the points 3–25 m away and 1–3 m below the sensor, then least squares on the inliers.
- **Ego and global planes:** the inliers are rotated with the sample's `LIDAR_TOP` calibration and its ego pose, then fitted again.

## Caveats

- **The planes are local.** They cover 3–25 m. On curved roads, ramps and kerbs the fit is not one plane.
- **The lateral slope** includes the sidewalk and curb side of the road.

## Implies

- **The model must learn three ground planes.** It works in the sensor frame (`coos: LIDAR_TOP`), and the tilt changes with the vehicle and its calibration. Heights (box centre z, the z channel) mean different things per calibration.
- **The train augmentations create tilts that never occur at val.** RandomRotate (about the sensor's z axis) and RandomFlipHorizontal turn this tilt into ground that rises sideways or backwards.
- **Options, none decided:**
  - Give the encoder a levelled height (the z after the calibration's roll and pitch) as an input channel, and keep the beam-aligned polar grid in the sensor frame.
  - Level the whole frame. The beams then cross polar rows with azimuth, by up to ±2.65°.
  - Rotate the augmentations about the levelled vertical.

## Polar coverage (same run)

The 80–120° window loses 3.27% of the keyframe points: the upward beam takes 2.41% and the downward beam 0.87%. Across all sweeps it loses 4.58%. A window of 78.5–121.5° keeps all of them.
