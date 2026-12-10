---
type: finding
status: current
basis: measured
date: 2026-12-04
description: Normalize values came from 41 mini samples; full trainval-train stats differ little; inputs already ~N(0,1)
related: [../decisions/2026-12-04-normalization-stats-no-rerun.md, ../objects/data/augmentations.md]
superseded_by:
---

# Lidar normalization statistics

## Result

- cmp runs normalize z / intensity / timestamp / radial with mean [-0.6121, 18.2659, 0.2472, 13.51], std [2.1382, 20.4559, 0.1445, 12.9925], computed 2026-11-22 from 41 mini samples. The `main` defaults in `configs/datasets/nuscenes.yaml` (z mean +1.1974) come from an older 3-sample script.
- Exact over all 8617 trainval-train samples (2.1B points), within the polar FOV: mean [-0.7806, 19.2992, 0.2468, 13.5057], std [1.9377, 20.0042, 0.1442, 13.0780].
- Under the old values the decorated inputs have std 0.91-1.01. Off: delta_r and delta_z decorator scales (std 0.44, 0.45).

## How it was measured

`training_logs/norm-stats/lidar_statistics.py`, output `trainval-train.{pt,log}`; branch `lidar-statistics`.

## Caveats

None.

## Implies

No rerun; adopt in the next baseline.
