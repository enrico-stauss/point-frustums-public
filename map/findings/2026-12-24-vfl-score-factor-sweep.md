---
type: finding
status: current
basis: measured
date: 2026-12-24
description: "score_vfl_factor 0.5 raises mAP by ~5 % on the two best gallium runs (0.171 -> 0.181, 0.157 -> 0.165) but not on the weaker ones; NDS falls only because construction_vehicle drops under the 10 % recall minimum"
related: [2026-11-26-vfl-score-unused.md, 2026-12-24-gallium-radial-depth.md, ../uncertainties/2026-11-26-vfl-score-factor-untested.md]
superseded_by:
---

# A vfl score factor of 0.5 helps once the boxes are good

## Result

Change against factor 0, full val split, `score_threshold` 0.05, 95 % scene bootstrap intervals. NDS9 is the NDS without `construction_vehicle`.

| Run (mAP at 0) | Factor | mAP | NDS | NDS9 |
|---|---|---|---|---|
| `gallium/tfe-multiquery-colab-b4` (0.171) | 0.25 | +0.007 [+0.006, +0.009] | -0.007 [-0.010, +0.011] | +0.009 [+0.006, +0.012] |
| | 0.5 | +0.010 [+0.007, +0.013] | -0.004 [-0.008, +0.015] | +0.012 [+0.009, +0.016] |
| `gallium/max-radial-depth-frames` (0.157) | 0.25 | +0.007 [+0.005, +0.008] | -0.010 [-0.013, +0.009] | +0.007 [+0.006, +0.010] |
| | 0.5 | +0.008 [+0.006, +0.012] | -0.007 [-0.010, +0.016] | +0.011 [+0.008, +0.017] |
| `gallium/tfe-rope-b2` (0.092) | 0.5 | +0.001 [-0.002, +0.003] | -0.013 [-0.029, +0.009] | -0.015 [-0.033, +0.010] |
| `gallium/max-b2` (0.084) | 0.5 | +0.000 [-0.002, +0.002] | -0.018 [-0.032, +0.003] | -0.021 [-0.036, +0.004] |

- **The NDS drop is a cliff of the metric.** A class with recall under 10 % gets all box errors set to 1. In the two best runs the recall of `construction_vehicle` (AP about 0.001) goes from 11 % to 9-10 %, at the limit; in the weaker runs `bicycle` does the same.
- **Large factors collide with the score threshold.** The factor lowers all scores: at 1.0 about 83 and at 2.0 about 50 detections per frame are left of 100, and mAP at 2.0 falls to 0.145-0.158. Without the threshold (top 1000 only) factor 2 still gives 0.159 and 0.176.
- **The vfl score alone is worse** than the class score (mAP 0.132 and 0.143). A geometric mean of both equals factor 0.5.
- At epoch 3 of `gallium/max-radial-depth-with-dropout` the factor changes nothing up to 0.5 (mAP 0.046) and hurts above.

## How it was measured

- Runs: `last.ckpt` of the runs above; one forward pass per frame, every factor scored from it (checked against `Predictions.score_vfl_factor`; factor 0 reproduces the NDS and mAP logged in training)
- Code: each run's snapshot commit; metric of fc7c8b6c
- Script and output: `training_logs/gallium-analysis/` (`vfl_dump.py`, `vfl_eval.py` -> `eval.txt`; `boot.py` -> `boot.txt`)

## Caveats

The factor was chosen and measured on the same val split; the gain is flat between 0.25 and 1, so the choice matters little. One seed per run.

## Implies

Score with 0.5 in new configs; no retraining needed. Judge small NDS differences together with mAP, since one rare class at 10 % recall moves NDS by ~0.015.
