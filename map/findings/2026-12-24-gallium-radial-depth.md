---
type: finding
status: current
basis: measured
date: 2026-12-24
description: "gallium at epoch 19 - radial anchor + depth-aware FPN without dropout lifts mAP 0.084 -> 0.157 and removes the far radial bias; the multi-query TFE on top is best (NDS 0.328, mAP 0.171)"
related: [2026-11-29-radial-bias-by-range.md, 2026-12-19-nds-barrier-orientation-mod-pi.md, 2026-12-24-vfl-score-factor-sweep.md, 2026-12-28-neighbor-attention-no-gain.md, 2026-12-30-dropout-hurts-radial-depth.md, ../decisions/2026-12-09-next-series-baseline.md, ../uncertainties/2026-12-24-gallium-bundled-changes.md]
superseded_by:
---

# Radial depth is the big step of the gallium series

## Result

Last checkpoints (epoch 19), full val split (2347 frames), all with the same metric (barrier orientation modulo pi). Recall: visible objects at 20 false positives per frame, 600 ledger frames.

| Run | NDS | mAP | mATE | mAOE | mAVE | Recall | Median centre error |
|---|---|---|---|---|---|---|---|
| `gallium/max-b2` | 0.201 | 0.084 | 0.865 | 0.952 | 0.880 | 42.0 % | 0.59 m |
| `gallium/tfe-rope-b2` | 0.210 | 0.092 | 0.876 | 0.930 | 0.843 | 43.7 % | 0.55 m |
| `gallium/pointpillars` | 0.275 | 0.159 | 0.586 | 0.789 | 1.209 | 51.4 % | 0.20 m |
| `gallium/max-radial-depth-frames` | 0.309 | 0.157 | 0.674 | 0.711 | 0.719 | 53.9 % | 0.27 m |
| `gallium/tfe-multiquery-colab-b4` | 0.328 | 0.171 | 0.663 | 0.675 | 0.644 | 57.4 % | 0.25 m |

Differences with 95 % scene bootstrap intervals (59 scenes):

| Comparison | mAP | NDS |
|---|---|---|
| tfe-rope - max | +0.008 [+0.002, +0.011] | +0.009 [-0.006, +0.036] |
| radial - max | +0.073 [+0.064, +0.080] | +0.108 [+0.081, +0.129] |
| multi-query - radial | +0.014 [+0.009, +0.019] | +0.020 [+0.001, +0.038] |
| radial - PointPillars | -0.002 [-0.021, +0.011] | +0.034 [-0.003, +0.044] |
| multi-query - PointPillars | +0.012 [-0.004, +0.024] | +0.053 [+0.017, +0.067] |

- **Radial bias.** Median signed radial error at 30-50 m: max +0.73 m, tfe-rope +0.88 m, radial -0.04 m, multi-query -0.02 m (objects found by all five runs).
- **PointPillars** keeps the lead on vehicles (AP car 0.485 vs 0.437, bus 0.198 vs 0.110, truck 0.106 vs 0.063) and in centre error; the multi-query run leads on traffic cones (0.352 vs 0.194), barriers (0.231 vs 0.135) and pedestrians (0.405 vs 0.361). PointPillars' NDS suffers from velocity (mAVE above 1 scores 0).
- **Context.** With only the points of the objects left (solo probe), recall falls to 31 % (radial) and 19 % (multi-query), against 48 % for PointPillars.

## How it was measured

- Runs: the five above, `last.ckpt`; ledgers of 600 val frames
- Code: each run's snapshot commit; metric of `gallium/max-radial-depth-frames` (fc7c8b6c)
- Script and output: `training_logs/gallium-analysis/` (`vfl_dump.py`, `vfl_eval.py` -> `eval.txt`; `boot.py` -> `boot.txt`; `duel.py` -> `duel.txt`)

## Caveats

One seed per run: the intervals cover the choice of scenes, not the training noise. The radial run changes three things at once (anchor, depth-aware FPN, dropout 0.1 -> 0) and the multi-query run several more ([bundled changes](../uncertainties/2026-12-24-gallium-bundled-changes.md)); dropout was isolated later ([dropout hurts](2026-12-30-dropout-hurts-radial-depth.md)). The NDS logged by the first three runs is 0.005-0.017 lower than here (old barrier metric). The 600 ledger frames cover only the first 1800 of the 2347 val frames.

## Implies

Radial anchor and depth-aware FPN belong in the next baseline. The far radial bias of [2026-11-29](2026-11-29-radial-bias-by-range.md) came from regressing the absolute distance.
