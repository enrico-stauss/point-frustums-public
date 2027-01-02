---
type: finding
status: current
basis: measured
date: 2026-12-30
description: "Dropout2d (0.1) in the neck or head hurts gallium/max-radial-depth-frames across every metric (NDS 0.3089 -> 0.2744 neck-only, 0.2674 neck+head; mAP 0.1571 -> 0.1413, 0.1279)"
related: [2026-12-24-gallium-radial-depth.md, 2027-01-02-const-lr-regularization-and-cooldown.md, ../uncertainties/2026-12-24-gallium-bundled-changes.md]
superseded_by:
---

# Dropout2d in the neck or head hurts radial-depth performance

## Result

Validation at epoch 19 (step 18,699) on the 2,347-frame gallium val split. The only config difference across the three runs is `fpn.dropout` and `head.dropout` (all use `one_cycle` lr `0.005`, max pooling, radial anchor, and depth-aware FPN):

| Run (fpn / head dropout) | NDS | mAP | mATE | mASE | mAOE | mAVE | mAAE | `Loss/sum/val` | `Loss/sum/train` | Train NDS |
|---|---|---|---|---|---|---|---|---|---|---|
| `gallium/max-radial-depth-frames` (0.0 / 0.0) | 0.3089 | 0.1571 | 0.674 | 0.377 | 0.711 | 0.719 | 0.216 | 5.539 | 4.047 | 0.4635 |
| `gallium/max-radial-depth-neck-dropout` (0.1 / 0.0) | 0.2744 | 0.1413 | 0.718 | 0.398 | 0.845 | 0.780 | 0.221 | 5.658 | 4.742 | 0.4003 |
| `gallium/max-radial-depth-with-dropout` (0.1 / 0.1) | 0.2674 | 0.1279 | 0.708 | 0.410 | 0.889 | 0.743 | 0.216 | 5.838 | 5.626 | 0.2594 |

- **Neck-only `Dropout2d` still hurts.** It narrows the train-val NDS gap (0.155 -> 0.126), but validation loss worsens (5.539 -> 5.658), mAP drops by 0.0158, and NDS drops by 0.0345 (mostly through mAOE +0.134 rad and mAVE +0.061).
- **Adding head `Dropout2d` underfits severely.** Train NDS drops to 0.2594 (below validation NDS), val loss rises to 5.838, and mAP falls by 0.0292.
- **Most of the `max-b2` -> `max-radial-depth-frames` jump is NOT dropout.** Even with identical 0.1 / 0.1 dropout, radial anchor + depth-aware FPN lifts NDS from 0.1957 (`max-b2`) to 0.2674 and mAP from 0.0842 to 0.1279; dropping 0.1 / 0.1 dropout adds another +0.0415 NDS / +0.0292 mAP on top.

## How it was measured

- Runs: expmgr `gallium/max-radial-depth-frames` (continued from epoch-1 `gallium/max-radial-depth` checkpoint), `gallium/max-radial-depth-neck-dropout`, `gallium/max-radial-depth-with-dropout`; all 20 epochs, 18,700 optimizer steps.
- Code: snapshots `fc7c8b6c`, `28827c08`, `29015256` (identical model code; `radial_depth` + `DepthContextBlock` merged to `main` in `3742cfeb`).
- Output: `training_logs/experiments/gallium/<run>/run/metrics.db`, tags `Metric/*` and `Loss/sum/*`.

## Caveats

One seed per run. Only `Dropout2d` at `p = 0.1` was tested; smaller rates or plain feature dropout were not run. `max-radial-depth-frames` resumed from epoch 1 of `max-radial-depth` rather than running uninterrupted from step 0.

## Implies

Keep `fpn.dropout: 0.0` and `head.dropout: 0.0`. Address the train-val overfitting gap with weight decay, DropPath, EMA, and data augmentations instead ([const-lr and regularization](2027-01-02-const-lr-regularization-and-cooldown.md)). Resolves the dropout part of [bundled gallium changes](../uncertainties/2026-12-24-gallium-bundled-changes.md).
