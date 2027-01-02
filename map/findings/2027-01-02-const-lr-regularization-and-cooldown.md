---
type: finding
status: current
basis: measured
date: 2027-01-02
description: "Constant LR (0.002) with WD/EMA/DropPath/RandomScale/RandomTranslate eliminates overfitting (val loss 5.489 vs 5.539, mAP 0.1583 vs 0.1571) but trails one-cycle on NDS (0.2905 vs 0.3089); dropping geometric augs for the last 2 epochs raises mAP (+0.0041) more than LR cooldown (+0.0027)"
related: [2026-12-24-gallium-radial-depth.md, 2026-12-30-dropout-hurts-radial-depth.md, ../objects/data/augmentations.md, ../objects/model/point-frustums-runtime.md]
superseded_by:
---

# Regularized constant LR closes the overfitting gap and matches mAP, but trails one-cycle on NDS

## Result

All runs share the `gallium/max-radial-depth-frames` architecture on the 2,347-frame gallium val split. The regularized constant-LR run (`max-radial-depth-const-lr`) bundles `lr: 0.002` (`constant`, `warmup_steps: 500`), `weight_decay: 0.03`, `ema_decay: 0.999`, `drop_path: 0.05` (neck and head), `RandomScale` (`[0.95, 1.05]`, `p=0.8`), and `RandomTranslate` (`std=0.2 m`, `p=0.8`).

**Early check at epoch 5 (step 5,609)** against an unregularized constant-LR run stopped at 33 %:

| Run | Val NDS | Val mAP | Train NDS | `Loss/sum/val` | `Loss/sum/train` |
|---|---|---|---|---|---|
| `gallium/max-radial-depth-frames` (`one_cycle` 0.005) | 0.1864 | 0.0889 | 0.2617 | 6.484 | 5.736 |
| `gallium/gallium-max-radial-depth-const-lr-noreg` (`const` 0.002, no reg) | 0.2143 | 0.1058 | 0.3102 | 6.231 | 5.548 |
| `gallium/max-radial-depth-const-lr` (`const` 0.002 + reg) | 0.2256 | 0.1082 | 0.2504 | 6.110 | 6.021 |

**End of training at epoch 19 (step 18,699)**, including two 2-epoch ablations resumed from epoch 17 (`17-16830.ckpt`, step 16,829: NDS `0.2891`, mAP `0.1559`):

| Run | NDS | mAP | mATE | mASE | mAOE | mAVE | mAAE | `Loss/sum/val` | `Loss/sum/train` | Train NDS |
|---|---|---|---|---|---|---|---|---|---|---|
| `gallium/max-radial-depth-frames` (`one_cycle`) | 0.3089 | 0.1571 | 0.674 | 0.377 | 0.711 | 0.719 | 0.216 | 5.539 | 4.047 | 0.4635 |
| `gallium/max-radial-depth-const-lr` | 0.2905 | 0.1583 | 0.674 | 0.418 | 0.698 | 0.831 | 0.266 | 5.489 | 5.181 | 0.3284 |
| `gallium/max-radial-depth-const-lr-ep17-lrdecay` (`lr -> 0.0003`) | 0.2912 | 0.1610 | 0.668 | 0.416 | 0.663 | 0.867 | 0.278 | 5.467 | 5.203 | 0.3566 |
| `gallium/max-radial-depth-const-lr-ep17-noaug` (drop Scale+Translate) | 0.2905 | 0.1624 | 0.673 | 0.416 | 0.686 | 0.848 | 0.284 | 5.514 | 5.361 | 0.3366 |

- **Overfitting gap largely gone, val loss lower.** Train-val NDS gap drops from 0.155 (`frames`) to 0.038 (`const-lr`), and `Loss/sum/val` beats `one_cycle` (5.489 vs 5.539; 5.467 after LR cooldown).
- **mAP matches/beats `one_cycle`, but NDS lags through box attributes.** `const-lr` reaches 0.1583 mAP (0.1610 with cooldown, 0.1624 without geometric augs) vs 0.1571 for `one_cycle`, and matches mATE (0.674) and beats mAOE (0.698 vs 0.711). The entire -0.0184 NDS deficit comes from worse mAVE (0.831 vs 0.719), mASE (0.418 vs 0.377), and mAAE (0.266 vs 0.216).
- **Dropping geometric augs (`RandomScale` + `RandomTranslate`) for 2 epochs gained more mAP (+0.0041) than cooling LR from 0.002 to 0.0003 (+0.0027)** without changing LR at all. `RandomTranslate` with `std = 0.2 m` is larger than a 0.75 deg frustum cell up to ~15 m and perturbs coordinates independently of velocity/ego motion.
- **2-epoch LR cooldown improved mAOE (0.698 -> 0.663) and val loss (5.489 -> 5.467)**, but did not recover mAVE (0.867) or mASE (0.416) within two epochs.

## How it was measured

- Runs: expmgr `gallium/max-radial-depth-frames`, `gallium/gallium-max-radial-depth-const-lr-noreg`, `gallium/max-radial-depth-const-lr`, `gallium/max-radial-depth-const-lr-ep17-lrdecay`, `gallium/max-radial-depth-const-lr-ep17-noaug`.
- Code: branch `regularization` (PR #217), snapshots `f907d1ad`, `b767b540`, `e3a6361b` (and `fc7c8b6c` for baseline).
- Output: `training_logs/experiments/gallium/<run>/run/metrics.db`, tags `Metric/*`, `Loss/sum/*`.

## Caveats

- One seed per run.
- Five regularization changes plus the constant-LR schedule were bundled into `max-radial-depth-const-lr`, so individual contributions (weight decay, EMA, DropPath, `RandomScale`, `RandomTranslate`) are not isolated.
- `ep17-noaug` removed both `RandomScale` and `RandomTranslate` together, and `ep17-lrdecay` stepped directly to `0.0003` for only 2 epochs (with `ema_decay = 0.999`, ~1,870 steps is less than two EMA time constants, so EMA weights lagged the cooldown).

## Implies

- Drop `RandomTranslate` (keep `RandomScale`) and drop head `DropPath` in the next series; keep `weight_decay`, `ema_decay`, and neck `drop_path`.
- When training with a constant-LR (WSD) schedule, compare runs only after a shared cooldown phase long enough for EMA weights to catch up.
