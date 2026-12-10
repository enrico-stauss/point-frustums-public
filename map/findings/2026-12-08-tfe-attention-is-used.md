---
type: finding
status: current
basis: measured
date: 2026-12-08
description: "cmp-tfe's attention is not a mean: uniform self attention drops NDS 0.102 -> 0.079; uniform pooling raises the velocity loss 1.27 -> 1.51"
related: [../uncertainties/2026-12-08-does-tfe-only-average.md, 2026-12-08-cmp-mean-tracks-cmp-tfe.md, 2026-12-08-velocity-learned-slowly.md, ../objects/model/frustum-encoder.md]
superseded_by:
---

# The trained TFE relies on non-uniform attention, but it gains nothing over a mean overall

## Result

**Entropy.** The entropy is normalized: 1 means uniform attention, which is a mean. Peak is max weight × n.

| Layer / head | Overall entropy | Peak | Range trend |
|---|---|---|---|
| self L0 H0 | 0.75 | 4.2 | 0.79 at 0–10 m → 0.59 at 40–50 m |
| self L0 H1 | 0.71 | 5.2 | the opposite trend |
| self L1 H0 | 0.89 | 3.1 | 0.94 → 0.67 |
| self L1 H1 | 0.91 | 2.6 | 0.94 → 0.78 |
| cross (pooling) | 0.87 | 3.2 | flat; most uniform beyond 50 m (0.94) |

**Swaps.** The same checkpoint with the attention weights replaced:

| Variant | NDS | mAP | Loss sum | Radial loss | Velocity loss |
|---|---|---|---|---|---|
| normal | 0.102 | 0.044 | 7.80 | 1.55 | 1.27 |
| self_uniform | 0.079 | 0.028 | 8.66 | 1.88 | 1.35 |
| self_off | 0.060 | 0.025 | 9.27 | 2.08 | 1.38 |
| cross_uniform | 0.089 | 0.038 | 8.53 | 1.76 | 1.51 |
| all_uniform | 0.056 | 0.022 | 9.68 | 1.95 | 2.05 |

**Matched detection score per object by range.** With uniform self attention it falls mostly within 30 m: 0–10 m 0.360 → 0.291, 10–20 m 0.307 → 0.219. Beyond 40 m it barely moves (0.114 → 0.107; ≥50 m 0.032 → 0.035).

## How it was measured

- **Run:** `training_logs/attention-probe/probe.py` on cmp-tfe `last.ckpt` (epoch 11), using cmp-tfe's code (`training_logs/code-cmp-share`).
- **Frames:** the 600 evenly spaced val frames of the ledger, run on CPU.
- **Output:** `training_logs/attention-probe/cmp-tfe/report.md` and `result.json`.

## Caveats

- **Weights only:** a swap tests what *this trained network* relies on, not what a network trained to average could reach. cmp-mean, trained with mean pooling, ends close to cmp-tfe; see [cmp-mean tracks cmp-tfe](2026-12-08-cmp-mean-tracks-cmp-tfe.md). So the attention is used, but overall it buys about what a learned mean buys.
- **Single run:** one checkpoint, one seed.
- **Long range:** the matched score is low beyond 40 m in every variant, so the far bins say little.

## Implies

- The hypothesis "the TFE only learned to average" is refuted at the level of mechanism. What still stands is "the TFE gains nothing over a mean in aggregate".
- The pooling attention carries velocity: uniform pooling hurts the velocity loss more than anything else does. This supports the [user's velocity assessment](2026-12-08-velocity-learned-slowly.md).
- The self attention matters most for the radial position.
- **Next step, not run:** the same probe on cmp-tfe-rope-muon once it has trained, and per-range metrics of cmp-mean against cmp-tfe (duel).
