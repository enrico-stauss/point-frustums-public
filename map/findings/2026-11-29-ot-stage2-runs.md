---
type: finding
status: current
basis: measured
date: 2026-11-29
description: OT stage 2 at epoch 4 - baseline NDS 0.074 is not beaten by eps 0.3, min_k 1, rho 10 or beta2-kappa2
related: [2026-11-28-ot-screen-levers.md]
superseded_by:
---

# No OT variant beats the baseline at 4 epochs

## Result

| Run | NDS | mAP | Note |
|---|---|---|---|
| ot-baseline | 0.074 | 0.0176 | |
| ot-beta2-kappa2 | 0.073 | 0.016 | |
| ot-eps0.3 | 0.064 | | |
| ot-rho10 | 0.062 | 0.0177 | missed targets 2695 vs 11808, more poor positives |
| ot-mink1 | 0.047 | | |

Low-positive variants miss ~4.5% of targets in training vs 0.6%.

## How it was measured

- Runs: `training_logs/ot-<name>` (4 epochs OneCycle, lr 5e-3, seed 42, fixed unshuffled val split); configs in PR #24.
- Code: `run/ablation` (merge of PRs #20-#22), worktree `training_logs/code-ablation`.

## Caveats

Single seed, 4 epochs. The "Missed Targets" metric is cumulative by design. The repair step (at least one positive per target) and the no-lidar filter were dropped by the user.

## Implies

Keep the baseline OT settings; any gain must come from how k is set (quality mass) rather than from fewer positives.
