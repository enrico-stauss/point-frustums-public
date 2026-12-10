---
type: finding
status: current
basis: measured
date: 2026-12-05
description: cmp-max with Muon reaches NDS 0.147 / mAP 0.076 vs 0.105 / 0.052 with AdamW - the largest gain of the series
related: [2026-12-06-duel-muon-and-pointpillars.md, ../decisions/2026-12-02-cmp-series-isolates-changes.md]
superseded_by:
---

# Muon is the biggest win of the cmp series

## Result

`cmp-max-muon`: NDS 0.147, mAP 0.076. `cmp/cmp-max` (AdamW): NDS 0.105, mAP 0.052. Final val (epoch 11), run finished 2026-12-05.

## How it was measured

- Runs: legacy `training_logs/cmp-max-muon`, `training_logs/cmp-max`; final validation.
- Code: branch `muon` (a15c27a; Muon for matrix parameters, AdamW for the rest), worktree `training_logs/code-cmp-muon`.

## Caveats

Single seed. Resolved configs differ only in `optimizer: muon` and `log_every_n_steps` (checked 2026-12-08). The code differs by the NMS speedups (identical results) and the logging change of 45fb0d9; both runs have the old max pooling.

## Implies

The cmp baseline stays cmp-max (group rule), but Muon goes into the combined run and is a candidate baseline for the next group.
