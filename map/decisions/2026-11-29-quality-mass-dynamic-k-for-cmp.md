---
type: decision
status: active
date: 2026-11-29
description: The cmp series assigns with quality-mass dynamic k (C 3, exponents 0.5/0.5, limit on, min_k 5)
related: [../findings/2026-11-29-quality-mass-k-screen.md, ../objects/model/target-assignment.md]
superseded_by:
---

# All cmp runs use the quality-mass dynamic k

## Decision

The user chose quality-mass dynamic k for all 12-epoch comparison runs: `dynamic_k: quality_mass`, C 3, `quality_exponents` 0.5/0.5 (class probability and IoU combined, the user's idea), `limit_positives_to_k` on, `min_k` 5. Code on branch `ot-quality-mass-k` (PR #26), not on `main`.

## Why

The user wants every target to get positives early in training; the screen showed quality-mass k misses far fewer targets at random init (0.9% vs 3.6%).

## Rejected

- IoU-sum dynamic k (the `main` default): kept as the comparison point, not used for the series.

## Consequences

cmp results are not comparable with the OT ablation runs (`ot-*`), which used IoU-sum k.

## Reopen when

A run isolates quality-mass vs IoU-sum k on the cmp baseline.
