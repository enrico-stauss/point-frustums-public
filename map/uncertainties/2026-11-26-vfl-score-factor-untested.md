---
type: uncertainty
status: resolved
date: 2026-11-26
revisit: 2026-12-15
description: Does a nonzero score_vfl_factor improve NDS? Resolved - 0.5 raises mAP ~5 % on the two best gallium runs, NDS only without a recall cliff of one rare class
related: [../findings/2026-11-26-vfl-score-unused.md]
resolved_by: ../findings/2026-12-24-vfl-score-factor-sweep.md
---

# Does the IoU-aware score help?

## Why it matters

The vfl head costs training compute and does nothing at `score_vfl_factor: 0`.

## What we know

The mechanism (finding). The agreed test was to run after `parts12-const-20ep`; no result is recorded.

## How to resolve

`point-frustums validate` on the best and last checkpoints of a recent run with `predictions.score_vfl_factor` in {0, 0.3, 0.5, 1.0}; log NDS/mAP and detections per sample above `score_threshold`. No retraining.

## Resolution

A factor of 0.5 raises mAP on runs with good boxes and does nothing on weaker ones: [the sweep](../findings/2026-12-24-vfl-score-factor-sweep.md).
