---
type: uncertainty
status: resolved
date: 2026-12-08
revisit: 2026-12-22
description: Does the TFE do more than average its frustum? Resolved - its attention is used (uniform self attention NDS 0.102 -> 0.079), but it gains nothing over a mean overall
related: [../findings/2026-12-08-cmp-mean-tracks-cmp-tfe.md, ../findings/2026-12-02-tfe-no-gain-over-max.md, ../decisions/2026-12-03-focus-on-frustum-encoder.md]
resolved_by: ../findings/2026-12-08-tfe-attention-is-used.md
---

# Is the TFE a learned mean?

## Why it matters

The encoder focus and the RoPE run assume attention can learn local geometry. If the TFE only averages, positional encodings or wider TFEs attack the wrong problem.

## What we know

- cmp-mean tracks cmp-tfe closely in losses and metrics; earlier, uniform self attention cost only 0.018 mAP.
- Probe `training_logs/attention-probe/probe.py`: attention entropy per layer/head (normalized by log n; 1.0 = mean) by frustum size and range, and uniform-attention swaps (self_uniform, self_off, cross_uniform, all_uniform) on val losses, NDS/mAP and matched scores by range.
- Its 2-frame smoke test hinted that the self attention matters, that it sharpens with range, and that the final cross-attention pooling is about a mean. Two frames: a hint, not a result.

## How to resolve

Run the probe on cmp-tfe's final checkpoint over many evenly spaced val frames (CPU). If all_uniform ~ normal: the TFE is a learned mean. If self_uniform or self_off clearly hurts (especially at range) but cross_uniform does not: self attention matters and the pooling could be a mean.

## Resolution

2026-12-08: the 600-frame probe shows the attention is used, not uniform: self_uniform hurts (NDS 0.102 -> 0.079), and so does cross_uniform, mostly through velocity. The hypothesis is refuted as a mechanism. That cmp-mean ends level stays true ([finding](../findings/2026-12-08-tfe-attention-is-used.md)).
