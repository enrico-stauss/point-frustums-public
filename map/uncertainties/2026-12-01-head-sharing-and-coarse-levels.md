---
type: uncertainty
status: resolved
date: 2026-12-01
revisit: 2026-12-22
description: Do coarse FPN levels benefit from head weight sharing, or get suppressed? Resolved - sharing fits worse (val loss +0.25, NDS 0.092 vs 0.105)
related: [../findings/2026-12-01-fpn-level-usage.md, ../findings/2026-12-05-ub4-lb2-localization.md]
resolved_by: ../findings/2026-12-08-cmp-series-change-effects.md
---

# Head sharing and coarse levels

## Why it matters

The final combined run takes sharing (and sharing + ub4) only if sharing helps.

## What we know

ub4 alone: NDS 0.1165 vs 0.105. cmp-max-shared (share_weights true, 1.54M params) ran on 45fb0d9: NDS 0.092, mAP 0.042, val loss +0.25 vs cmp-max (mASE +0.065, mAVE −0.18). The planned `fpn_eval.py` comparison (per-level IoU and p of the positives on cmp-max, -shared, -ub4) was not run.

## How to resolve

Read cmp-max-shared's final metrics (expmgr) and run `training_logs/fpn-eval/fpn_eval.py` on the three final checkpoints; write a finding.

## Resolution

2026-12-08: sharing does not help (worse fit and NDS, [change effects](../findings/2026-12-08-cmp-series-change-effects.md)); not combined. Why the coarse levels get suppressed stays unmeasured (`fpn_eval.py` not run).
