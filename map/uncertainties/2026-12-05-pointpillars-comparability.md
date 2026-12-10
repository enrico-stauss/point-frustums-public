---
type: uncertainty
status: open
date: 2026-12-05
revisit: 2026-12-29
description: Is cmp/pointpillars comparable? ~11% of targets lie outside its grid and the repo NDS has no range filter
related: [../decisions/2026-12-05-pointpillars-reference.md, ../objects/model/nds-metric.md]
resolved_by:
---

# PointPillars comparability

## Why it matters

Without a range filter, PointPillars is penalized for targets it cannot see.

## What we know

Grid +-51.2 m; ~11% of targets outside. Duel (epoch 2): PP uses an object's own points, PF uses context.

## How to resolve

Evaluate both with a common range filter (e.g. the official per-class ranges) or compare in the duel within the grid only.

2026-12-10: both models log the NDS with the official class ranges (`MetricRange/NDS/val`, [NDS metric](../objects/model/nds-metric.md)), and PointPillars can train with Muon. Resolve with the next series' PointPillars run against its max-pooling baseline.

## Resolution
