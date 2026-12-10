---
type: decision
status: active
date: 2026-11-29
description: FPN reduced to l0-l3 with strides 1/2/4/8 (l4 dropped, l2 downsamples) for the cmp series
related: [../findings/2026-12-01-fpn-level-usage.md, ../objects/model/fpn-neck-head.md]
superseded_by:
---

# FPN levels l0-l3 at strides 1/2/4/8

## Decision

The user changed the model config to four levels at strides 1/2/4/8: l2 now downsamples and l4 is gone. The edit was in the main checkout's uncommitted `configs/models/point_frustums.yaml`; the cmp configs pin it. Since 2026-12-10 the repo defaults have l0-l3.

## Why

l2 at stride 2 got candidates but almost no positives (OT prefers l1 at the same stride), and l4 was practically unused.

## Rejected

- Keeping l0-l4: dead capacity.

## Consequences

Checkpoints from before 2026-11-29 need the old FPN as an extra config (`training_logs/nms-eval/fpn-l0-l4.yaml`).

## Reopen when

A finer frustum grid or a different receptive-field bound changes which levels get targets.
