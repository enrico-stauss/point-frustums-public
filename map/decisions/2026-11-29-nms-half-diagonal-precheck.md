---
type: decision
status: active
date: 2026-11-29
description: "NMS pre-check becomes the exact bound distance > r_i + r_j (branch nms-half-diagonal, PR #27)"
related: [../findings/2026-11-29-nms-precheck-suppressed-small-boxes.md, ../objects/ops/box-iou-nms.md]
superseded_by:
---

# Exact half-diagonal NMS pre-check

## Decision

Replace the distance-over-volume pre-check with the lossless bound "skip the IoU only if the center distance exceeds the sum of the half diagonals". Later commits on the same branch compare only boxes of the same class and stop a box at its first duplicate on the GPU. Branch `nms-half-diagonal` (PR #27, includes the logging change and the max-pooling fix).

## Why

The old pre-check divided by the box volume, so small boxes almost never suppressed duplicates (mAP cost, see the finding). The new bound gives the same result as exhaustive NMS.

## Rejected

- Dropping the pre-check: correct but slower (31 vs 28 ms per batch).

## Consequences

Runs before the cmp restart (2026-11-29 ~23:25) used the old NMS; their mAP is not directly comparable.

## Reopen when

NMS semantics change (fast-NMS vs greedy is still an open question to the user).
