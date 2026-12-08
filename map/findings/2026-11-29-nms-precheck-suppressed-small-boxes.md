---
type: finding
status: current
basis: measured
date: 2026-11-29
description: The distance/volume NMS pre-check let small boxes escape suppression - mAP 0.033 vs 0.037 exhaustive
related: [../decisions/2026-11-29-nms-half-diagonal-precheck.md, ../objects/ops/box-iou-nms.md]
superseded_by:
---

# The old NMS pre-check cost mAP on small objects

## Result

Epoch-28 checkpoint: NMS without the pre-check gives mAP 0.037 vs 0.033 (pedestrian AP 0.070 vs 0.053, barrier 0.029 vs 0.018). The half-diagonal bound reproduces exhaustive NMS (0.037) at 28 vs 31 ms per batch. Per-class comparison and the GPU early stop give identical results, 1.75-2.5x faster on MPS.

## How it was measured

`training_logs/nms-eval/nms_eval.py`; checkpoint of `parts12-const-20ep` epoch 28.

## Caveats

CUDA path untested.

## Implies

The decision to switch.
