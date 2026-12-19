---
type: object
cluster: ops
universe: live
status: verified
description: Exact oriented 3D IoU and 3D NMS (CPU, Metal, CUDA)
verified: 2026-12-18 @ 0e042c8
entity: point_frustums/ops/csrc/ext.cpp
---

# 3D IoU and NMS

Exact IoU of oriented 3D boxes (from PyTorch3D's `box3d_overlap`, extended to pairwise) and a 3D NMS built on it.

## Why this shape

The OT cost needs IoU of candidate pairs every step, and detection needs NMS of oriented boxes; both on MPS without leaving the device.

## Shape

- Ops: `torch.ops.point_frustums.{iou_box3d, iou_box3d_pairwise, nms}` (`point_frustums/ops/csrc/ext.cpp:77`).
- Python: `iou_vol_3d` dispatches MPS to Metal (`point_frustums/geometry/utils.py:179`), `nms_3d` (`point_frustums/ops/nms.py:6`), Metal host code `point_frustums/ops/metal.py:131`, `:170`.
- NMS compares each box with the higher-scoring boxes of its class, skips pairs whose centers are further apart than the sum of the half diagonals (`point_frustums/ops/csrc/nms/nms_utils.h:32`) and stops at the first duplicate (one warp per box on CUDA).
- Numerics and casts: `iou_vol_3d` and `nms_3d` cast inputs (including `float64`, `float16`, `bfloat16`) to `float32`; boxes with `NaN`/`Inf` corners yield `NaN` `vol` and `iou` from `BoxOverlap` (`iou_vol_3d` still passes `iou` through `nan_to_num` while `vol` propagates `NaN`); NMS orders `NaN` scores strictly before all valid scores (including `-inf`) and compares thresholds in `float32` (at most a 1-ULP boundary shift vs `double`).
- CUDA tested on a T4: about 2.5–4.4 ms per 20k IoU pairs, 3.2 ms NMS for 2k boxes. Each thread keeps the clipped polyhedron in a 6.3 KB local-memory stack ([finding](../../findings/2026-12-18-cuda-ops-tested-on-t4.md)); a faster clipping is only worth it if a profile shows IoU as a large share of a step.

## Connected to

- **joins:** [target-assignment](../model/target-assignment.md) (IoU in the cost), [point-frustums-runtime](../model/point-frustums-runtime.md) (NMS in `get_detections`), [segment-attention](segment-attention.md) (same build).

## If you change this

- **Hits:** the extension build, assignment cost, mAP (NMS changes detections directly).
- **Does not hit:** losses other than through the assignment.

## Surfaces

| Surface | Role |
|---|---|
| `test/ops/test_metal.py` | Metal vs CPU, NMS keep masks |
| `test/ops/test_iou_box3d.py` | IoU and NMS against references on CPU, MPS and CUDA |

## See

- Source and history: `point_frustums/ops/csrc/ReadMe.md`
- Finding: [NMS pre-check](../../findings/2026-11-29-nms-precheck-suppressed-small-boxes.md)
