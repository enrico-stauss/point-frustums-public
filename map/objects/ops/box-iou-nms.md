---
type: object
cluster: ops
universe: live
status: verified
description: Exact oriented 3D IoU and 3D NMS (CPU, Metal; CUDA ported but untested)
verified: 2026-12-08 @ 582357e
entity: point_frustums/ops/csrc/ext.cpp
---

# 3D IoU and NMS

Exact IoU of oriented 3D boxes (from PyTorch3D's `box3d_overlap`, extended to pairwise) and a 3D NMS built on it.

## Why this shape

The OT cost needs IoU of candidate pairs every step, and detection needs NMS of oriented boxes; both on MPS without leaving the device.

## Shape

- Ops: `torch.ops.point_frustums.{iou_box3d, iou_box3d_pairwise, nms}` (`point_frustums/ops/csrc/ext.cpp:76`).
- Python: `iou_vol_3d` dispatches MPS to Metal (`point_frustums/geometry/utils.py:174`), `nms_3d` (`point_frustums/ops/nms.py:6`), Metal host code `point_frustums/ops/metal.py:121`, `:147`.
- NMS on `main` uses the distance-over-volume pre-check; the exact half-diagonal pre-check, per-class comparison and GPU early stop are on branch `nms-half-diagonal`.

## Connected to

- **joins:** [target-assignment](../model/target-assignment.md) (IoU in the cost), [point-frustums-runtime](../model/point-frustums-runtime.md) (NMS in `get_detections`), [segment-attention](segment-attention.md) (same build).

## If you change this

- **Hits:** the extension build, assignment cost, mAP (NMS changes detections directly).
- **Does not hit:** losses other than through the assignment.

## Surfaces

| Surface | Role |
|---|---|
| `test/ops/test_metal.py` | Metal vs CPU, NMS keep masks |

## See

- Source and history: `point_frustums/ops/csrc/ReadMe.md`
- Finding: [NMS pre-check](../../findings/2026-11-29-nms-precheck-suppressed-small-boxes.md)
