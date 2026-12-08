---
type: object
cluster: ops
universe: live
status: verified
description: Exact block-diagonal attention over packed frustum segments; CPU, Metal (MPS) and CUDA from one header
verified: 2026-12-08 @ 582357e
entity: point_frustums/ops/segment_attention.py
---

# Segment attention

Attention restricted to segments (frustums) of a packed point sequence, without padding and without storing the attention matrix. The TFE's self attention runs on it.

## Why this shape

Frustum sizes are very uneven (tens to ~650 points). Padded SDPA does not fit on the Mac; xFormers, varlen and FlexAttention are CUDA-only. One templated header compiled for CPU, CUDA and (at runtime) Metal gives an exact O(N) path everywhere.

## Shape

- Python entry: `segment_attention` (`point_frustums/ops/segment_attention.py:55`), autograd `:33`; `segment_softmax_pooling` (`:105`, the cross attention, plain scatter ops).
- Kernels: `point_frustums/ops/csrc/segment_attention/segment_attention_utils.h` (algorithm), `segment_attention_cpu.cpp`, `segment_attention_cuda.cu`; Metal compiled via `torch.mps.compile_shader` in `point_frustums/ops/metal.py:258`.
- Registered as `torch.ops.point_frustums.segment_attention_{forward,backward}` (`point_frustums/ops/csrc/ext.cpp:80`).
- Head dims D in {4, 8, 16, 32, 64}; half inputs are computed in float32.

## Connected to

- **owned-by:** [frustum-encoder](../model/frustum-encoder.md) (TFE).
- **joins:** [box-iou-nms](box-iou-nms.md) (shares the Metal address-space macros and `metal.py`).

## If you change this

- **Hits:** the compiled extension (expmgr caches `_C*.so` keyed by the hash of `point_frustums/ops/csrc` and `setup.py`; a change rebuilds at the next experiment start), TFE numerics, dropout reproducibility (hash ported in the test).
- **Does not hit:** the PointNet-like encoder path.

## Surfaces

| Surface | Role |
|---|---|
| `test/ops/test_segment_attention.py` | dense float64 reference on CPU and MPS |

## See

- Source and design notes: `point_frustums/ops/csrc/segment_attention/ReadMe.md`
