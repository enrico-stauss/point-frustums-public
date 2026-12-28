---
type: object
cluster: ops
universe: live
status: verified
description: Exact attention over packed frustum segments, or from each segment to a list of runs (its neighbors); CPU, Metal (MPS) and CUDA from one header
verified: 2026-12-28 @ tfe-neighbor-attention
entity: point_frustums/ops/segment_attention.py
---

# Segment attention

Attention restricted to segments (frustums) of a packed point sequence, without padding and without storing the attention matrix. The TFE's self attention runs on it.

## Why this shape

Frustum sizes are very uneven (tens to ~650 points). Padded SDPA does not fit on the Mac; xFormers, varlen and FlexAttention are CUDA-only. One templated header compiled for CPU, CUDA and (at runtime) Metal gives an exact O(N) path everywhere.

## Shape

- Python entry: `segment_attention` (`point_frustums/ops/segment_attention.py::segment_attention`), autograd `SegmentAttentionFunction`; `segment_softmax_pooling` (`segment_softmax_pooling`, the cross attention, plain scatter ops).
- Kernels: `point_frustums/ops/csrc/segment_attention/segment_attention_utils.h` (algorithm), `segment_attention_cpu.cpp`, `segment_attention_cuda.cu`; Metal compiled via `torch.mps.compile_shader` in `point_frustums/ops/metal.py::_segment_attention_library`, once per head dim and number of runs.
- Registered as `torch.ops.point_frustums.segment_attention_{forward,backward}` (`point_frustums/ops/csrc/ext.cpp::TORCH_LIBRARY`).
- `runs` `[S, R, 2]`: the ranges of points each segment attends to, instead of itself. `grid_neighbor_runs` (`point_frustums/ops/segment_attention.py::grid_neighbor_runs`) builds them from the (row, column) offsets of the neighbors (3x3 by default), on a grid closed in azimuth; `check_grid_offsets` refuses offsets that are not symmetric. The runs must be disjoint and symmetric, else the gradients are wrong (for a hand-built table checked in the tests only, `test/ops/test_segment_attention.py::assert_valid_runs`).
- Head dims D = channels / heads in {4, 8, 16, 32, 64}; half inputs are computed in float32. The TFE runs use 64 channels over 4 heads, D = 16.
- CUDA: one thread per (point, head) row. Tested on a T4, where D = 16 is clean (63–127 registers); D = 32 needs up to 216 registers and D = 64 spills ([finding](../../findings/2026-12-18-cuda-ops-tested-on-t4.md)). With the 3x3 runs a layer takes 28 ms forward + backward instead of 8 ms ([finding](../../findings/2026-12-25-neighbor-attention-on-t4.md)).

## Connected to

- **joins:** [box-iou-nms](box-iou-nms.md) (shares the Metal address-space macros and `metal.py`).

## If you change this

- **Hits:** the compiled extension (expmgr caches `_C*.so` keyed by the hash of `point_frustums/ops/csrc` and `setup.py`; a change rebuilds at the next experiment start), TFE numerics, dropout reproducibility (hash ported in the test).
- **Does not hit:** the PointNet-like encoder path.
- **Before a TFE with D >= 32 on CUDA:** rewrite the CUDA kernels to a group of D/4 lanes per row (`float4` per lane, dot products by shuffles in the group), so registers no longer grow with D; then extend D to 128 in `segment_attention.h` and in the assertion of `frustum_encoder.py`. Plan and checks in the [finding](../../findings/2026-12-18-cuda-ops-tested-on-t4.md).

## See

- Source and design notes: `point_frustums/ops/csrc/segment_attention/ReadMe.md`
