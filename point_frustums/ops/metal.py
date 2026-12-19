"""
Metal (MPS) implementations of the 3D box IoU and NMS ops.

The kernels are compiled at runtime via torch.mps.compile_shader from the same headers that are used for the CPU and
CUDA builds (csrc/iou_box3d/iou_utils.h and csrc/nms/nms_utils.h), so all backends share one implementation of the
algorithm. The headers annotate pointers and references with address space macros that only expand on Metal.
"""

import re
from functools import cache
from pathlib import Path

import torch

_CSRC = Path(__file__).parent / "csrc"
# The SIMD group size of Apple GPUs (the NMS kernel assigns one SIMD group to each box)
_SIMD_WIDTH = 32
_NMS_WARPS_PER_GROUP = 8
_HEADERS = ("iou_box3d/iou_utils.h", "nms/nms_utils.h")
_VALID_HEAD_DIMS = (4, 8, 16, 32, 64)

_KERNELS = """
#line 1 "metal.py:_KERNELS"
// One thread per (n, m) pair
kernel void iou_box3d_kernel(
    device const float* boxes1 [[buffer(0)]],  // (N, 8, 3)
    device const float* boxes2 [[buffer(1)]],  // (M, 8, 3)
    device float* vols [[buffer(2)]],          // (N, M)
    device float* ious [[buffer(3)]],          // (N, M)
    constant long& N [[buffer(4)]],
    constant long& M [[buffer(5)]],
    uint2 idx [[thread_position_in_grid]]) {
  const long m = idx.x;
  const long n = idx.y;
  if (n >= N || m >= M) {
    return;
  }
  float vol, iou;
  iou_box3d::BoxOverlap(boxes1 + 24 * n, boxes2 + 24 * m, vol, iou);
  vols[n * M + m] = vol;
  ious[n * M + m] = iou;
}

// One thread per n, evaluates boxes1[n] against boxes2[n]
kernel void iou_box3d_pairwise_kernel(
    device const float* boxes1 [[buffer(0)]],  // (N, 8, 3)
    device const float* boxes2 [[buffer(1)]],  // (N, 8, 3)
    device float* vols [[buffer(2)]],          // (N,)
    device float* ious [[buffer(3)]],          // (N,)
    constant long& N [[buffer(4)]],
    uint n [[thread_position_in_grid]]) {
  if (n >= N) {
    return;
  }
  float vol, iou;
  iou_box3d::BoxOverlap(boxes1 + 24 * n, boxes2 + 24 * n, vol, iou);
  vols[n] = vol;
  ious[n] = iou;
}

kernel void nms_box_meta_kernel(
    device const float* boxes [[buffer(0)]],  // (N, 8, 3)
    device float* meta [[buffer(1)]],         // (N, kBoxMetaSize)
    constant long& N [[buffer(2)]],
    uint n [[thread_position_in_grid]]) {
  if (n >= N) {
    return;
  }
  ComputeBoxMeta(boxes + 24 * n, meta + kBoxMetaSize * n);
}

// One SIMD group (32 threads on Apple GPUs) per box i = order[p], equivalent to the CPU/CUDA implementation: the lanes
// evaluate the higher-scoring boxes of the same label (order[p + 1], ..., order[segment_end[p] - 1]) in chunks of 32
// and stop as soon as any lane finds a duplicate (close enough and IoU >= iou_threshold).
kernel void nms_duplicates_kernel(
    device const float* boxes [[buffer(0)]],        // (N, 8, 3)
    device const float* meta [[buffer(1)]],         // (N, kBoxMetaSize)
    device const long* order [[buffer(2)]],         // (N,) by label, then ascending score
    device const long* segment_end [[buffer(3)]],   // (N,) end of the label segment
    device bool* remains [[buffer(4)]],             // (N,) initialized to true
    constant long& N [[buffer(5)]],
    constant float& iou_threshold [[buffer(6)]],
    constant float& distance_threshold [[buffer(7)]],
    uint2 idx [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_width [[threads_per_simdgroup]]) {
  const long p = idx.y;
  if (p >= N) {
    return;  // uniform within the SIMD group, all lanes share p
  }
  const long i = order[p];
  const long end = segment_end[p];
  for (long base = p + 1; base < end; base += simd_width) {
    const long q = base + lane;
    bool found = false;
    if (q < end) {
      const long j = order[q];
      if (!ExceedsDistance(meta + kBoxMetaSize * i, meta + kBoxMetaSize * j, distance_threshold)) {
        float vol, iou;
        iou_box3d::BoxOverlap(boxes + 24 * i, boxes + 24 * j, vol, iou);
        // Fast-math does not guarantee NaN >= threshold is false; check finite bit pattern explicitly.
        found = !iou_box3d::IsNotFiniteFloat(iou) && iou >= iou_threshold;
      }
    }
    if (simd_any(found)) {
      if (lane == 0) {
        remains[i] = false;
      }
      return;
    }
  }
}
"""

_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"[^\n]*$', flags=re.M)


def _read_header(name: str, known_headers: tuple[str, ...] = ()) -> str:
    source = (_CSRC / name).read_text(encoding="utf-8")

    def _strip_local(match: re.Match[str]) -> str:
        included = match.group(1)
        if known_headers and included not in known_headers:
            raise RuntimeError(f"Header {name!r} includes unbundled local header {included!r}")
        return ""

    # The headers are concatenated in dependency order, local includes are resolved by that.
    body = _LOCAL_INCLUDE_RE.sub(_strip_local, source)
    return f'#line 1 "{name}"\n{body}'


def _retain_on_stream(*tensors: torch.Tensor) -> None:
    """Keep temporary MPS buffers alive until queued custom-shader work on the current stream finishes."""
    stream = torch.mps.current_stream()
    for t in tensors:
        t.record_stream(stream)


def _contiguous_tracked(tensor: torch.Tensor, scratch: list[torch.Tensor]) -> torch.Tensor:
    if tensor.is_contiguous():
        return tensor
    copy = tensor.contiguous()
    scratch.append(copy)
    return copy


@cache
def _library():
    source = "#include <metal_stdlib>\nusing namespace metal;\n"
    source += "\n".join(_read_header(h, _HEADERS) for h in _HEADERS)
    return torch.mps.compile_shader(source + _KERNELS)


def _check_boxes(*boxes: torch.Tensor):
    for b in boxes:
        if b.device.type != "mps" or b.dtype != torch.float32 or b.dim() != 3 or b.shape[1:] != (8, 3):
            raise ValueError(f"Expected float32 MPS boxes of shape (N, 8, 3), got {b.dtype} {b.device} {b.shape}")


def iou_box3d(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection volume and IoU between all boxes, boxes1: (N, 8, 3), boxes2: (M, 8, 3) -> (N, M), (N, M)."""
    _check_boxes(boxes1, boxes2)
    scratch: list[torch.Tensor] = []
    boxes1 = _contiguous_tracked(boxes1, scratch)
    boxes2 = _contiguous_tracked(boxes2, scratch)
    n, m = boxes1.shape[0], boxes2.shape[0]
    vols = torch.empty((n, m), dtype=torch.float32, device=boxes1.device)
    ious = torch.empty_like(vols)
    if n * m > 0:
        _library().iou_box3d_kernel(boxes1, boxes2, vols, ious, n, m, threads=(m, n))
        if scratch:
            _retain_on_stream(*scratch)
    return vols, ious


def iou_box3d_pairwise(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection volume and IoU between boxes1[n] and boxes2[n], both (N, 8, 3) -> (N,), (N,)."""
    _check_boxes(boxes1, boxes2)
    if boxes1.shape[0] != boxes2.shape[0]:
        raise ValueError("The pairwise IoU3D requires boxes to be of the same shape (N, 8, 3)")
    scratch: list[torch.Tensor] = []
    boxes1 = _contiguous_tracked(boxes1, scratch)
    boxes2 = _contiguous_tracked(boxes2, scratch)
    n = boxes1.shape[0]
    vols = torch.empty((n,), dtype=torch.float32, device=boxes1.device)
    ious = torch.empty_like(vols)
    if n > 0:
        _library().iou_box3d_pairwise_kernel(boxes1, boxes2, vols, ious, n, threads=n)
        if scratch:
            _retain_on_stream(*scratch)
    return vols, ious


def _class_segments(labels: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The order of the boxes for the NMS, as ClassSegments in csrc/nms/nms_segments.h: grouped by label and within each
    label by ascending score, with NaN scores placed strictly before all valid scores (including -inf) so NaN-score
    boxes never suppress valid boxes.
    """
    is_valid = ~scores.isnan()
    clean_scores = torch.where(is_valid, scores, float("-inf"))
    by_score = clean_scores.argsort(stable=True)
    by_valid = is_valid[by_score].to(torch.uint8).argsort(stable=True)
    by_score_valid = by_score[by_valid]
    order = by_score_valid[labels[by_score_valid].argsort(stable=True)]
    sorted_labels = labels[order]
    segment_end = torch.searchsorted(sorted_labels, sorted_labels, right=True)
    return order.to(torch.int64).contiguous(), segment_end.to(torch.int64).contiguous()


def nms(
    labels: torch.Tensor,
    scores: torch.Tensor,
    boxes: torch.Tensor,
    iou_threshold: float,
    distance_threshold: float,
) -> torch.Tensor:
    """Boolean mask of the boxes to keep, equivalent to torch.ops.point_frustums.nms."""
    _check_boxes(boxes)
    if labels.device.type != "mps" or labels.dim() != 1 or labels.is_floating_point() or labels.dtype == torch.bool:
        raise ValueError(f"Expected 1D integer MPS labels, got {labels.dtype} {labels.device} {labels.shape}")
    if scores.device.type != "mps" or scores.dim() != 1 or scores.dtype != torch.float32:
        raise ValueError(f"Expected 1D float32 MPS scores, got {scores.dtype} {scores.device} {scores.shape}")
    n = boxes.shape[0]
    if not labels.shape[0] == scores.shape[0] == n:
        raise ValueError("The number of labels, scores and boxes must be equal")
    if n == 0:
        return torch.empty((0,), dtype=torch.bool, device=boxes.device)
    scratch: list[torch.Tensor] = []
    boxes = _contiguous_tracked(boxes, scratch)
    labels_i32 = labels.to(torch.int32).contiguous()
    order, segment_end = _class_segments(labels_i32, scores)

    lib = _library()
    meta = torch.empty((n, 4), dtype=torch.float32, device=boxes.device)
    lib.nms_box_meta_kernel(boxes, meta, n, threads=n)
    remains = torch.ones((n,), dtype=torch.bool, device=boxes.device)
    # 8 SIMD groups (256 threads) per threadgroup for occupancy on Apple GPUs, one SIMD group per box
    lib.nms_duplicates_kernel(
        boxes,
        meta,
        order,
        segment_end,
        remains,
        n,
        float(iou_threshold),
        float(distance_threshold),
        threads=(_SIMD_WIDTH, n),
        group_size=(_SIMD_WIDTH, _NMS_WARPS_PER_GROUP),
    )
    _retain_on_stream(meta, order, segment_end, *scratch)
    return remains


_SEGMENT_ATTENTION_HEADER = "segment_attention/segment_attention_utils.h"

# One thread per (point, head) on a 2D grid (N, H): idx.x is the point index i (so threads of a SIMD group belong to
# the same head and adjacent points of the same segment) and idx.y is the head h, avoiding 64-bit div/mod per thread.
_SEGMENT_ATTENTION_KERNELS = """
#line 1 "metal.py:_SEGMENT_ATTENTION_KERNELS"
kernel void segment_attention_forward(
    device const float* q [[buffer(0)]],             // (N, H, D)
    device const float* k [[buffer(1)]],             // (N, H, D)
    device const float* v [[buffer(2)]],             // (N, H, D)
    device const long* segment_ids [[buffer(3)]],    // (N,)
    device const long* cu_seqlens [[buffer(4)]],     // (S + 1,)
    device float* out [[buffer(5)]],                 // (N, H, D)
    device float* lse [[buffer(6)]],                 // (N, H)
    constant uint& N [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant float& p_drop [[buffer(10)]],
    constant uint& seed [[buffer(11)]],
    uint2 idx [[thread_position_in_grid]]) {
  if (idx.x >= N || idx.y >= H) {
    return;
  }
  const long i = static_cast<long>(idx.x);
  const long h = static_cast<long>(idx.y);
  const long s = segment_ids[i];
  segment_attention::ForwardRow<HEAD_DIM>(q, k, v, out, lse, i, h, cu_seqlens[s], cu_seqlens[s + 1],
                                          static_cast<long>(H), scale, p_drop, seed);
}

kernel void segment_attention_backward_query(
    device const float* grad_out [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* out [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device const long* segment_ids [[buffer(6)]],
    device const long* cu_seqlens [[buffer(7)]],
    device float* delta [[buffer(8)]],
    device float* grad_q [[buffer(9)]],
    constant uint& N [[buffer(10)]],
    constant uint& H [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& p_drop [[buffer(13)]],
    constant uint& seed [[buffer(14)]],
    uint2 idx [[thread_position_in_grid]]) {
  if (idx.x >= N || idx.y >= H) {
    return;
  }
  const long i = static_cast<long>(idx.x);
  const long h = static_cast<long>(idx.y);
  const long s = segment_ids[i];
  segment_attention::BackwardQueryRow<HEAD_DIM>(grad_out, q, k, v, out, lse, delta, grad_q, i, h, cu_seqlens[s],
                                                cu_seqlens[s + 1], static_cast<long>(H), scale, p_drop, seed);
}

kernel void segment_attention_backward_key_value(
    device const float* grad_out [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const long* segment_ids [[buffer(6)]],
    device const long* cu_seqlens [[buffer(7)]],
    device float* grad_k [[buffer(8)]],
    device float* grad_v [[buffer(9)]],
    constant uint& N [[buffer(10)]],
    constant uint& H [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& p_drop [[buffer(13)]],
    constant uint& seed [[buffer(14)]],
    uint2 idx [[thread_position_in_grid]]) {
  if (idx.x >= N || idx.y >= H) {
    return;
  }
  const long j = static_cast<long>(idx.x);
  const long h = static_cast<long>(idx.y);
  const long s = segment_ids[j];
  segment_attention::BackwardKeyValueRow<HEAD_DIM>(grad_out, q, k, v, lse, delta, grad_k, grad_v, j, h,
                                                   cu_seqlens[s], cu_seqlens[s + 1], static_cast<long>(H), scale,
                                                   p_drop, seed);
}
"""


@cache
def _segment_attention_library(head_dim: int):
    """The kernels are compiled for every head dimension (a template parameter, so the rows fit in registers)."""
    source = "#include <metal_stdlib>\nusing namespace metal;\n"
    source += f"#define HEAD_DIM {head_dim}\n" + _read_header(_SEGMENT_ATTENTION_HEADER, (_SEGMENT_ATTENTION_HEADER,))
    return torch.mps.compile_shader(source + _SEGMENT_ATTENTION_KERNELS)


def _check_segment_attention_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segment_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    dropout_p: float,
) -> None:
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k, v must have the same 3D shape (N, H, D), got {q.shape}, {k.shape}, {v.shape}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.device.type != "mps" or t.dtype != torch.float32:
            raise ValueError(f"{name} must be a float32 MPS tensor, got {t.dtype} on {t.device}")
    if segment_ids.device.type != "mps" or segment_ids.dtype != torch.int64 or segment_ids.shape != (q.shape[0],):
        raise ValueError(
            f"segment_ids must be an int64 MPS tensor of shape ({q.shape[0]},), got "
            f"{segment_ids.dtype} {segment_ids.device} {segment_ids.shape}"
        )
    if (
        cu_seqlens.device.type != "mps"
        or cu_seqlens.dtype != torch.int64
        or cu_seqlens.dim() != 1
        or cu_seqlens.numel() < 1
    ):
        raise ValueError(
            f"cu_seqlens must be a non-empty 1D int64 MPS tensor, got "
            f"{cu_seqlens.dtype} {cu_seqlens.device} {cu_seqlens.shape}"
        )
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in [0, 1), got {dropout_p}")
    if q.shape[2] not in _VALID_HEAD_DIMS:
        raise ValueError(f"Head dimension must be one of {_VALID_HEAD_DIMS}, got {q.shape[2]}")


def segment_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segment_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    dropout_p: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equivalent to torch.ops.point_frustums.segment_attention_forward, returns out (N, H, D) and lse (N, H)."""
    _check_segment_attention_inputs(q, k, v, segment_ids, cu_seqlens, dropout_p)
    n, h, d = q.shape
    out = torch.empty_like(q)
    lse = torch.empty((n, h), dtype=q.dtype, device=q.device)
    if n > 0 and h > 0:
        scratch: list[torch.Tensor] = []
        q = _contiguous_tracked(q, scratch)
        k = _contiguous_tracked(k, scratch)
        v = _contiguous_tracked(v, scratch)
        segment_ids = _contiguous_tracked(segment_ids, scratch)
        cu_seqlens = _contiguous_tracked(cu_seqlens, scratch)
        _segment_attention_library(d).segment_attention_forward(
            q,
            k,
            v,
            segment_ids,
            cu_seqlens,
            out,
            lse,
            n,
            h,
            float(scale),
            float(dropout_p),
            int(seed) & 0xFFFFFFFF,
            threads=(n, h),
        )
        if scratch:
            _retain_on_stream(*scratch)
    return out, lse


def segment_attention_backward(  # pylint: disable=too-many-arguments
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    segment_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    dropout_p: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equivalent to torch.ops.point_frustums.segment_attention_backward, returns grad_q, grad_k, grad_v."""
    _check_segment_attention_inputs(q, k, v, segment_ids, cu_seqlens, dropout_p)
    n, h, d = q.shape
    for name, t in (("grad_out", grad_out), ("out", out)):
        if t.device.type != "mps" or t.dtype != torch.float32 or t.shape != q.shape:
            raise ValueError(
                f"{name} must be a float32 MPS tensor of shape {q.shape}, got {t.dtype} {t.device} {t.shape}"
            )
    if lse.device.type != "mps" or lse.dtype != torch.float32 or lse.shape != (n, h):
        raise ValueError(
            f"lse must be a float32 MPS tensor of shape ({n}, {h}), got {lse.dtype} {lse.device} {lse.shape}"
        )
    grad_q, grad_k, grad_v = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    if n > 0 and h > 0:
        scratch: list[torch.Tensor] = []
        grad_out = _contiguous_tracked(grad_out, scratch)
        q = _contiguous_tracked(q, scratch)
        k = _contiguous_tracked(k, scratch)
        v = _contiguous_tracked(v, scratch)
        out = _contiguous_tracked(out, scratch)
        lse = _contiguous_tracked(lse, scratch)
        segment_ids = _contiguous_tracked(segment_ids, scratch)
        cu_seqlens = _contiguous_tracked(cu_seqlens, scratch)
        delta = torch.empty((n, h), dtype=q.dtype, device=q.device)
        lib = _segment_attention_library(d)
        hyper = (n, h, float(scale), float(dropout_p), int(seed) & 0xFFFFFFFF)
        lib.segment_attention_backward_query(
            grad_out, q, k, v, out, lse, segment_ids, cu_seqlens, delta, grad_q, *hyper, threads=(n, h)
        )
        lib.segment_attention_backward_key_value(
            grad_out, q, k, v, lse, delta, segment_ids, cu_seqlens, grad_k, grad_v, *hyper, threads=(n, h)
        )
        _retain_on_stream(delta, *scratch)
    return grad_q, grad_k, grad_v
