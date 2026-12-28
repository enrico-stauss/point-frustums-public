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
    device bool* is_duplicate [[buffer(4)]],        // (N,)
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
        is_duplicate[i] = true;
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
    boxes1, boxes2 = boxes1.contiguous(), boxes2.contiguous()
    n, m = boxes1.shape[0], boxes2.shape[0]
    vols = torch.empty((n, m), dtype=torch.float32, device=boxes1.device)
    ious = torch.empty_like(vols)
    if n * m > 0:
        _library().iou_box3d_kernel(boxes1, boxes2, vols, ious, n, m, threads=(m, n))
    return vols, ious


def iou_box3d_pairwise(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection volume and IoU between boxes1[n] and boxes2[n], both (N, 8, 3) -> (N,), (N,)."""
    _check_boxes(boxes1, boxes2)
    if boxes1.shape[0] != boxes2.shape[0]:
        raise ValueError("The pairwise IoU3D requires boxes to be of the same shape (N, 8, 3)")
    boxes1, boxes2 = boxes1.contiguous(), boxes2.contiguous()
    n = boxes1.shape[0]
    vols = torch.empty((n,), dtype=torch.float32, device=boxes1.device)
    ious = torch.empty_like(vols)
    if n > 0:
        _library().iou_box3d_pairwise_kernel(boxes1, boxes2, vols, ious, n, threads=n)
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
    boxes = boxes.contiguous()
    labels_i32 = labels.to(torch.int32).contiguous()
    order, segment_end = _class_segments(labels_i32, scores)

    lib = _library()
    meta = torch.empty((n, 4), dtype=torch.float32, device=boxes.device)
    lib.nms_box_meta_kernel(boxes, meta, n, threads=n)
    is_duplicate = torch.zeros((n,), dtype=torch.bool, device=boxes.device)
    # One SIMD group per box: the threadgroups are one row of 32 threads (the SIMD width of Apple GPUs)
    lib.nms_duplicates_kernel(
        boxes,
        meta,
        order,
        segment_end,
        is_duplicate,
        n,
        float(iou_threshold),
        float(distance_threshold),
        threads=(_SIMD_WIDTH, n),
        group_size=(_SIMD_WIDTH, 1),
    )
    return is_duplicate.logical_not()


_SEGMENT_ATTENTION_HEADER = "segment_attention/segment_attention_utils.h"

# One thread per (head, point) row, see csrc/segment_attention/segment_attention_utils.h. The rows are ordered
# head-major, so the threads of a SIMD group mostly belong to the same segment and read the same keys. The runs of
# segment s start at runs + s * run_stride, see _segment_runs. Their number is a constant of the compiled kernel, so the
# loop over them costs nothing where a segment has one, i.e. attends to itself.
_SEGMENT_ATTENTION_KERNELS = """
#line 1 "metal.py:_SEGMENT_ATTENTION_KERNELS"
kernel void segment_attention_forward(
    device const float* q [[buffer(0)]],             // (N, H, D)
    device const float* k [[buffer(1)]],             // (N, H, D)
    device const float* v [[buffer(2)]],             // (N, H, D)
    device const long* segment_ids [[buffer(3)]],    // (N,)
    device const long* runs [[buffer(4)]],           // (S, run_stride)
    device float* out [[buffer(5)]],                 // (N, H, D)
    device float* lse [[buffer(6)]],                 // (N, H)
    constant long& N [[buffer(7)]],
    constant long& H [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant float& p_drop [[buffer(10)]],
    constant long& seed [[buffer(11)]],
    constant long& run_stride [[buffer(12)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= N * H) {
    return;
  }
  const long h = row / N, i = row % N;
  const long s = segment_ids[i];
  segment_attention::ForwardRow<HEAD_DIM>(q, k, v, out, lse, i, h, runs + s * run_stride, N_RUNS, H, scale, p_drop,
                                          static_cast<uint>(seed));
}

kernel void segment_attention_backward_query(
    device const float* grad_out [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const long* segment_ids [[buffer(6)]],
    device const long* runs [[buffer(7)]],
    device float* grad_q [[buffer(8)]],
    constant long& N [[buffer(9)]],
    constant long& H [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant float& p_drop [[buffer(12)]],
    constant long& seed [[buffer(13)]],
    constant long& run_stride [[buffer(14)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= N * H) {
    return;
  }
  const long h = row / N, i = row % N;
  const long s = segment_ids[i];
  segment_attention::BackwardQueryRow<HEAD_DIM>(grad_out, q, k, v, lse, delta, grad_q, i, h, runs + s * run_stride,
                                                N_RUNS, H, scale, p_drop, static_cast<uint>(seed));
}

kernel void segment_attention_backward_key_value(
    device const float* grad_out [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const long* segment_ids [[buffer(6)]],
    device const long* runs [[buffer(7)]],
    device float* grad_k [[buffer(8)]],
    device float* grad_v [[buffer(9)]],
    constant long& N [[buffer(10)]],
    constant long& H [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& p_drop [[buffer(13)]],
    constant long& seed [[buffer(14)]],
    constant long& run_stride [[buffer(15)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= N * H) {
    return;
  }
  const long h = row / N, j = row % N;
  const long s = segment_ids[j];
  segment_attention::BackwardKeyValueRow<HEAD_DIM>(grad_out, q, k, v, lse, delta, grad_k, grad_v, j, h,
                                                   runs + s * run_stride, N_RUNS, H, scale, p_drop,
                                                   static_cast<uint>(seed));
}
"""


@cache
def _segment_attention_library(head_dim: int, n_runs: int):
    """
    The kernels are compiled for every head dimension (a template parameter, so the rows fit in registers) and number of
    runs per segment.
    """
    source = "#include <metal_stdlib>\nusing namespace metal;\n"
    source += f"#define HEAD_DIM {head_dim}\n#define N_RUNS {n_runs}\n"
    source += _read_header(_SEGMENT_ATTENTION_HEADER, (_SEGMENT_ATTENTION_HEADER,))
    return torch.mps.compile_shader(source + _SEGMENT_ATTENTION_KERNELS)


def _check_segment_attention_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segment_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    dropout_p: float,
    runs: torch.Tensor | None,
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
    if runs is not None and (
        runs.device.type != "mps"
        or runs.dtype != torch.int64
        or runs.dim() != 3
        or runs.shape[0] != cu_seqlens.shape[0] - 1
        or runs.shape[2] != 2
    ):
        raise ValueError(
            f"runs must be an int64 MPS tensor of shape ({cu_seqlens.shape[0] - 1}, R, 2), got "
            f"{runs.dtype} {runs.device} {runs.shape}"
        )
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in [0, 1), got {dropout_p}")
    if q.shape[2] not in _VALID_HEAD_DIMS:
        raise ValueError(f"Head dimension must be one of {_VALID_HEAD_DIMS}, got {q.shape[2]}")


def _segment_runs(cu_seqlens: torch.Tensor, runs: torch.Tensor | None) -> tuple[torch.Tensor, int, int]:
    """
    The buffer with the runs of each segment, its stride and the number of runs. Without a table, these are the pairs of
    adjacent elements of cu_seqlens (a stride of 1), so each segment attends to itself.
    """
    if runs is None:
        return cu_seqlens.contiguous(), 1, 1
    return runs.contiguous(), 2 * runs.shape[1], runs.shape[1]


def segment_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segment_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    dropout_p: float,
    seed: int,
    runs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equivalent to torch.ops.point_frustums.segment_attention_forward, returns out (N, H, D) and lse (N, H)."""
    _check_segment_attention_inputs(q, k, v, segment_ids, cu_seqlens, dropout_p, runs)
    n, h, d = q.shape
    out = torch.empty_like(q)
    lse = torch.empty((n, h), dtype=q.dtype, device=q.device)
    if n > 0 and h > 0:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        segment_ids = segment_ids.contiguous()
        runs, run_stride, n_runs = _segment_runs(cu_seqlens, runs)
        _segment_attention_library(d, n_runs).segment_attention_forward(
            *(q, k, v, segment_ids, runs, out, lse),
            *(n, h, float(scale), float(dropout_p), int(seed), run_stride),
            threads=n * h,
        )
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
    runs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equivalent to torch.ops.point_frustums.segment_attention_backward, returns grad_q, grad_k, grad_v."""
    _check_segment_attention_inputs(q, k, v, segment_ids, cu_seqlens, dropout_p, runs)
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
        grad_out, q, k, v, out, lse = (t.contiguous() for t in (grad_out, q, k, v, out, lse))
        segment_ids = segment_ids.contiguous()
        runs, run_stride, n_runs = _segment_runs(cu_seqlens, runs)
        delta = (grad_out * out).sum(-1).contiguous()
        lib = _segment_attention_library(d, n_runs)
        args = (grad_out, q, k, v, lse, delta, segment_ids, runs)
        hyper = (n, h, float(scale), float(dropout_p), int(seed), run_stride)
        lib.segment_attention_backward_query(*args, grad_q, *hyper, threads=n * h)
        lib.segment_attention_backward_key_value(*args, grad_k, grad_v, *hyper, threads=n * h)
    return grad_q, grad_k, grad_v
