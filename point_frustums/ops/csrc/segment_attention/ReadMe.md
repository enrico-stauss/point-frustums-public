# Segment attention (block-diagonal attention without padding)

This is exact attention restricted to segments of a packed sequence. In the transformer frustum encoder (TFE), a segment is
the set of points of one frustum. It computes the same thing as xFormers `memory_efficient_attention` with a
`BlockDiagonalMask`, or flash attention "varlen". Unlike those, it runs on CPU, CUDA and MPS from one shared
implementation.

The points of a segment can also attend to a list of **runs**, i.e. ranges of points, instead of their own segment. The
TFE uses this to let a frustum attend to its neighbors on the grid as well (`attention_scope: neighbors`).

## Why a custom kernel

The points per frustum are very uneven. On nuScenes mini at 360x40, a sample has 4–9k non-empty frustums with
32–52 points on average and up to ~650. The alternatives on the Mac all fall short:

| Approach | Memory | Exact | CPU | CUDA | MPS |
|---|---|---|---|---|---|
| Padded SDPA (pad every frustum to the largest) | O(frustums × max²) | yes | ✓ | ✓ | ✓ (doesn't fit) |
| Padded SDPA with a cap of K points | O(frustums × K²) | no, drops points | ✓ | ✓ | ✓ |
| xFormers `BlockDiagonalMask` | O(N) | yes | – | ✓ | – |
| `torch.nn.attention.varlen.varlen_attn`, nested (jagged) tensors | O(N) | yes | – | ✓ (fp16/bf16) | – |
| FlexAttention with a document mask | O(N) | yes | – | ✓ (Triton) | – |
| **This kernel** | **O(N)** | **yes** | ✓ | ✓ | ✓ |

## Design

- **Layout:**
  - The points are sorted by segment and packed without padding.
  - `q`, `k`, `v` are `[N, H, D]`.
  - The segments are given by `cu_seqlens` `[S + 1]` (the same convention as flash attention varlen) and
    `segment_ids` `[N]`.
- **Forward:**
  - One thread per (head, point) row loops over the keys of its segment with an online softmax, as flash attention
    does.
  - It stores only the output and the log-sum-exp (LSE) per row.
- **Runs** (`runs`, `[S, R, 2]`): the points of segment `s` attend to the points in `[runs[s, r, 0], runs[s, r, 1])`.
  - As the points are sorted by frustum in row-major order, adjacent frustums of a row are one run, or two across
    the seam in azimuth. `grid_neighbor_runs` builds the table from the offsets of the neighbors: six runs for 3×3
    frustums, two for any window within the row. A run may be empty.
  - Every kernel loops over runs. Without a table, the runs are the pairs of adjacent elements of `cu_seqlens`, so there
    is one kernel for both cases. On Metal the number of runs is a constant of the compiled kernel, so that the loop
    disappears where there is only one.
  - The runs of a segment must not overlap, and the relation must be symmetric. The backward pass of a key looks up the
    queries that attend to it in the runs of its own segment, so an asymmetric table gives wrong gradients. The kernels
    don't check this; `assert_valid_runs` in `test/ops/test_segment_attention.py` does, for the test of a new table.
- **Backward:**
  - The probabilities are recomputed from the LSE; the attention matrix is never stored.
  - Two passes without atomics: one thread per query row computes `dQ`, and one thread per key row computes `dK`
    and `dV`.
  - `delta = rowsum(dO * O)` is precomputed.
  - The CPU computes all three in one pass per segment, which takes about half the time. This needs each segment to
    write to its own points only, so with runs it uses the two passes.
- **Dropout** on the attention probabilities uses a counter-based hash of `(seed, head, i, j)`. The backward pass
  reproduces the mask without storing it.
- **Rows are ordered head-major,** so the threads of a SIMD group or warp mostly belong to the same segment. They
  read the same keys at the same time, which gives broadcast loads.
- **One algorithm for three backends:**
  - The algorithm lives in `segment_attention_utils.h`, templated on the head dimension (`D` ∈ {4, 8, 16, 32, 64}).
  - It is compiled by the C++ compiler (CPU, `segment_attention_cpu.cpp`) and by nvcc (`segment_attention_cuda.cu`).
  - On MPS it is compiled at runtime with `torch.mps.compile_shader` (`ops/metal.py`), with the same address-space
    macros as the IoU and NMS headers.
- **Python entry point:** `point_frustums.ops.segment_attention.segment_attention`, an autograd function.
  `segment_softmax_pooling` handles the cross attention (one query per segment) exactly with scatter operations; it
  needs no kernel.

## Status

**Correctness** (`test/ops/test_segment_attention.py`):
- Forward and all gradients match a dense float64 reference to ~1e-6 on CPU and MPS, including with dropout (the
  mask is reproduced by a Python port of the hash).
- CUDA: the same tests pass on a T4 (2026-12-18, `map/findings/2026-12-18-cuda-ops-tested-on-t4.md`), with runs too
  (2026-12-25 and 2026-12-28, `map/findings/2026-12-25-neighbor-attention-on-t4.md`).
- MPS: the same tests pass, with runs too (2026-12-25). Not rerun since the number of runs is a constant of the
  compiled kernels (2026-12-28).

**Performance:**
- MPS, synthetic layout: 232k points, 7000 segments up to 650 points (Σn² = 22M), H = 2, D = 16.
  - Forward: 6.6 ms.
  - Forward + backward: 24 ms.
  - The capped, padded SDPA with K = 64 takes 60 ms for forward + backward.
  - There is no extra memory beyond the inputs and outputs.
- In the full TFE (2 encoders, E = 32, ~265k points per sample), the kernel accounts for ~50 of ~400 ms per sample.
  The rest is the dense per-point layers (LayerNorm, qkv, FFN), which are bandwidth-bound. Optimizing the kernel further
  (threadgroup tiling of the keys) would gain little on the Mac.
- Training on nuScenes mini at 360x40, bs 4, MPS: ~11 GB driver memory (peak 12) and ~3.9 s/step, against
  6–8 GB and ~1.6 s/step for the PointNet-like encoder.
- CPU: 0.4 s forward, 2.5 s forward + backward for the synthetic layout. The extension is built without OpenMP on
  macOS, so `at::parallel_for` probably runs single-threaded; the CPU path is meant for testing.

- CUDA with runs, T4, on the frustum sizes of real frames at 480×56 (253k points, at most 64 per frustum, D = 16):
  28 ms forward + backward for the 3×3 frustums (31M pairs) against 8 ms for the own frustum (4.5M pairs). On the Mac (MPS, next to a training) 32 ms against 9 ms.

**Open points:**
- CUDA, measured on a T4 for the synthetic layout above (D = 16): 2.4 ms forward, 12 ms forward + backward.
  - D >= 32 is costly with one thread per row: up to 216 registers at D = 32, spills at D = 64. Before training such a
    TFE, switch the CUDA kernels to a group of D/4 lanes per row (`float4` per lane, dot products by shuffles), which
    also allows D = 128.
  - Compare against `varlen_attn` (needs fp16/bf16) and decide whether to use the native path there.
- Half precision inputs are converted to float32; the kernels compute in float32.
