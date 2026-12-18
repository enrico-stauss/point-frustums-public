---
type: finding
status: current
basis: measured
date: 2026-12-18
description: "The CUDA IoU, NMS and segment attention kernels pass their tests on a T4; at D = 16 (the TFE's 64 channels over 4 heads) segment attention takes 2.4 ms forward and 12 ms forward + backward for 230k points; IoU is ~2.5-4.4 ms per 20k pairs"
related: [../objects/ops/box-iou-nms.md, ../objects/ops/segment-attention.md]
superseded_by:
---

# The CUDA kernels of IoU, NMS and segment attention are correct, and fast enough for the current configs

## Result

First build and run of these CUDA kernels. Before this they had only been compiled in CI.

- **Correctness:** all 12 CUDA cases of `test/ops/test_iou_box3d.py` and `test/ops/test_segment_attention.py` pass. They compare against the same references as on the CPU and MPS: exact yaw-only IoU, a Monte Carlo IoU for arbitrary rotations, the NMS rule, and dense float64 attention with all gradients and dropout.
- **Time on a T4**, as the minimum of 10 synchronized runs:

| Kernel | Load | Time |
|---|---|---|
| IoU, pairwise | 20k pairs, yaw-only / arbitrary rotations | 2.45 / 4.39 ms |
| IoU, pairwise | 100k pairs, yaw-only / arbitrary rotations | 10.8 / 20.2 ms |
| IoU, dense | 2000 × 2000, yaw-only | 164 ms |
| NMS | 2k / 20k boxes, 10 classes, clusters of jittered predictions | 3.2 / 36 ms |
| Segment attention, D = 16, H = 2 | 230k points, 7000 segments up to 650 points (Σn² = 17.5M) | 2.4 ms forward, 12.0 ms forward + backward |

- **Registers (ptxas, sm_75):**
  - IoU and NMS use 116–119 registers and a 6.3 KB per-thread stack: the clipped polyhedron lives in local memory.
  - Segment attention needs, per thread:

    | D | forward | backward (query / key-value) |
    |---|---|---|
    | 16 | 63 | 96 / 127 |
    | 32 | 94 | 164 / 216 |
    | 64 | 166 | 255 / 255, both spilling (208 / 640 B of spill stores) |

## How it was measured

- Runs: Colab T4 through the Colab CLI, torch 2.14.1+cu130, nvcc 13.0.
- Code: `main` @ 0e042c8, built with `TORCH_CUDA_ARCH_LIST=7.5 NVCC_FLAGS="-Xptxas -v"`.
- Script and output:
  - `training_logs/colab-cuda/bench.py`
  - `training_logs/colab-cuda/overlap_stats.py`
  - `training_logs/colab-cuda/results-2026-12-18.txt`

## Caveats

- A T4, not the planned training GPU. A 4090 will be several times faster, and the ratios between the kernels may shift.
- The box and segment layouts are synthetic, shaped after the training: jittered clusters, and the segment-size spread of the segment attention ReadMe. The number of IoU pairs per real training step was not measured.

## Implies

What does not pay off, measured:
- **Separating-axis test for IoU:** the bounding-box check already rejects all but 0–3 % of the disjoint pairs, in the OT test scenes and in the benchmark boxes.
- **Bird's-eye-view fast path for IoU:** predictions carry arbitrary 6D rotations, so they aren't upright boxes.
- **Rewriting the IoU clipping:** it is only worth it if a profile of a real training step shows IoU as a large share. Expect a few milliseconds per step at most.

When to optimize segment attention:
- **Trigger:** only for a TFE with D = channels / heads ≥ 32. At D = 16 the kernels are clean.
- **How:** use a group of D/4 lanes per (point, head) row instead of one thread. Each lane holds 4 channels as `float4` and dot products finish with shuffles inside the group. The registers per vector then no longer grow with D, which removes the spills at D = 64 and allows D = 128. The online softmax and the dropout hash stay as they are.
- **Size:** about 150 lines in `segment_attention_cuda.cu`. Also extend the D list in `segment_attention.h` and the assertion in `frustum_encoder.py` to 128.
- **Check:** the dense-reference tests at D = 32/64/128, and a benchmark showing that D = 16 is not slower.
