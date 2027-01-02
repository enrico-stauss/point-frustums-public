---
type: finding
status: current
basis: measured
date: 2026-12-25
description: "Attention to the 3x3 frustums is correct on CUDA and costs 28 ms per layer and frame (forward + backward) on a T4 against 8 ms within the frustum; the whole encoder takes 13 % longer with one such layer"
related: [../objects/ops/segment-attention.md, ../objects/model/frustum-encoder.md]
superseded_by:
---

# Attention to the neighboring frustums is correct on CUDA and affordable

## Result

- **Correctness:** `test/ops/test_segment_attention.py` passes on a T4 (44 CPU and CUDA cases). This includes the attention to the 3x3 frustums against dense float64 attention, with all gradients, dropout, the seam in azimuth and empty frustums. The encoder with a neighbor block agrees between CPU and CUDA to 2e-4 (relative, outputs and gradients).
- **Time on a T4**, mean over 7 real frames (253k points, at most 64 per frustum, 480 x 56 frustums, H = 2, D = 16):

| | pairs | forward | forward + backward |
|---|---|---|---|
| own frustum, kernels before | 4.5M | 1.9–2.1 ms | 8.7–8.9 ms |
| own frustum, kernels with runs | 4.5M | 1.9 ms | 8.2–8.3 ms |
| 3x3 frustums | 31.0M | 7.5 ms | 28.3 ms |

  - The table of runs takes 1.6 ms, once per frame.
  - With checkpointing the forward pass runs twice, so a neighbor layer costs about 36 ms.
- **Whole encoder** (32 channels, 3 blocks, 2 readout queries, checkpointed, batches of 4): 304 ms per frame with `[frustum, neighbors, frustum]` against 269 ms with the own frustum only. The peak memory is 2.50 instead of 2.42 GiB.
- **Windows along the azimuth** (2026-12-28, another T4, same layouts, forward + backward per layer):

| own | 1x3 | 1x5 | 1x7 | 3x3 |
|---|---|---|---|---|
| 8.3–8.5 ms | 14.1 ms | 20.0 ms | 25.7 ms | 27.1 ms |

  - The whole encoder takes 294 ms per frame with one 1x5 block, against 305 ms with 3x3 and 271 ms with the own frustum only.
  - All 26 CUDA cases of the tests pass, 1x5 included, and the encoder with a 1x5 block agrees between CPU and CUDA to 3e-4 (relative; gradients that are zero up to rounding left out).
- **Registers (ptxas):** nearly unchanged; at D = 16 64 / 95 / 124 (forward / query / key-value) against 64 / 94 / 127 before.
- **Metal (M1 Pro, 2026-12-29):** all MPS cases of the tests pass, 1x5 included, and the encoder agrees with the CPU to 2e-4. Forward + backward per layer:

| own, `main` | own | 1x3 | 1x5 | 1x7 | 3x3 |
|---|---|---|---|---|---|
| 8.8–9.1 ms | 8.8–9.0 ms | 14.9 ms | 20.6 ms | 26.1 ms | 28.5 ms |

  - The first version read the number of runs from a buffer, and attention within the frustum was 2–3 % slower. With the number as a constant of the compiled kernel that is gone.
  - The whole encoder takes 638 ms per frame with the own frustum only, 662 ms with 1x3 in all three blocks (+4 %), 685 ms with 1x5 (+7 %) and 731 ms with 3x3 (+15 %).
- **Rotary encoding with absolute azimuths:** angles up to 1508 rad in float32 give an error of the relative angle of at most 0.00012 rad on CUDA, the same as on the CPU. The angles don't need to be wrapped.

## How it was measured

- Runs: Colab T4 through the Colab CLI. No training.
- Code: branch `tfe-neighbor-attention`, compared with `tfe-multiquery` @ 4c23638a in the same session.
- Script and output: `training_logs/colab-cuda/neighbors/bench.py`, `enc.py`, `bench_mps.py`, `bench_mps_offsets.py`, `bench_encoder_mps.py`, `enc_mps.py`, `results-2026-12-25.txt`, `results-2026-12-28.txt`

## Caveats

- The points per frustum are real, the points themselves random; the times don't depend on the values.
- The times of the whole encoder on the T4 are for one block with neighbors and two without (`attention_windows: [[1, 1], [3, 3], [1, 1]]` or `[[1, 1], [1, 5], [1, 1]]`, though that earlier run also used separate frustum-relative `rope` on the local blocks).
- One T4. One M1 Pro, with no training on it, `main` and the branch in turns (3 rounds).
- This says nothing about the detection quality, which needs a training.

## Implies

- The layer stays under the limit of 50 ms per frame set in the plan, although it costs more than the 19 ms estimated there. A training on a T4 gets slower by about 35 ms per sample.
