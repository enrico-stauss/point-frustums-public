---
type: finding
status: current
basis: measured
date: 2026-12-18
description: "The batched two-pass Sinkhorn kernels pass all tests on a T4 and solve a batch of 8 assignment problems in ~12 ms, 15-20x faster than the per-problem PyTorch loop"
related: [../objects/ops/sinkhorn.md, ../objects/model/target-assignment.md, 2026-12-18-cuda-ops-tested-on-t4.md]
superseded_by:
---

# The batched Sinkhorn kernels make the CUDA assignment solve 15-20x faster

## Result

Problems shaped like the target assignment: N = 22725 feature vectors, 5–75 targets, ε = 0.1, stop_thr = 1e-3, 18–20 iterations.

| Batch | Batched kernels | PyTorch loop, one problem at a time (before) |
|---|---|---|
| 4 | 6.1–8.2 ms | 118 ms |
| 8 | 12.1–12.4 ms | 220–236 ms |
| 16 | 20.5–21.6 ms | 335–468 ms |

- **Correctness:** all 24 CUDA cases of `test/ops/test_sinkhorn.py` pass, including the exact iteration counts against POT. The C++ tests of `sinkhorn_math.h` pass as well.
- **Profile (batch 8):**
  - The rows pass is about 85 % of the GPU time.
  - Issuing the loads of 8 rows before their reductions took it from 514 to 414 µs per iteration.
  - The columns pass takes 16–21 µs per iteration; the initialisation and the plan run once at about 0.4 ms each.

## How it was measured

- Runs: Colab T4 through the Colab CLI, torch 2.14.1+cu130, nvcc 13.0.
- Code: branch `sinkhorn-kernels` @ 3164a56.
- Script and output: `training_logs/colab-sinkhorn/bench.py` and `training_logs/colab-sinkhorn/results-2026-12-18.txt`.

## Caveats

- A T4, not the planned training GPU.
- **The rows pass is about 2× above the bandwidth bound:** reading K twice at about 320 GB/s would take about 180 µs. On a GPU whose L2 holds K (a 4090 has 72 MB, K is 29 MB at batch 8) the second read is cheap, so measure the gap there before staging rows in shared memory.
- Synthetic problems. The ranges in the table are from two runs.

## Implies

- On CUDA, Sinkhorn is no longer a notable part of a training step.
- The next lever of the assignment is building the cost matrices, which still runs one sample at a time.
