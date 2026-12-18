---
type: object
cluster: ops
universe: live
status: verified
description: Translation-invariant unbalanced Sinkhorn solver, batched kernels for Metal, CPU and CUDA, replaces POT
verified: 2026-12-17 @ 0e042c8
entity: point_frustums/ops/sinkhorn.py
---

# Sinkhorn solver

Solves the unbalanced OT problems of the target assignment, all samples of a batch together, on every device.

## Why this shape

POT's solver was slow per sample and does not converge to the optimum for unequal marginal penalties; the own solver matches POT for `reg_m = (1, 1)`. Until 2026-12-17 only MPS had a kernel (up to 256 columns) and the model called it once per sample; CPU and CUDA ran a per-problem PyTorch loop, launch-bound on CUDA. Now every device runs the same batched passes over any shape.

## Shape

- `sinkhorn_unbalanced_ti_batch` (`point_frustums/ops/sinkhorn.py:164`): concatenates the problems and builds their layout (`_layout`, `:52`, one for all backends); MPS → `_sinkhorn_metal` (`:77`), CPU/CUDA → `torch.ops.point_frustums.sinkhorn_unbalanced_ti` (`sinkhorn.h`).
- Two passes per iteration (rows, columns) on every backend: `point_frustums/ops/csrc/sinkhorn/sinkhorn.metal` (compiled at runtime with the math prepended, not part of `_C`), `sinkhorn_cpu.cpp`, `sinkhorn_cuda.cu`.
- Shared scalar math: `sinkhorn_math.h` (host, CUDA device and Metal), tested by `test/ops/csrc/test_sinkhorn_math.cpp`.
- `_sinkhorn_torch` (`:122`): the same iteration in plain PyTorch, independent of `sinkhorn_math.h`, the reference of the tests (float64).

## Connected to

- **owned-by:** [target-assignment](../model/target-assignment.md).
- **looks-like-but-is-not:** the unused Python `sinkhorn` in `point_frustums/models/training/target_assignment.py:73` (leftover).

## If you change this

- **Hits:** every assignment; float32 underflow at large rho with small epsilon. A change of the layout or a pass changes three kernels (Metal, CPU, CUDA) together; a formula changes only `sinkhorn_math.h`. CUDA is compiled in CI but tested only on a CUDA machine: build and run the tests on a Colab GPU with the Colab CLI (`colab new --gpu T4`, `colab upload`, `colab exec`), as for the [T4 finding](../../findings/2026-12-18-sinkhorn-kernels-on-t4.md).
- **Does not hit:** inference.

## Surfaces

| Surface | Role |
|---|---|
| `test/ops/test_sinkhorn.py` | each device's kernels vs POT and the float64 reference (ids carry `cpu`/`mps`/`cuda`) |
| `test/ops/test_sinkhorn_math.py` | builds and runs the C++ tests of `sinkhorn_math.h` |
| `test/models/training/test_optimal_transport_assignment.py` | the batched assignment equals each sample alone |

## See

- Derivation: `point_frustums/ops/csrc/sinkhorn/ReadMe.md`
