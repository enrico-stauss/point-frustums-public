---
type: object
cluster: ops
universe: live
status: verified
description: Translation-invariant unbalanced Sinkhorn solver (Metal kernels, PyTorch fallback), replaces POT
verified: 2026-12-08 @ 582357e
entity: point_frustums/ops/sinkhorn.py
---

# Sinkhorn solver

Solves the unbalanced OT problem of the target assignment, per sample or batched in one launch.

## Why this shape

POT's solver was slow per sample and does not converge to the optimum for unequal marginal penalties; the own solver matches POT for `reg_m = (1, 1)` and handles the batch on the GPU.

## Shape

- `sinkhorn_unbalanced_ti` (`point_frustums/ops/sinkhorn.py:194`), batch version `:159`; Metal path `:55`, torch path `:117`.
- Kernel: `point_frustums/ops/csrc/sinkhorn/sinkhorn.metal` (compiled at runtime, not part of `_C`).

## Connected to

- **owned-by:** [target-assignment](../model/target-assignment.md).
- **looks-like-but-is-not:** the unused Python `sinkhorn` in `point_frustums/models/training/target_assignment.py:73` (leftover).

## If you change this

- **Hits:** every assignment; float32 underflow at large rho with small epsilon.
- **Does not hit:** inference.

## Surfaces

| Surface | Role |
|---|---|
| `test/ops/test_sinkhorn.py` | torch and Metal vs POT |

## See

- Derivation: `point_frustums/ops/csrc/sinkhorn/ReadMe.md`
