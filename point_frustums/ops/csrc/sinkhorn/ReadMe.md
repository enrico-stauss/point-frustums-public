# Translation Invariant Unbalanced Sinkhorn (Metal · PyTorch)

The optimal transport target assignment (`TargetAssignment.strategy: optimal_transport`) matches the predictions of
the network to the targets by solving an **unbalanced optimal transport (OT) problem** per sample; the problems of
all samples of a batch are solved together. This directory contains the solver's kernels for every device: Metal
(`sinkhorn.metal`, compiled at runtime), CPU (`sinkhorn_cpu.cpp`) and CUDA (`sinkhorn_cuda.cu`), the latter two as the
extension's op `torch.ops.point_frustums.sinkhorn_unbalanced_ti` (`sinkhorn.h`).
[`point_frustums/ops/sinkhorn.py`](../../sinkhorn.py) holds the host code and the same iteration in plain PyTorch
(`_sinkhorn_torch`), the reference of the tests.

```python
from point_frustums.ops.sinkhorn import sinkhorn_unbalanced_ti_batch

plans, n_iter = sinkhorn_unbalanced_ti_batch([(a, b, M), ...], reg=0.1, reg_m=(1.0, 1.0), stop_thr=1e-3)
```

Before, the assignment used `ot.unbalanced.sinkhorn_unbalanced_translation_invariant` from POT. For the
configuration of the model (`reg_m = (1, 1)`), the new solver computes the same iterates (the plans agree up to
float32 round-off, the number of iterations and the assignments are identical on recorded batches of the training).
For `rho_1 != rho_2`, POT's iteration does not converge to the optimum, see [below](#comparison-with-pot).

## The Assignment Problem

For one sample with `N` predictions (feature vectors) and `T` targets:

- **Demand** `a ∈ R^N`: every prediction demands one unit, `a_i = 1`.
- **Supply** `b ∈ R^C`, `C = T + 1`: target `j` supplies `b_j = max(min_k, Σ top-max_k IoU(·, j))` units (the dynamic
  `k` of OTA [4]); the last column is the background, which supplies the rest, `b_T = N - Σ_{j<T} b_j`.
- **Cost** `M ∈ R^{N×C}`: classification (focal loss), `1 - IoU` and the normalized center distance for the targets,
  the classification against "no object" for the background. Pairs outside the receptive field pre-mapping get a
  constant offset, so that they are more expensive than any pre-mapped pair.

Every prediction is then assigned to the column of the plan `π` with the largest entry (after scaling each column to
a maximum of 1), the background column means negative.

OTA [4] solves this as a *balanced* problem (the marginals are constraints). Here both marginals are relaxed with a KL
penalty, so that a target does not have to receive exactly `b_j` predictions (unbalanced OT [1]).

## Derivation

### The problem and its dual

With `KL(p|q) = Σ p log(p/q) - p + q` (the generalized KL divergence, for non-negative vectors that do not have to
sum to the same mass), the entropic unbalanced OT problem is [1, 2]

```
min_{π ≥ 0}  <M, π> + ε KL(π | a ⊗ b) + ρ₁ KL(π 1 | a) + ρ₂ KL(πᵀ 1 | b)                                  (P)
```

`ε` is the entropic regularization (`TargetAssignment.epsilon`, `reg`), `ρ₁, ρ₂` the penalties of the demand and
the supply marginal (`reg_m`). Its dual is [2, Eq. 3]

```
F(f, g) = ρ₁ <a, 1 - e^{-f/ρ₁}> + ρ₂ <b, 1 - e^{-g/ρ₂}> - ε <a ⊗ b, e^{(f ⊕ g - M)/ε} - 1>                    (D)
```

with `(f ⊕ g - M)_ij = f_i + g_j - M_ij`. The optimal plan follows from the optimal potentials as
`π_ij = a_i b_j e^{(f_i + g_j - M_ij)/ε}`. In terms of the **scalings** `u = e^{f/ε}`, `v = e^{g/ε}` and the
**kernel** `K_ij = a_i b_j e^{-M_ij/ε}`:

```
π = diag(u) K diag(v)
```

### Unbalanced Sinkhorn

Maximizing `F` over `f` for a fixed `g`, the stationarity condition of `f_i` is

```
e^{-f_i/ρ₁} = e^{f_i/ε} Σ_j b_j e^{(g_j - M_ij)/ε} = e^{f_i/ε} (K v)_i / a_i
```

which gives the unbalanced Sinkhorn iteration of Chizat et al. [1], alternating in `u` and `v`:

```
u = (a / K v)^{φ₁},   v = (b / Kᵀ u)^{φ₂},   φ_k = ρ_k / (ρ_k + ε)
```

For `ρ → ∞` (`φ → 1`) this is the balanced Sinkhorn of Cuturi [5]. For finite `ρ` the iteration converges linearly,
but slowly when `ε ≪ ρ`: the dual is not invariant to the translation `(f + λ, g - λ)` (unlike the balanced one), and
an error of the translation only decays by `(ρ/(ε+ρ))²` per iteration [2, Sec. 1]. With `ε = 0.1, ρ = 1`, that is a
factor of `0.83` per iteration.

### Translation invariant dual

Séjourné et al. [2] remove the slow mode by optimizing the translation explicitly:

```
H(f̄, ḡ) = sup_λ F(f̄ + λ, ḡ - λ)
```

`H` is invariant to `(f̄ + δ, ḡ - δ)`. The entropic term of `F` does not depend on `λ`, so the optimal translation
follows from `<a, e^{-(f̄+λ)/ρ₁}> = <b, e^{-(ḡ-λ)/ρ₂}>` in closed form [2, Prop. 2]:

```
λ*(f̄, ḡ) = ρ₁ρ₂/(ρ₁+ρ₂) · log(A / B),   A = <a, e^{-f̄/ρ₁}> = <a, ū^{-ε/ρ₁}>,   B = <b, e^{-ḡ/ρ₂}> = <b, v̄^{-ε/ρ₂}>
```

Inserting `λ*` gives [2, Prop. 3]

```
H(f̄, ḡ) = const - ε <a ⊗ b, e^{(f̄ ⊕ ḡ - M)/ε} - 1> - (ρ₁+ρ₂) A^{ρ₁/(ρ₁+ρ₂)} B^{ρ₂/(ρ₁+ρ₂)}
```

### The H-Sinkhorn update

The solver alternates the *exact* maximization of `H` over `f̄` and over `ḡ` (H-Sinkhorn [2, Sec. 3]). The
stationarity condition of `f̄_i` is

```
A^{-ρ₂/(ρ₁+ρ₂)} B^{ρ₂/(ρ₁+ρ₂)} e^{-f̄_i/ρ₁} = e^{f̄_i/ε} (K v̄)_i / a_i
```

i.e. the Sinkhorn condition for the translated potential `f̄ + λ*`. Since `A` depends on all of `f̄`, the solution is
the standard update `û = (a / K v̄)^{φ₁}` (`f̂ = ε log û`) plus a constant: with `f̄ = f̂ - δ`, `A = e^{δ/ρ₁} Â`
(`Â = <a, û^{-ε/ρ₁}>`), and solving the condition for `δ` gives

```
δ = ε ρ₂ / (ε + ρ₁ + ρ₂) · log(Â / B)
```

So, with `θ_k = ρ_k / (ε + ρ₁ + ρ₂)` and symmetrically for `v̄`:

```
û = (a / K v̄)^{φ₁},      ū = û · (B / Â)^{θ₂},     Â = <a, û^{-ε/ρ₁}>,  B = <b, v̄^{-ε/ρ₂}>
v̂ = (b / Kᵀ ū)^{φ₂},     v̄ = v̂ · (A / B̂)^{θ₁},     B̂ = <b, v̂^{-ε/ρ₂}>,  A = <a, ū^{-ε/ρ₁}>
```

For `ρ₁ = ρ₂ = ρ` this is Prop. 4 of [2]: in the log domain, `f̄ = f̂ + ξ (Smin_ρ(f̂) - Smin_ρ(ḡ))` with
`ξ = ε/(ε+2ρ)` and `Smin_ρ(f) = -ρ log <a, e^{-f/ρ}>`. The paper proves a contraction rate that improves on the
standard iteration by the factor `κ_ε(a) κ_ε(b)` [2, Thm. 1].

After each iteration, the dual iterate is translated by `λ*`:

```
t = e^{λ*/ε} = (A / B)^{ρ₁ρ₂ / ((ρ₁+ρ₂) ε)},    u = ū · t,    v = v̄ / t
```

and the iteration stops when the relative change of `u` and `v` is below `stop_thr` (the criterion of POT):

```
err = ½ ( max|u - u_prev| / max(|u|, |u_prev|, 1) + max|v - v_prev| / max(|v|, |v_prev|, 1) )
```

If `Kᵀ u` has a zero or `ū`, `v̄` are not finite, the iteration stops and keeps the previous `u, v` (as POT does). The
plan is `π = diag(u) K diag(v)`.

### Comparison with POT

POT's `sinkhorn_unbalanced_translation_invariant` (0.9.7) applies the factors before the normalization:

```
û' = (a / K v̄)^{φ₁} · <b, v̄^{ε/ρ₂}>^{k₂},  ū = û' <a, û'^{-ε/ρ₁}>^{-θ₂},   k_k = ρ_k² / ((ε+ρ_k)(ρ₁+ρ₂))
v̂' = (b / Kᵀ ū)^{φ₂} · A^{k₁},             v̄ = v̂' <b, v̂'^{-ε/ρ₂}>^{-θ₁}
```

- A constant factor in the update of `ū` only translates `(f̄, ḡ)`, which `H` and the translated `(u, v)` do not
  depend on, so the first factor is harmless.
- The factor `A^{k₁}` of `v̄` is applied before the normalization, which turns it into `A^{k₁ (1 + ε θ₁ / ρ₂)}`. The
  exponent equals the `θ₁` of the exact update only for `ρ₁ = ρ₂`.

Verified numerically (float64, `test/ops/test_sinkhorn.py` and on recorded problems of the training): for
`ρ₁ = ρ₂` the iterates of both agree to `1e-13`; for `ρ = (1, 3)` and `(3, 1)`, POT's iteration converges to a plan
that is `8 %` and `45 %` (maximum relative difference) away from the optimum of the classical unbalanced Sinkhorn,
the exact update reaches it to `1e-11`, in fewer than half the iterations. This is a likely reason why the published
code did not seem to match the paper.

## From the Derivation to the Code

### PyTorch (`_sinkhorn_torch`, the reference)

The updates above, line by line, for one problem. A problem that is done (converged or numerical error) is frozen
with `torch.where`, and the host only checks every `check_every = 10` iterations whether to stop. The result is the
same as with a check in every iteration (POT synchronizes with the device several times per iteration).

### Two passes per iteration

The kernels do not compute `ū` explicitly. The normalization of `û` is one scalar per problem,
`norm = (B / Â)^{θ₂}`, so

```
Kᵀ ū = norm · Kᵀ û,        A = <a, ū^{-ε/ρ₁}> = norm^{-ε/ρ₁} · Â
```

and both `Kᵀ û` and `Â` follow from the rows alone: one pass over the rows computes `K v̄`, `û` and the sums, one pass
over the columns of each problem does the rest. The translation `u = ū t = û · norm · t` is applied by the next rows
pass, which reads the old `û` before it overwrites it (and so also yields the change of `u` for the stopping
criterion); the columns pass then decides convergence of the previous iteration before it computes the next one.

| Pass | Per | Computes |
|---|---|---|
| rows | block of 256 rows | `u` of the previous iteration and its change, `(K v̄)_i`, `û_i`, partials of `Kᵀ û`, `Â`, `max û` and a non-finite flag |
| columns | problem | convergence of the previous iteration; `B`, `norm`, `A`, `Kᵀ ū`, `v̂`, `v̄`, `t`, `v` and their change |

- **Shared math:** every formula of the iteration is one function of `sinkhorn_math.h`, used by all three backends
  (the Metal source is compiled with it prepended) and tested on its own (`test/ops/csrc/test_sinkhorn_math.cpp`).
- **Errors as in POT:** a zero in `Kᵀ ū` or a non-finite `ū` or `v̄` stops the problem and keeps the previous `u, v`.
  `ū = û · norm` overflows somewhere exactly if it overflows at the largest `û` (the product is monotonic), so the
  rows pass reduces `max û` instead of testing each `ū`.
- **Deterministic:** sums over the rows of a problem go through one partial per block, reduced in block order.
- **State on the device:** each pass first reads the status of its problem and returns at once if it is done; the
  GPU hosts synchronize only every 8 iterations to see whether all problems are done.
- **Layout** (`sinkhorn.py: _layout`, the same for all backends): the problems concatenated, the rows of each problem
  in blocks of 256 (a block never spans two problems), 32 bit indices (the host refuses larger batches).
- **In place:** `M` is turned into `K` and in the end into the plan.
- **Empty problems** (no rows or no columns) take no iteration, as in the PyTorch implementation.
- **Fast math** may remove `isnan`/`isinf`, so `not_finite` tests the bit pattern of the exponent.

### Backends

- **GPU (Metal, CUDA):** a block of 256 rows is one threadgroup of 8 simdgroups (warps), 32 rows each. A simdgroup
  reads each of its rows with the lanes over the columns (coalesced): once for `K v̄` (a simdgroup sum), once more
  from the cache for `Kᵀ û`, a tile of 256 columns at a time with the accumulators in registers and `û` of row `r`
  broadcast from lane `r`; the accumulators are then summed over the simdgroups in threadgroup (shared) memory. The
  columns pass is one threadgroup per problem. CUDA uses warp shuffles, `__ldg` and CUB's block reductions; Metal its
  simdgroup functions.
- **CPU:** the rows pass is parallel over the blocks; per row, a vectorized dot product (`at::vec`) and the
  accumulation of `Kᵀ û` while the row is still in the L1 cache. The columns pass is parallel over the problems.

## Performance

Recorded batches of the training run (nuScenes, 4 samples per batch, `N = 22725` feature vectors, `T = 5…75`
targets, `ε = 0.1`, `stop_thr = 1e-3`, about 20 to 30 iterations), Apple M-series GPU (MPS):

| | per problem |
|---|---|
| POT | 80-125 ms |
| PyTorch implementation (host check every 10 iterations) | 25-35 ms |
| Metal, one problem per call | 9-13 ms |
| Metal, batch of 4 problems | 6-7 ms |

The whole loss of a training step (including the cost matrices and the other losses) went from about 590 ms to
about 255 ms per batch, measured with `get_losses` on 8 real batches. These numbers are from the earlier five-pass
Metal kernels called once per sample; the model now solves all samples of a batch in one call with the two-pass
kernels. On a T4 (CUDA), a batch of 8 such problems takes about 12 ms, against 220 ms for the PyTorch iteration called
once per problem (`map/findings/2026-12-18-sinkhorn-kernels-on-t4.md`).

## References

1. L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard. *Scaling Algorithms for Unbalanced Optimal Transport Problems.*
   Mathematics of Computation 87(314), 2018. [arXiv:1607.05816](https://arxiv.org/abs/1607.05816)
2. T. Séjourné, F.-X. Vialard, G. Peyré. *Faster Unbalanced Optimal Transport: Translation Invariant Sinkhorn and 1-D
   Frank-Wolfe.* AISTATS 2022. [arXiv:2201.00730](https://arxiv.org/abs/2201.00730)
3. G. Peyré, M. Cuturi. *Computational Optimal Transport.* Foundations and Trends in Machine Learning 11(5-6), 2019.
   [arXiv:1803.00567](https://arxiv.org/abs/1803.00567) (Chapter 4 on Sinkhorn, Section 10.2 on unbalanced OT)
4. Z. Ge, S. Liu, Z. Li, O. Yoshie, J. Sun. *OTA: Optimal Transport Assignment for Object Detection.* CVPR 2021.
   [arXiv:2103.14259](https://arxiv.org/abs/2103.14259)
5. M. Cuturi. *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.* NeurIPS 2013.
   [arXiv:1306.0895](https://arxiv.org/abs/1306.0895)
6. R. Flamary et al. *POT: Python Optimal Transport.* JMLR 22(78), 2021. The previous solver:
   `ot.unbalanced.sinkhorn_unbalanced_translation_invariant`.
