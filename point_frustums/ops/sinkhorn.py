"""
Translation invariant unbalanced Sinkhorn with KL marginal penalties, as used by the optimal transport target assignment.

The iteration is the H-Sinkhorn of Séjourné et al. (2022) with the reference measure a b^T: each half step maximizes
the translation invariant dual exactly. For rho_1 == rho_2 it is identical to POT's
ot.unbalanced.sinkhorn_unbalanced_translation_invariant (reg_type="kl", the plans agree up to float32 round-off). For
rho_1 != rho_2, POT's iteration does not converge to the optimum, this one does (see ReadMe.md).

All problems of a batch are solved together, of any shape, with two passes per iteration (rows, then columns) and the
scalar math of csrc/sinkhorn/sinkhorn_math.h on every device:

- MPS: the Metal kernels of csrc/sinkhorn/sinkhorn.metal, compiled at runtime.
- CPU and CUDA: the extension's op `sinkhorn_unbalanced_ti` (csrc/sinkhorn/sinkhorn_cpu.cpp, sinkhorn_cuda.cu).
`_sinkhorn_torch` is the same iteration in plain PyTorch for one problem: the reference of the tests (in float64).

The derivation of the iteration and how it maps to the code: csrc/sinkhorn/ReadMe.md.
"""

from collections.abc import Sequence
from functools import cache, partial
from pathlib import Path

import torch

_CSRC = Path(__file__).parent / "csrc" / "sinkhorn"
# The rows of a block: one threadgroup of 256 threads on the GPU (kBlockRows of sinkhorn.h)
_BLOCK_ROWS = 256
# The host checks every few iterations whether all problems are done (a synchronization with the GPU)
_CHECK_EVERY = 8


def _parameters(reg: float, reg_m: tuple[float, float]) -> dict[str, float]:
    """
    The exponents of the iteration (notation of csrc/sinkhorn/ReadMe.md), for finite penalties rho_1, rho_2. For
    _sinkhorn_torch, which is kept independent of the kernels' math (sinkhorn_math.h) to test it.
    """
    r1, r2 = reg_m
    if not (0 < r1 < float("inf") and 0 < r2 < float("inf") and reg > 0):
        raise ValueError(f"Expected finite positive reg and reg_m, got reg={reg}, reg_m={reg_m}")
    return {
        "reg": reg,
        "fi_1": r1 / (r1 + reg),
        "fi_2": r2 / (r2 + reg),
        "theta_1": r1 / (reg + r1 + r2),
        "theta_2": r2 / (reg + r1 + r2),
        "ratio_1": reg / r1,
        "ratio_2": reg / r2,
        "fi_12": r1 * r2 / (r1 + r2),
    }


def _layout(shapes: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    The layout of a batch for the kernels (sinkhorn.h): per problem N, C, the offsets of its rows, columns and matrix,
    its first block, number of blocks and the offset of its column partials; per block of _BLOCK_ROWS rows its problem
    and row range. Returns info (P, 8) and blocks (B, 3) as int32 CPU tensors and the number of column partials.
    """
    info, blocks = [], []
    row = col = mat = pcol = 0
    for index, (n, c) in enumerate(shapes):
        n_blocks = -(-n // _BLOCK_ROWS)
        info.append([n, c, row, col, mat, len(blocks), n_blocks, pcol])
        blocks.extend([index, start, min(start + _BLOCK_ROWS, n)] for start in range(0, n, _BLOCK_ROWS))
        row, col, mat, pcol = row + n, col + c, mat + n * c, pcol + n_blocks * c
    if max(mat, pcol) >= 2**31:
        raise ValueError(f"The Sinkhorn kernels use 32 bit indices, the batch has {mat} cost entries")
    as_tensor = partial(torch.tensor, dtype=torch.int32)
    return as_tensor(info).reshape(-1, 8), as_tensor(blocks).reshape(-1, 3), pcol


@cache
def _library():
    source = (_CSRC / "sinkhorn_math.h").read_text() + (_CSRC / "sinkhorn.metal").read_text()
    return torch.mps.compile_shader("#include <metal_stdlib>\nusing namespace metal;\n" + source)


def _sinkhorn_metal(
    a: torch.Tensor,
    b: torch.Tensor,
    M: torch.Tensor,
    info: torch.Tensor,
    blocks: torch.Tensor,
    n_partial_cols: int,
    hyper: list[float],
    max_iter: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The host of sinkhorn.metal: the problems concatenated as for the extension's op (sinkhorn.h)."""
    device = M.device
    n_problems, n_blocks = info.shape[0], blocks.shape[0]
    n, c = info[:, 0], info[:, 1]
    status = torch.where((n > 0) & (c > 0), 0, 2).to(device=device, dtype=torch.int32)
    n_iter = torch.zeros(n_problems, dtype=torch.int32, device=device)
    info, blocks = info.to(device), blocks.to(device)
    hyper = torch.tensor(hyper, dtype=torch.float32, device=device)
    K = M.clone()  # the plans in the end
    u, u_hat = torch.ones_like(a), torch.empty_like(a)
    v, v_bar, v_new = torch.ones_like(b), torch.ones_like(b), torch.empty_like(b)
    state = torch.zeros((n_problems, 3), dtype=torch.float32, device=device)
    partials = torch.empty((n_blocks, 5), dtype=torch.float32, device=device)
    partial_cols = torch.empty(max(n_partial_cols, 1), dtype=torch.float32, device=device)

    lib = _library()
    # Without rows every problem is empty (a grid of zero threads is an error)
    if n_blocks > 0:
        rows = {"threads": n_blocks * 256, "group_size": 256}
        cols = {"threads": n_problems * 256, "group_size": 256}
        lib.sinkhorn_init(a, b, K, info, blocks, hyper, **rows)
        for i in range(max_iter):
            lib.sinkhorn_rows(
                a, K, v_bar, u_hat, u, partials, partial_cols, state, status, n_iter, info, blocks, hyper, **rows
            )
            lib.sinkhorn_columns(b, v, v_bar, v_new, partials, partial_cols, state, status, n_iter, info, hyper, **cols)
            if (i + 1) % _CHECK_EVERY == 0 and not bool((status == 0).any()):
                break
        lib.sinkhorn_plan(K, u, u_hat, v, state, status, n_iter, info, blocks, **rows)
    # Synchronize before the buffers of this function are released: the MPS stream does not retain the buffers of
    # custom kernels, so the allocator could otherwise reuse memory that is still in use
    n_iter = n_iter.cpu()
    return K, n_iter


def _sinkhorn_torch(
    a: torch.Tensor,
    b: torch.Tensor,
    M: torch.Tensor,
    reg: float,
    reg_m: tuple[float, float],
    stop_thr: float,
    max_iter: int,
    check_every: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = _parameters(reg, reg_m)
    K = a[:, None] * b[None, :] * torch.exp(-M / reg)
    u, v = torch.ones_like(a), torch.ones_like(b)
    u_bar, v_bar = u, v
    done = torch.zeros((), dtype=torch.bool, device=M.device)
    n_iter = torch.zeros((), dtype=torch.int32, device=M.device)
    for i in range(max_iter):
        # The exact maximization of the translation invariant dual over u_bar, then over v_bar (ReadMe.md)
        u_hat = (a / (K @ v_bar)) ** p["fi_1"]
        u_bar_new = (
            u_hat * (torch.sum(b * v_bar ** (-p["ratio_2"])) / torch.sum(a * u_hat ** (-p["ratio_1"]))) ** p["theta_2"]
        )
        ktu = K.T @ u_bar_new
        sum_u = torch.sum(a * u_bar_new ** (-p["ratio_1"]))
        v_hat = (b / ktu) ** p["fi_2"]
        v_bar_new = v_hat * (sum_u / torch.sum(b * v_hat ** (-p["ratio_2"]))) ** p["theta_1"]
        error = torch.any(ktu == 0) | ~torch.all(torch.isfinite(u_bar_new)) | ~torch.all(torch.isfinite(v_bar_new))
        t = (sum_u / torch.sum(b * v_bar_new ** (-p["ratio_2"]))) ** (p["fi_12"] / reg)
        u_new, v_new = u_bar_new * t, v_bar_new / t
        err_u = (u_new - u).abs().max() / torch.maximum(torch.maximum(u_new.abs().max(), u.abs().max()), u.new_ones(()))
        err_v = (v_new - v).abs().max() / torch.maximum(torch.maximum(v_new.abs().max(), v.abs().max()), v.new_ones(()))
        # A numerical error keeps the previous iterate, convergence keeps the new one; both end the iteration
        keep = done | error
        u, v = torch.where(keep, u, u_new), torch.where(keep, v, v_new)
        u_bar, v_bar = torch.where(keep, u_bar, u_bar_new), torch.where(keep, v_bar, v_bar_new)
        n_iter = n_iter + (~keep).int()
        done = keep | (0.5 * (err_u + err_v) < stop_thr)
        if (i + 1) % check_every == 0 and bool(done):
            break
    return u[:, None] * K * v[None, :], n_iter


def sinkhorn_unbalanced_ti_batch(
    problems: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    reg: float,
    reg_m: tuple[float, float] = (1.0, 1.0),
    stop_thr: float = 1e-6,
    max_iter: int = 1000,
) -> tuple[list[torch.Tensor], list[int]]:
    """
    Solve several unbalanced OT problems (a: (N,), b: (C,), M: (N, C)), with the same hyperparameters, together.
    :param problems: The marginals a, b and the cost M of each problem, all on one device
    :param reg: The entropic regularization epsilon
    :param reg_m: The KL penalties rho_1, rho_2 of the marginals a and b
    :param stop_thr: Stop when the relative change of the scalings u, v is below this threshold
    :param max_iter: The maximum number of iterations
    :return: The transport plans (N, C) in float32 and the number of iterations of each problem
    """
    if not problems:
        return [], []
    _parameters(reg, reg_m)  # refuses invalid hyperparameters
    shapes = [tuple(M.shape) for _, _, M in problems]
    info, blocks, n_partial_cols = _layout(shapes)
    a, b, M = (torch.cat([p[k].reshape(-1) for p in problems]).float().contiguous() for k in range(3))
    if M.device.type == "mps":
        hyper = [reg, reg_m[0], reg_m[1], stop_thr]
        plans, n_iter = _sinkhorn_metal(a, b, M, info, blocks, n_partial_cols, hyper, max_iter)
    else:
        plans, n_iter = torch.ops.point_frustums.sinkhorn_unbalanced_ti(
            a, b, M, info, blocks, reg, reg_m[0], reg_m[1], stop_thr, max_iter
        )
    plans = [chunk.view(n, c) for chunk, (n, c) in zip(plans.split([n * c for n, c in shapes]), shapes)]
    return plans, n_iter.tolist()
