import warnings

import pytest
import torch
from ot.unbalanced import sinkhorn_unbalanced, sinkhorn_unbalanced_translation_invariant

from point_frustums.ops.sinkhorn import _sinkhorn_torch, sinkhorn_unbalanced_ti_batch

DEVICES = (
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
)


def assignment_problem(n: int, m: int, seed: int, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    """
    A problem shaped like the target assignment: n predictions with demand 1, m targets with a supply of a few
    predictions each and the background column with the rest. Every prediction has a low cost for a few targets (the
    pre-mapping) and a high cost for all others; the background is a little more expensive than any foreground.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.ones(n)
    # At most half of the predictions are supplied by the targets, the rest by the background
    supply = (torch.rand(m, generator=g) * 0.8 + 0.2) * min(20.0, 0.5 * n / m)
    b = torch.cat([supply, (n - supply.sum()).reshape(1)])
    pre_mapped = torch.rand(n, m, generator=g) < 0.02
    cost = torch.rand(n, m, generator=g) * 2.0 + 2.2 * (~pre_mapped)
    background = torch.rand(n, 1, generator=g) * 0.5 + 2.5
    M = torch.cat([cost, background], dim=1)
    return a.to(device), b.to(device), M.to(device)


def pot(a, b, M, reg=0.1, stop_thr=1e-3, max_iter=1000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan, log = sinkhorn_unbalanced_translation_invariant(
            a, b, M, reg, reg_m=(1.0, 1.0), reg_type="kl", stopThr=stop_thr, numItermax=max_iter, log=True
        )
    return plan, len(log["err"])


def assign(plan: torch.Tensor) -> torch.Tensor:
    """As the target assignment: rescale each column to a maximum of 1, the best column of each row."""
    return (plan / plan.max(dim=0).values[None, :]).argmax(dim=1)


def assert_plans_close(plan, reference):
    plan, reference = plan.cpu(), reference.cpu()
    scale = reference.abs().max()
    torch.testing.assert_close(plan / scale, reference / scale, rtol=0, atol=1e-4)


@pytest.mark.parametrize("n, m", [(500, 7), (3000, 40), (1000, 1)])
def test_torch_matches_pot(n: int, m: int):
    a, b, M = assignment_problem(n, m, seed=n + m)
    reference, n_iter_pot = pot(a, b, M)
    plan, n_iter = _sinkhorn_torch(a, b, M, 0.1, (1.0, 1.0), 1e-3, 1000)
    assert int(n_iter) == n_iter_pot
    assert_plans_close(plan, reference)
    assert torch.equal(assign(plan), assign(reference))


def test_converges_to_the_optimum():
    """With a tight threshold, the plan agrees with POT (float64) to high precision."""
    a, b, M = (x.double() for x in assignment_problem(400, 9, seed=1))
    reference, _ = pot(a, b, M, stop_thr=1e-12, max_iter=20000)
    plan, _ = _sinkhorn_torch(a, b, M, 0.1, (1.0, 1.0), 1e-12, 20000)
    torch.testing.assert_close(plan, reference, rtol=1e-8, atol=1e-10)


def optimum(a, b, M, reg_m, reg=0.1):
    """The optimal plan from the classical (not translation invariant) unbalanced Sinkhorn, run to convergence."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sinkhorn_unbalanced(
            a, b, M, reg, reg_m, method="sinkhorn", reg_type="kl", numItermax=200000, stopThr=1e-13
        )


@pytest.mark.parametrize("reg_m", [(1.0, 3.0), (3.0, 1.0), (0.5, 0.5)])
def test_unequal_penalties_converge_to_the_optimum(reg_m):
    """For rho_1 != rho_2, POT's translation invariant iteration does not converge to the optimum (ReadMe.md), the
    exact maximization of the translation invariant dual does."""
    a, b, M = (x.double() for x in assignment_problem(600, 8, seed=2))
    reference = optimum(a, b, M, reg_m)
    plan, _ = _sinkhorn_torch(a, b, M, 0.1, reg_m, 1e-12, 20000)
    torch.testing.assert_close(plan, reference, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reg_m", [(1.0, 3.0), (3.0, 1.0)])
def test_kernel_unequal_penalties_converge_to_the_optimum(device: str, reg_m):
    """Ensure that the kernels of each device converge to the optimum for unequal penalties."""
    a, b, M = assignment_problem(600, 8, seed=2)
    reference = optimum(a.double(), b.double(), M.double(), reg_m).float()
    plans, _ = sinkhorn_unbalanced_ti_batch([(a.to(device), b.to(device), M.to(device))], 0.1, reg_m, 1e-7, 20000)
    assert_plans_close(plans[0], reference)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n, m", [(500, 7), (3000, 40), (22725, 63), (300, 255), (300, 600), (1000, 1)])
def test_kernel_matches_pot(device: str, n: int, m: int):
    """Ensure that the kernels of each device take POT's iterations and reach its plan and assignment, also for more
    columns than a tile of the GPU kernels holds."""
    a, b, M = assignment_problem(n, m, seed=n + m, device=device)
    reference, n_iter_pot = pot(a.cpu(), b.cpu(), M.cpu())
    plans, n_iter = sinkhorn_unbalanced_ti_batch([(a, b, M)], 0.1, (1.0, 1.0), 1e-3, 1000)
    assert n_iter[0] == n_iter_pot
    assert_plans_close(plans[0], reference)
    assert torch.equal(assign(plans[0].cpu()), assign(reference))


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_batch_of_different_shapes(device: str):
    """Ensure that a batch mixes problems of different sizes (a row block never spans two problems), each solved as if
    it were alone."""
    problems = [
        assignment_problem(n, m, seed=i, device=device)
        for i, (n, m) in enumerate([(700, 5), (257, 33), (5000, 80), (300, 300), (1, 3)])
    ]
    plans, n_iter = sinkhorn_unbalanced_ti_batch(problems, 0.1, (1.0, 1.0), 1e-3, 1000)
    for (a, b, M), plan, it in zip(problems, plans, n_iter):
        reference, n_iter_pot = pot(a.cpu(), b.cpu(), M.cpu())
        assert plan.shape == M.shape
        assert it == n_iter_pot
        assert_plans_close(plan, reference)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_empty_problems(device: str):
    """Ensure that a problem without rows or columns takes no iteration and gives an empty plan, next to a regular
    one that is solved as if it were alone."""
    regular = assignment_problem(400, 6, seed=6, device=device)
    no_rows = (torch.ones(0, device=device), torch.ones(4, device=device), torch.ones(0, 4, device=device))
    no_cols = (torch.ones(5, device=device), torch.ones(0, device=device), torch.ones(5, 0, device=device))
    plans, n_iter = sinkhorn_unbalanced_ti_batch([no_rows, regular, no_cols], 0.1, (1.0, 1.0), 1e-3, 1000)
    assert [tuple(p.shape) for p in plans] == [(0, 4), (400, 7), (5, 0)]
    reference, n_iter_pot = pot(*(x.cpu() for x in regular))
    assert n_iter == [0, n_iter_pot, 0]
    assert_plans_close(plans[1], reference)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_numerical_error_keeps_the_previous_iterate(device: str):
    """Ensure that a row with a cost that underflows exp(-M / reg) (K v is zero) stops the iteration and keeps the
    previous iterate, as POT does (here the initial one, the plan is K itself)."""
    a, b, M = assignment_problem(400, 6, seed=3)
    M[5] = 1e4
    reference, n_iter_pot = pot(a, b, M)
    plans, n_iter = sinkhorn_unbalanced_ti_batch([(a.to(device), b.to(device), M.to(device))], 0.1, (1.0, 1.0), 1e-3)
    assert n_iter[0] == n_iter_pot == 0
    assert_plans_close(plans[0], reference)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_detects_nan(device: str):
    """Ensure that a negative background supply, which makes v NaN in the first iteration, stops the iteration as POT
    does (fast math must not optimize the check away)."""
    a, b, M = assignment_problem(400, 6, seed=4)
    b[-1] = -10.0
    reference, n_iter_pot = pot(a, b, M)
    plans, n_iter = sinkhorn_unbalanced_ti_batch([(a.to(device), b.to(device), M.to(device))], 0.1, (1.0, 1.0), 1e-3)
    assert n_iter[0] == n_iter_pot == 0
    # POT builds K from log(a b^T), which is NaN in the column with the negative supply: compare the others
    assert_plans_close(plans[0][:, :-1], reference[:, :-1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reg_m", [(1.0, 1.0), (10.0, 10.0), (1.0, 3.0)])
@pytest.mark.parametrize("n, m", [(500, 7), (3000, 40), (300, 255), (300, 600)])
def test_matches_pure_torch_reference(device: str, reg_m, n: int, m: int):
    """Ensure that the kernels of each device (Metal on MPS, the extension on the CPU and CUDA) reach the plan of the
    pure PyTorch implementation in float64 on the CPU, both run to convergence."""
    a, b, M = assignment_problem(n, m, seed=n + m)
    reference, _ = _sinkhorn_torch(a.double(), b.double(), M.double(), 0.1, reg_m, 1e-10, 20000)
    plans, _ = sinkhorn_unbalanced_ti_batch([(a.to(device), b.to(device), M.to(device))], 0.1, reg_m, 1e-7, 20000)
    assert plans[0].device.type == device
    assert_plans_close(plans[0], reference.float())
    assert torch.equal(assign(plans[0].cpu()), assign(reference))


@pytest.mark.parametrize("device", DEVICES)
def test_sinkhorn_zero_demand_row_and_zero_supply_col(device: str):
    """Ensure that zero-demand rows (a_i == 0) and zero-supply columns (b_j == 0) converge cleanly to 0 rows/cols."""
    a, b, M = assignment_problem(300, 6, seed=21)
    a_z = a.clone()
    b_z = b.clone()
    a_z[10] = 0.0
    a_z[120] = 0.0
    b_z[2] = 0.0

    # Reference: solve the positive subproblem without the zero rows/cols
    row_keep = a_z > 0
    col_keep = b_z > 0
    ref_sub, _ = _sinkhorn_torch(
        a_z[row_keep].double(), b_z[col_keep].double(), M[row_keep][:, col_keep].double(), 0.1, (1.0, 1.0), 1e-10, 20000
    )
    ref_full, _ = _sinkhorn_torch(a_z.double(), b_z.double(), M.double(), 0.1, (1.0, 1.0), 1e-10, 20000)
    torch.testing.assert_close(ref_full[row_keep][:, col_keep], ref_sub, rtol=1e-7, atol=1e-9)
    assert (ref_full[~row_keep] == 0).all() and (ref_full[:, ~col_keep] == 0).all()

    plans, n_iter = sinkhorn_unbalanced_ti_batch(
        [(a_z.to(device), b_z.to(device), M.to(device))], 0.1, (1.0, 1.0), 1e-6, 20000
    )
    plan = plans[0].cpu()
    assert n_iter[0] > 0
    assert torch.isfinite(plan).all()
    assert (plan[~row_keep] == 0).all() and (plan[:, ~col_keep] == 0).all()
    assert_plans_close(plan[row_keep][:, col_keep], ref_sub.float())


@pytest.mark.parametrize("device", DEVICES)
def test_sinkhorn_translation_overflow_keeps_previous_iterate(device: str):
    """Ensure that translation t overflow is detected before overwriting v/u and leaves a finite plan."""
    # Large shift = rho_1 * rho_2 / ((rho_1 + rho_2) * reg) = 5000 causes t = (a_mass / b_mass)^shift to overflow/underflow
    a = torch.tensor([1.0, 1.0, 1.0, 1.0], device=device)
    b = torch.tensor([100.0, 1.0], device=device)
    M = torch.tensor([[0.1, 2.0], [0.2, 1.9], [0.3, 1.8], [0.4, 1.7]], device=device)

    ref_plan, _ = _sinkhorn_torch(a.cpu(), b.cpu(), M.cpu(), 0.01, (100.0, 100.0), 1e-6, 100)
    assert torch.isfinite(ref_plan).all()

    plans, _ = sinkhorn_unbalanced_ti_batch([(a, b, M)], 0.01, (100.0, 100.0), 1e-6, 100)
    assert torch.isfinite(plans[0]).all()


@pytest.mark.parametrize("device", DEVICES)
def test_sinkhorn_requires_grad_does_not_corrupt_autograd(device: str):
    """Ensure that passing tensors with requires_grad=True returns detached plans and leaves autograd intact."""
    a, b, M = assignment_problem(100, 4, seed=22, device=device)
    M.requires_grad_(True)
    y = M * 2.0
    plans, n_iter = sinkhorn_unbalanced_ti_batch([(a, b, M)], 0.1, (1.0, 1.0), 1e-3, 100)
    assert n_iter[0] > 0
    assert not plans[0].requires_grad
    y.sum().backward()
    assert M.grad is not None and torch.allclose(M.grad, torch.full_like(M, 2.0))


def test_sinkhorn_rejects_invalid_inputs():
    """Ensure that sinkhorn_unbalanced_ti_batch and the C++ op validate shapes, devices, and parameters."""
    a, b, M = assignment_problem(10, 3, seed=23)
    with pytest.raises(ValueError):
        sinkhorn_unbalanced_ti_batch([(a[:-1], b, M)], 0.1)
    with pytest.raises(ValueError):
        sinkhorn_unbalanced_ti_batch([(a, b[:-1], M)], 0.1)
    with pytest.raises(ValueError):
        sinkhorn_unbalanced_ti_batch([(a[:, None], b, M)], 0.1)
    with pytest.raises(ValueError):
        sinkhorn_unbalanced_ti_batch([(a, b, M)], 0.1, max_iter=-1)
    with pytest.raises(ValueError):
        sinkhorn_unbalanced_ti_batch([(a, b, M)], 0.0)

    # C++ op rejects non-CPU/CUDA (meta) tensors instead of segfaulting
    info = torch.tensor([[2, 2, 0, 0, 0, 0, 1, 0]], dtype=torch.int32)
    blocks = torch.tensor([[0, 0, 2]], dtype=torch.int32)
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.sinkhorn_unbalanced_ti(
            torch.empty(2, device="meta"),
            torch.empty(2, device="meta"),
            torch.empty(4, device="meta"),
            info,
            blocks,
            0.1,
            1.0,
            1.0,
            1e-3,
            10,
        )
    if torch.backends.mps.is_available():
        with pytest.raises(ValueError):
            sinkhorn_unbalanced_ti_batch([(a.to("mps"), b, M.to("mps"))], 0.1)
        with pytest.raises(RuntimeError):
            torch.ops.point_frustums.sinkhorn_unbalanced_ti(
                a.to("mps"), b.to("mps"), M.reshape(-1).to("mps"), info, blocks, 0.1, 1.0, 1.0, 1e-3, 10
            )
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            sinkhorn_unbalanced_ti_batch([(a.cuda(), b, M.cuda())], 0.1)
        with pytest.raises(RuntimeError):
            torch.ops.point_frustums.sinkhorn_unbalanced_ti(
                a.cuda(), b, M.reshape(-1).cuda(), info, blocks, 0.1, 1.0, 1.0, 1e-3, 10
            )
