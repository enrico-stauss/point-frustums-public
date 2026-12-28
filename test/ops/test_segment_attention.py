import itertools

import pytest
import torch

import point_frustums  # noqa: F401  # pylint: disable=unused-import  # loads the C++ extension
from point_frustums.ops.segment_attention import (
    NEIGHBORS_3X3,
    SegmentAttentionFunction,
    grid_neighbor_runs,
    segment_attention,
    segment_attention_reference,
    segment_ids_from_cu_seqlens,
    segment_softmax_pooling,
)

DEVICES = (
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
)
COUNTS = [1, 5, 40, 3, 130, 17, 2]
MASK32 = 0xFFFFFFFF


def _layout(counts=COUNTS):
    counts = torch.tensor(counts)
    return torch.nn.functional.pad(counts.cumsum(0), (1, 0)), int(counts.sum())


def _hash(x: torch.Tensor) -> torch.Tensor:
    """Port of segment_attention::Hash on int64 tensors (products wrap, only the lower 32 bits are kept)."""
    x = x & MASK32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & MASK32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & MASK32
    return x ^ (x >> 16)


def _dropout_scale(seed: int, h: torch.Tensor, i: torch.Tensor, j: torch.Tensor, p_drop: float) -> torch.Tensor:
    """Port of segment_attention::DropoutScale."""
    x = _hash(seed ^ _hash(h + 0x9E3779B9))
    x = _hash(x ^ i)
    x = _hash(x + j * 0x85EBCA6B)
    u = (x >> 8).double() / 16777216.0
    return torch.where(u < p_drop, 0.0, 1.0 / (1.0 - p_drop))


def _reference_with_dropout(q, k, v, cu_seqlens, p_drop, seed):
    out = []
    bounds = cu_seqlens.tolist()
    scale = q.shape[-1] ** -0.5
    for start, end in itertools.pairwise(bounds):
        q_s, k_s, v_s = (x[start:end].transpose(0, 1) for x in (q, k, v))  # [H, n, D]
        p = torch.softmax(q_s @ k_s.transpose(1, 2) * scale, dim=-1)
        index = torch.arange(start, end)
        h, i, j = torch.meshgrid(torch.arange(q.shape[1]), index, index, indexing="ij")
        out.append(((p * _dropout_scale(seed, h, i, j, p_drop)) @ v_s).transpose(0, 1))
    return torch.cat(out)


def _inputs(device, n, n_heads=2, head_dim=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(n, n_heads, head_dim, generator=generator).to(device).requires_grad_() for _ in range(3)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("head_dim", [4, 16, 64])
def test_matches_dense_reference(device, head_dim):
    cu_seqlens, n = _layout()
    q, k, v = _inputs(device, n, head_dim=head_dim)
    out = segment_attention(q, k, v, cu_seqlens)
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)

    q_ref, k_ref, v_ref = (x.detach().cpu().double().requires_grad_() for x in (q, k, v))
    ref = segment_attention_reference(q_ref, k_ref, v_ref, cu_seqlens)
    grads_ref = torch.autograd.grad(ref, (q_ref, k_ref, v_ref), grad_out.cpu().double())

    torch.testing.assert_close(out.detach().cpu().double(), ref, atol=1e-5, rtol=1e-5)
    for grad, grad_ref in zip(grads, grads_ref):
        torch.testing.assert_close(grad.cpu().double(), grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_dropout_is_reproduced_in_the_backward_pass(device):
    cu_seqlens, n = _layout()
    q, k, v = _inputs(device, n)
    p_drop, seed = 0.3, 1234
    segment_ids = segment_ids_from_cu_seqlens(cu_seqlens).to(device)
    out = SegmentAttentionFunction.apply(q, k, v, segment_ids, cu_seqlens.to(device), 0.25, p_drop, seed)
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)

    q_ref, k_ref, v_ref = (x.detach().cpu().double().requires_grad_() for x in (q, k, v))
    ref = _reference_with_dropout(q_ref, k_ref, v_ref, cu_seqlens, p_drop, seed)
    grads_ref = torch.autograd.grad(ref, (q_ref, k_ref, v_ref), grad_out.cpu().double())

    torch.testing.assert_close(out.detach().cpu().double(), ref, atol=1e-5, rtol=1e-5)
    for grad, grad_ref in zip(grads, grads_ref):
        torch.testing.assert_close(grad.cpu().double(), grad_ref, atol=1e-5, rtol=1e-5)


def test_dropout_rate():
    index = torch.arange(200)
    h, i, j = torch.meshgrid(torch.arange(2), index, index, indexing="ij")
    kept = _dropout_scale(42, h, i, j, 0.1) > 0
    assert abs(1 - kept.double().mean().item() - 0.1) < 0.005


@pytest.mark.parametrize("device", DEVICES)
def test_segment_softmax_pooling(device):
    cu_seqlens, n = _layout()
    segment_ids = segment_ids_from_cu_seqlens(cu_seqlens).to(device)
    _, k, v = _inputs(device, n, n_heads=1, head_dim=8)
    query = torch.randn(len(COUNTS), 1, 8, device=device)
    out = segment_softmax_pooling(query, k, v, segment_ids, n_segments=len(COUNTS))

    bounds = cu_seqlens.tolist()
    for s, (start, end) in enumerate(itertools.pairwise(bounds)):
        ref = torch.nn.functional.scaled_dot_product_attention(
            query[s][:, None], k[start:end].transpose(0, 1), v[start:end].transpose(0, 1)
        )  # [H, 1, D]
        torch.testing.assert_close(out[s], ref[:, 0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_heads_does_not_crash(device):
    """Ensure that N > 0 with H == 0 returns empty outputs and gradients without a zero-block launch crash."""
    cu_seqlens, n = _layout([3, 5])
    q = torch.randn(n, 0, 16, device=device, requires_grad=True)
    k = torch.randn(n, 0, 16, device=device, requires_grad=True)
    v = torch.randn(n, 0, 16, device=device, requires_grad=True)
    out = segment_attention(q, k, v, cu_seqlens.to(device))
    assert out.shape == (n, 0, 16)
    grads = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
    for g in grads:
        assert g.shape == (n, 0, 16)


@pytest.mark.parametrize("device", DEVICES)
def test_dropout_with_device_generator(device):
    """Ensure that segment_attention accepts a torch.Generator located on the target device (including CUDA)."""
    cu_seqlens, n = _layout([4, 6])
    q, k, v = _inputs(device, n, head_dim=8)
    gen_dev = device if device != "mps" else "mps"
    gen = torch.Generator(device=gen_dev).manual_seed(7)
    out = segment_attention(q, k, v, cu_seqlens.to(device), dropout_p=0.25, generator=gen)
    assert out.shape == q.shape and torch.isfinite(out).all()
    grads = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("device", DEVICES)
def test_once_differentiable_rejects_double_backward(device):
    """Ensure that SegmentAttentionFunction is marked once_differentiable and refuses second-order gradients."""
    cu_seqlens, n = _layout([4, 6])
    q, k, v = _inputs(device, n, head_dim=8)
    out = segment_attention(q, k, v, cu_seqlens.to(device))
    (dq,) = torch.autograd.grad(out.sum(), q, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(dq.sum(), q)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("req", [(True, False, False), (False, True, False), (False, False, True)])
def test_needs_input_grad_partial(device, req):
    """Ensure that backward computes only requested input gradients when some inputs do not require grad."""
    cu_seqlens, n = _layout([3, 7])
    q, k, v = (x.detach().requires_grad_(r) for x, r in zip(_inputs(device, n, head_dim=8), req))
    out = segment_attention(q, k, v, cu_seqlens.to(device))
    out.sum().backward()
    for t, r in zip((q, k, v), req):
        assert (t.grad is not None) == r
        if r:
            assert torch.isfinite(t.grad).all()


N_ROWS, N_COLUMNS = 5, 7
# The offsets of the neighbors and the number of runs per cell that they need
OFFSETS = {
    "3x3": (NEIGHBORS_3X3, 6),
    "1x3": ([(0, -1), (0, 0), (0, 1)], 2),
    "1x5": ([(0, 2), (0, 0), (0, -1), (0, 1), (0, -2)], 2),
    "whole row": ([(0, d) for d in range(-3, 4)], 2),
    "dilated": ([(0, -3), (0, -1), (0, 0), (0, 1), (0, 3)], 4),
    "cross": ([(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)], 4),
    "diagonal": ([(-2, 1), (0, 0), (2, -1)], 3),
    "wide diagonal": ([(-1, 4), (0, 0), (1, -4)], 3),  # Wider than the grid, but not within a row
    "lists": ([[0, -1], [0, 0], [0, 1]], 2),
}


def _grid_layout(seed=0, offsets=NEIGHBORS_3X3):
    """Points on a grid with empty cells, the last points at the seam: cu_seqlens, the runs, and the pairs [N, N]."""
    counts = torch.randint(0, 9, (N_ROWS * N_COLUMNS,), generator=torch.Generator().manual_seed(seed))
    counts[[0, 9, 10, N_COLUMNS + 6]] = torch.tensor([4, 0, 0, 5])  # Points on both sides of the seam, a gap within
    counts[2 * N_COLUMNS + 3] = 40
    i_unique = counts.nonzero()[:, 0]
    runs = grid_neighbor_runs(i_unique, counts[i_unique], n_columns=N_COLUMNS, n_rows=N_ROWS, offsets=offsets)
    cell = torch.repeat_interleave(torch.arange(len(counts)), counts)
    row, column = cell // N_COLUMNS, cell % N_COLUMNS
    d_row, d_column = row[None] - row[:, None], column[None] - column[:, None]
    pairs = torch.stack([(d_row == dr) & ((d_column - dc) % N_COLUMNS == 0) for dr, dc in offsets]).any(0)
    return torch.nn.functional.pad(counts[i_unique].cumsum(0), (1, 0)), runs, pairs


def assert_valid_runs(runs, cu_seqlens):
    """
    What the backward pass needs of a table of runs: ranges within the points, no point twice in the runs of a segment,
    and a symmetric relation. Returns which point attends to which [N, N].
    """
    n = int(cu_seqlens[-1])
    assert ((runs[..., 0] >= 0) & (runs[..., 0] <= runs[..., 1]) & (runs[..., 1] <= n)).all(), "invalid range"
    attended = torch.zeros((n, n), dtype=torch.int64)
    for i, segment in enumerate(segment_ids_from_cu_seqlens(cu_seqlens).tolist()):
        for begin, end in runs[segment].tolist():
            attended[i, begin:end] += 1
    assert (attended <= 1).all(), "overlapping runs"
    assert torch.equal(attended, attended.T), "asymmetric runs"
    return attended.bool()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("offsets, n_runs", OFFSETS.values(), ids=OFFSETS.keys())
def test_grid_neighbor_runs_cover_the_cells_around_each_cell_once(seed, offsets, n_runs):
    """Ensure that the runs of a cell hold the points at the offsets once each, across the seam and at the edges."""
    cu_seqlens, runs, pairs = _grid_layout(seed, offsets)
    assert torch.equal(assert_valid_runs(runs, cu_seqlens), pairs)
    assert runs.shape[1] == n_runs


@pytest.mark.parametrize(
    "offsets, message",
    [
        ([], "need the cell itself"),
        ([(0, -1), (0, 1)], "need the cell itself"),
        ([(0, 0), (0, 1)], r"symmetric: add \[\(0, -1\)\]"),
        ([(0, -1), (0, 0), (0, 0), (0, 1)], "must differ"),
        ([(0, -4), (0, 0), (0, 4)], "span 9 columns"),
    ],
)
def test_offsets_that_give_invalid_runs_are_refused(offsets, message):
    """Ensure that offsets without the cell itself or an opposite, and those that meet around the grid, are refused."""
    with pytest.raises(ValueError, match=message):
        _grid_layout(offsets=offsets)


@pytest.mark.parametrize(
    "runs, message",
    [
        ([[[0, 5]], [[2, 5]]], "asymmetric runs"),  # The first segment attends to the second one, but not back
        ([[[0, 2], [1, 5]], [[0, 5], [5, 5]]], "overlapping runs"),
        ([[[0, 6]], [[0, 6]]], "invalid range"),
    ],
)
def test_invalid_relations_are_found(runs, message):
    """Ensure that the check for tables of runs finds those that would give wrong gradients."""
    with pytest.raises(AssertionError, match=message):
        assert_valid_runs(torch.tensor(runs), torch.tensor([0, 2, 5]))


def test_grid_neighbor_runs_of_degenerate_grids():
    """Ensure that an empty grid gives no runs, a single row only itself, and too few columns are refused."""
    empty = torch.zeros(0, dtype=torch.int64)
    assert grid_neighbor_runs(empty, empty, n_columns=7, n_rows=5).shape == (0, 6, 2)
    runs = grid_neighbor_runs(torch.arange(3), torch.tensor([2, 1, 4]), n_columns=3, n_rows=1)
    assert torch.equal((runs[..., 1] - runs[..., 0]).sum(1), torch.tensor([7, 7, 7]))
    with pytest.raises(ValueError, match="closed grid has only 2"):
        grid_neighbor_runs(torch.arange(2), torch.tensor([2, 1]), n_columns=2, n_rows=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("head_dim", [4, 16, 64])
@pytest.mark.parametrize("p_drop", [0.0, 0.3])
@pytest.mark.parametrize("offsets", ["3x3", "1x5"])
def test_neighbor_runs_match_dense_reference(device, head_dim, p_drop, offsets):
    """Ensure that attention to the neighbor cells and all its gradients equal dense attention with a mask."""
    cu_seqlens, runs, pairs = _grid_layout(offsets=OFFSETS[offsets][0])
    n, scale, seed = len(pairs), 0.25, 1234
    q, k, v = _inputs(device, n, head_dim=head_dim)
    segment_ids = segment_ids_from_cu_seqlens(cu_seqlens).to(device)
    out = SegmentAttentionFunction.apply(
        q, k, v, segment_ids, cu_seqlens.to(device), scale, p_drop, seed, runs.to(device)
    )
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)

    q_ref, k_ref, v_ref = (x.detach().cpu().double().requires_grad_() for x in (q, k, v))
    scores = torch.einsum("ihd,jhd->hij", q_ref, k_ref) * scale
    p = torch.softmax(scores.masked_fill(~pairs, -torch.inf), dim=-1)
    if p_drop > 0:
        h, i, j = torch.meshgrid(torch.arange(q.shape[1]), torch.arange(n), torch.arange(n), indexing="ij")
        p = p * _dropout_scale(seed, h, i, j, p_drop)
    ref = torch.einsum("hij,jhd->ihd", p, v_ref)
    grads_ref = torch.autograd.grad(ref, (q_ref, k_ref, v_ref), grad_out.cpu().double())

    torch.testing.assert_close(out.detach().cpu().double(), ref, atol=1e-5, rtol=1e-5)
    for grad, grad_ref in zip(grads, grads_ref):
        torch.testing.assert_close(grad.cpu().double(), grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_runs_of_the_own_segment_equal_the_default(device):
    """Ensure that a table with only the own segment, padded with empty runs, gives the attention without a table."""
    cu_seqlens, n = _layout()
    own = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=1)
    empty = torch.zeros_like(own)
    results = []
    for runs in (None, torch.stack((empty, own, empty), dim=1)):
        q, k, v = _inputs(device, n)
        generator = torch.Generator().manual_seed(3)
        out = segment_attention(q, k, v, cu_seqlens, dropout_p=0.2, generator=generator, runs=runs)
        results.append((out, *torch.autograd.grad((out * v.detach()).sum(), (q, k, v))))
    for default, with_runs in zip(*results, strict=True):
        torch.testing.assert_close(default, with_runs, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_no_points_with_runs(device):
    """Ensure that an empty point cloud passes through with an empty table of runs."""
    q, k, v = _inputs(device, 0)
    runs = torch.zeros((0, 6, 2), dtype=torch.int64)
    out = segment_attention(q, k, v, torch.zeros(1, dtype=torch.int64), runs=runs)
    assert out.shape == (0, 2, 16)
    assert all(g.shape == (0, 2, 16) for g in torch.autograd.grad(out.sum(), (q, k, v)))


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_runs_are_refused(device):
    """Ensure that a table of runs for another number of segments, or of another shape or type, is refused."""
    cu_seqlens, n = _layout([3, 4])
    q, k, v = (x.detach() for x in _inputs(device, n))
    segment_ids = segment_ids_from_cu_seqlens(cu_seqlens).to(device)
    for bad in (torch.zeros((3, 1, 2)).long(), torch.zeros((2, 2)).long(), torch.zeros((2, 1, 3)).long(),
                torch.zeros((2, 1, 2))):  # fmt: skip
        with pytest.raises((RuntimeError, ValueError), match="runs must be"):
            SegmentAttentionFunction.apply(q, k, v, segment_ids, cu_seqlens.to(device), 0.25, 0.0, 0, bad.to(device))


def test_segment_attention_csrc_rejects_invalid_inputs():
    """Ensure that the C++ extension validates devices, cu_seqlens, dropout_p, and backward tensor shapes/dtypes."""
    cu, n = _layout([3, 4])
    sids = segment_ids_from_cu_seqlens(cu, n)
    q = torch.randn(n, 2, 8)
    k, v = torch.randn_like(q), torch.randn_like(q)
    out, lse = torch.ops.point_frustums.segment_attention_forward(q, k, v, sids, cu, 0.25, 0.0, 0)

    # Invalid dropout_p
    for bad_p in (-0.1, 1.0, 1.5):
        with pytest.raises(RuntimeError):
            torch.ops.point_frustums.segment_attention_forward(q, k, v, sids, cu, 0.25, bad_p, 0)

    # Invalid cu_seqlens (2D or empty)
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_forward(q, k, v, sids, cu[None], 0.25, 0.0, 0)
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_forward(
            q, k, v, sids, torch.empty(0, dtype=torch.int64), 0.25, 0.0, 0
        )

    # Non-CPU device in CPU fallback (meta / mps)
    meta_q = torch.empty((n, 2, 8), device="meta")
    meta_sids = torch.empty((n,), dtype=torch.int64, device="meta")
    meta_cu = torch.empty((3,), dtype=torch.int64, device="meta")
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_forward(meta_q, meta_q, meta_q, meta_sids, meta_cu, 0.25, 0.0, 0)

    # Invalid backward grad_out / out / lse shapes and dtypes
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_backward(out.double(), q, k, v, out, lse, sids, cu, 0.25, 0.0, 0)
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_backward(out, q, k, v, out, lse[:, :1], sids, cu, 0.25, 0.0, 0)
    with pytest.raises(RuntimeError):
        torch.ops.point_frustums.segment_attention_backward(out[:1], q, k, v, out, lse, sids, cu, 0.25, 0.0, 0)

    if torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            torch.ops.point_frustums.segment_attention_forward(
                q.cuda(), k, v.cuda(), sids.cuda(), cu.cuda(), 0.25, 0.0, 0
            )
        with pytest.raises(RuntimeError):
            torch.ops.point_frustums.segment_attention_backward(
                out, q.cuda(), k.cuda(), v.cuda(), out.cuda(), lse.cuda(), sids.cuda(), cu.cuda(), 0.25, 0.0, 0
            )
