"""
Exact attention within segments of a packed sequence (block-diagonal attention), e.g. the points within a frustum, or
from the points of each segment to a list of runs (ranges of points), e.g. a frustum and its neighbors on the grid.

Equivalent to the xFormers memory_efficient_attention with a BlockDiagonalMask or flash attention "varlen", but
available on CPU, CUDA and MPS from one shared implementation (csrc/segment_attention/segment_attention_utils.h). The
attention matrix is never stored, the memory is linear in the number of points regardless of the segment sizes.
"""

import itertools
import math

import torch

from point_frustums.ops import metal


def _forward(q, k, v, segment_ids, cu_seqlens, scale, dropout_p, seed, runs):
    if any(t.device.type == "mps" for t in (q, k, v, segment_ids, cu_seqlens)):
        return metal.segment_attention_forward(q, k, v, segment_ids, cu_seqlens, scale, dropout_p, seed, runs)
    return torch.ops.point_frustums.segment_attention_forward(
        q, k, v, segment_ids, cu_seqlens, scale, dropout_p, seed, runs
    )


def _backward(grad_out, q, k, v, out, lse, segment_ids, cu_seqlens, scale, dropout_p, seed, runs):
    if any(t.device.type == "mps" for t in (grad_out, q, k, v, out, lse, segment_ids, cu_seqlens)):
        return metal.segment_attention_backward(
            grad_out, q, k, v, out, lse, segment_ids, cu_seqlens, scale, dropout_p, seed, runs
        )
    return torch.ops.point_frustums.segment_attention_backward(
        grad_out, q, k, v, out, lse, segment_ids, cu_seqlens, scale, dropout_p, seed, runs
    )


class SegmentAttentionFunction(torch.autograd.Function):  # pylint: disable=abstract-method
    @staticmethod
    def forward(ctx, q, k, v, segment_ids, cu_seqlens, scale, dropout_p, seed, runs=None):  # pylint: disable=arguments-differ
        out, lse = _forward(q, k, v, segment_ids, cu_seqlens, scale, dropout_p, seed, runs)
        ctx.save_for_backward(q, k, v, out, lse, segment_ids, cu_seqlens, runs)
        ctx.hyper = (scale, dropout_p, seed)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):  # pylint: disable=arguments-differ
        q, k, v, out, lse, segment_ids, cu_seqlens, runs = ctx.saved_tensors
        grad_q, grad_k, grad_v = _backward(
            grad_out.contiguous(), q, k, v, out, lse, segment_ids, cu_seqlens, *ctx.hyper, runs
        )
        return (
            grad_q if ctx.needs_input_grad[0] else None,
            grad_k if ctx.needs_input_grad[1] else None,
            grad_v if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def segment_ids_from_cu_seqlens(cu_seqlens: torch.Tensor, n_points: int | None = None) -> torch.Tensor:
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    return torch.repeat_interleave(torch.arange(len(counts), device=cu_seqlens.device), counts, output_size=n_points)


def grid_neighbor_runs(i_unique: torch.Tensor, counts: torch.Tensor, n_columns: int, n_rows: int) -> torch.Tensor:
    """
    The runs for the attention from each nonempty cell of a grid to the points of the 3x3 cells around it. The grid is
    closed along the columns (the last one neighbors the first one, as in azimuth), and ends at the first and last row.
    The points are sorted by cell in row-major order, so the three cells of a row are one run, or two at the seam.
    :param i_unique: The indices of the nonempty cells, column + row * n_columns, ascending [S]
    :param counts: The number of points of each nonempty cell [S]
    :param n_columns: At least 3, else a cell would be its own neighbor
    :param n_rows:
    :return: The ranges [begin, end) of points, empty ones where there is no neighbor [S, 6, 2]
    """
    if n_columns < 3:
        raise ValueError(f"The neighbors on a closed grid need at least 3 columns, got {n_columns}.")
    cell_counts = counts.new_zeros(n_rows * n_columns).index_add(0, i_unique, counts)
    # The start of each cell among the points; the end is the start of the next one
    start = torch.nn.functional.pad(torch.cumsum(cell_counts, dim=0), (1, 0))
    row, column = torch.div(i_unique, n_columns, rounding_mode="floor"), torch.remainder(i_unique, n_columns)
    at_seam = (column == 0) | (column == n_columns - 1)
    first, last = (column - 1).clamp(min=0), (column + 1).clamp(max=n_columns - 1)
    across = torch.where(column == 0, n_columns - 1, 0)
    runs = []
    for offset in (0, -1, 1):
        exists = (row + offset >= 0) & (row + offset < n_rows)
        row_start = (row + offset).clamp(0, n_rows - 1) * n_columns
        for begin, end, valid in (
            (start[row_start + first], start[row_start + last + 1], exists),
            (start[row_start + across], start[row_start + across + 1], exists & at_seam),
        ):
            runs.append(torch.stack((begin, torch.where(valid, end, begin)), dim=1))
    return torch.stack(runs, dim=1)


def segment_attention(  # pylint: disable=too-many-arguments
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
    scale: float | None = None,
    dropout_p: float = 0.0,
    generator: torch.Generator | None = None,
    runs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Every point attends to all points of its segment, or with runs to all points of the runs of its segment.
    :param q: [N, H, D], sorted by segment
    :param k: [N, H, D]
    :param v: [N, H, D]
    :param cu_seqlens: The start of every segment followed by N [S + 1]
    :param segment_ids: The segment of every point [N], derived from cu_seqlens if not provided
    :param scale: Defaults to 1 / sqrt(D)
    :param dropout_p: Dropout on the attention probabilities
    :param generator: Used to draw the seed of the dropout mask
    :param runs: The ranges [begin, end) of points that the points of each segment attend to [S, R, 2], e.g. from
        grid_neighbor_runs. The runs of a segment must not overlap, and the relation must be symmetric (if a segment
        attends to another one, then also the other way round), else the gradients are wrong. This is not checked here, as
        it would cost time in every layer: test a new source of runs with assert_valid_runs of
        test/ops/test_segment_attention.py.
    :return: [N, H, D]
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    cu_seqlens = cu_seqlens.to(device=q.device, dtype=torch.int64).contiguous()
    if segment_ids is None:
        segment_ids = segment_ids_from_cu_seqlens(cu_seqlens, q.shape[0])
    segment_ids = segment_ids.to(device=q.device, dtype=torch.int64).contiguous()
    seed = 0
    if dropout_p > 0.0:
        gen_device = generator.device if generator is not None else "cpu"
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=gen_device).item())
    dtype = q.dtype
    q, k, v = (x.float().contiguous() for x in (q, k, v))
    if runs is not None:
        runs = runs.to(device=q.device, dtype=torch.int64).contiguous()
    out = SegmentAttentionFunction.apply(q, k, v, segment_ids, cu_seqlens, float(scale), float(dropout_p), seed, runs)
    return out.to(dtype)


def segment_attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, scale: float | None = None
) -> torch.Tensor:
    """Dense reference implementation (one SDPA call per segment), only meant for testing."""
    out = []
    bounds = cu_seqlens.tolist()
    for start, end in itertools.pairwise(bounds):
        # [n, H, D] -> [H, n, D]
        q_s, k_s, v_s = (x[start:end].transpose(0, 1) for x in (q, k, v))
        out.append(torch.nn.functional.scaled_dot_product_attention(q_s, k_s, v_s, scale=scale).transpose(0, 1))
    return torch.cat(out, dim=0)


def segment_softmax_pooling(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segment_ids: torch.Tensor,
    n_segments: int,
    scale: float | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    logit_bias: torch.Tensor | None = None,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Attention of one or more queries per segment to the points of the segment (cross attention), exact and with linear
    memory from scatter operations, so no kernel is required.
    :param query: [S, H, D]
    :param k: [N, H, D]
    :param v: [N, H, D]
    :param segment_ids: [N]
    :param n_segments: S
    :param scale: Defaults to 1 / sqrt(D)
    :param logit_bias: Optional additive bias on the attention logits [N, H]
    :param return_weights: Also return the pre-dropout normalized attention weights [N, H]
    :return: [S, H, D], or ([S, H, D], [N, H]) when return_weights=True
    """
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    # [N, H]
    scores = (query[segment_ids] * k).sum(-1) * scale
    if logit_bias is not None:
        scores = scores + logit_bias
    index = segment_ids[:, None].expand_as(scores)
    maximum = scores.new_full((n_segments, scores.shape[1]), -torch.inf)
    maximum = maximum.scatter_reduce(0, index, scores, reduce="amax", include_self=True).detach()
    weights = torch.exp(scores - maximum[segment_ids])
    normalizer = weights.new_zeros((n_segments, scores.shape[1])).index_add(0, segment_ids, weights)
    weights = weights / normalizer[segment_ids]
    dropped = torch.nn.functional.dropout(weights, p=dropout_p, training=training)
    pooled = query.new_zeros(query.shape).index_add(0, segment_ids, dropped[..., None] * v)
    if return_weights:
        return pooled, weights
    return pooled
