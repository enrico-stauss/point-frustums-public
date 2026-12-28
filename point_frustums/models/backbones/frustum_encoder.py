import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import cached_property
from typing import Literal

import torch
import torch.utils.checkpoint
from torch import nn

from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigRotaryAxis,
    ConfigTransformerFrustumEncoder,
    ConfigVectorize,
)
from point_frustums.ops.segment_attention import (
    NEIGHBORS_3X3,
    check_grid_offsets,
    grid_neighbor_runs,
    segment_attention,
    segment_softmax_pooling,
)


def symmetrize_max(  # pylint: disable=too-many-arguments
    pc: torch.Tensor,
    n_frustums: int,
    i_frustum: torch.Tensor,
    i_unique: torch.Tensor,
    i_inv: torch.Tensor,
    counts_padded: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute the max via the torch.scatter_reduce OP.
    :param pc:
    :param n_frustums:
    :param i_frustum:
    :param i_inv:
    :param counts_padded:
    :param context:
    :return:
    """
    n_points, n_channels = pc.shape
    # Prepare the output tensor and the index tensor for the scatter op
    i_frustum = i_frustum[:, None].expand(n_points, n_channels)
    # The maximum over the points of each frustum only (include_self=False): the zeros of the output tensor would
    # otherwise enter the maximum and clip all negative maxima to zero. Empty frustums receive no point and keep zero.
    frustum_max = pc.new_zeros((n_frustums, n_channels))
    frustum_max = torch.scatter_reduce(
        input=frustum_max, dim=0, index=i_frustum, reduce="amax", src=pc, include_self=False
    )
    return frustum_max, context


def symmetrize_mean(  # pylint: disable=too-many-arguments
    pc: torch.Tensor,
    n_frustums: int,
    i_frustum: torch.Tensor,
    i_unique: torch.Tensor,
    i_inv: torch.Tensor,
    counts_padded: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute the mean via the torch.index_add OP as method to compute the frustum-wise sum.
    :param pc:
    :param n_frustums:
    :param i_frustum:
    :param i_inv:
    :param counts_padded:
    :param context:
    :return:
    """

    if "mean" in context:
        return context["mean"], context

    n_channels = pc.shape[1]
    # index_add instead of scatter_add: on MPS, scatter_add with sorted (hence clustered) indices is >10x slower
    mean = pc.new_zeros((n_frustums, n_channels)).index_add(0, i_frustum, pc)

    # Empty frustums have a sum of zero; dividing by the clamped count avoids boolean indexing (a device sync)
    mean = mean.div(counts_padded.clamp(min=1)[:, None])

    context["mean"] = mean
    return mean, context


def symmetrize_std(  # pylint: disable=too-many-arguments
    pc: torch.Tensor,
    n_frustums: int,
    i_frustum: torch.Tensor,
    i_unique: torch.Tensor,
    i_inv: torch.Tensor,
    counts_padded: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute the std via the torch.index_add OP as method to compute the frustum-wise sum.
    :param pc:
    :param n_frustums:
    :param i_frustum:
    :param i_inv:
    :param counts_padded:
    :param context:
    :return:
    """
    if "std" in context:
        return context["std"], context

    if "mean" not in context:
        _, context = symmetrize_mean(
            pc=pc,
            n_frustums=n_frustums,
            i_frustum=i_frustum,
            i_unique=i_unique,
            i_inv=i_inv,
            counts_padded=counts_padded,
            context=context,
        )
    mean = context["mean"]
    n_channels = pc.shape[1]

    pc = pc.sub(mean[i_frustum, :])
    pc = pc.square()

    variance = pc.new_zeros((n_frustums, n_channels)).index_add(0, i_frustum, pc)
    variance = variance.div(counts_padded.clamp(min=1)[:, None])
    # The square root is only differentiable for a positive variance, a zero variance gets a zero gradient
    positive = variance > 0
    std = torch.where(positive, torch.sqrt(torch.where(positive, variance, torch.ones_like(variance))), 0.0)

    context["std"] = std
    return std, context


def symmetrize_skew(  # pylint: disable=too-many-arguments
    pc: torch.Tensor,
    n_frustums: int,
    i_frustum: torch.Tensor,
    i_unique: torch.Tensor,
    i_inv: torch.Tensor,
    counts_padded: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    The skewness (standardized third central moment) per frustum and channel: m3 / (var + eps)^1.5. The eps keeps it
    bounded for (nearly) constant channels, where it tends to zero; frustums with one or two points have zero skewness.
    :return:
    """
    if "skew" in context:
        return context["skew"], context
    if "std" not in context:
        _, context = symmetrize_std(
            pc=pc,
            n_frustums=n_frustums,
            i_frustum=i_frustum,
            i_unique=i_unique,
            i_inv=i_inv,
            counts_padded=counts_padded,
            context=context,
        )
    mean, std = context["mean"], context["std"]
    n_channels = pc.shape[1]
    centered = pc.sub(mean[i_frustum, :])
    m3 = pc.new_zeros((n_frustums, n_channels)).index_add(0, i_frustum, centered * centered * centered)
    m3 = m3.div(counts_padded.clamp(min=1)[:, None])
    skew = m3 / (std.square() + 1e-3).pow(1.5)
    context["skew"] = skew
    return skew, context


SYMMETRIC_FUNCTIONS = {
    "max": symmetrize_max,
    "mean": symmetrize_mean,
    "std": symmetrize_std,
    "skew": symmetrize_skew,
}


# TEMPORARY: see map/temporary.md (the transformer moves to its own file)
class TransformerFrustumEncoder(nn.Module):  # pylint: disable=too-many-instance-attributes
    class FeedForward(nn.Module):
        def __init__(self, n_channels, expansion_factor: int = 4, dropout: float = 0.1):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(n_channels, expansion_factor * n_channels),
                nn.GELU(),
                nn.Linear(expansion_factor * n_channels, n_channels),
            )
            self.norm = nn.LayerNorm(n_channels)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x) -> torch.Tensor:
            # Pre-LN residual block: the dropout applies to the residual branch only, the identity path stays intact
            return x + self.dropout(self.network(self.norm(x)))

    def __init__(  # pylint: disable=too-many-arguments
        self,
        n_splits_azi: int,
        n_splits_pol: int,
        n_channels_in: int,
        n_channels_embedding: int,
        n_channels_projection: int,
        n_heads: int = 1,
        n_encoders: int = 1,
        max_points_per_frustum: int | None = None,
        forward_expansion: int = 4,
        dropout: float = 0.1,
        checkpointing: bool = False,
        zero_init_residual: bool = True,
        qk_norm: bool = True,
        pooling: Sequence[Literal["max", "mean", "std", "skew"]] | None = None,
        rope: Sequence[Mapping] | None = None,
        n_queries: int = 1,
        attention_scope: Sequence[Literal["frustum", "neighbors"]] | None = None,
        rope_neighbors: Sequence[Mapping] | None = None,
        neighbor_offsets: Sequence[tuple[int, int]] | None = None,
    ):
        """
        Enrich points with information from the local context by applying a sequence of n encoder blocks. The
        semantically richer pointcloud is then projected to the output space and reduced to a pseudo-image by applying
        cross attention with a learnable query/decoder parameter.

        Attention is restricted to the points within a frustum (block-diagonal attention), or in the blocks with the
        scope "neighbors" to those of the frustum and of its neighbors on the grid. It is evaluated exactly on the
        packed points, without padding and without storing the attention matrix (point_frustums.ops.segment_attention, a kernel for
        CPU, CUDA and MPS), so the memory is linear in the number of points regardless of how unevenly they are
        distributed over the frustums. The cross attention of the row queries reduces each frustum with a segment
        softmax.
        Optionally, at most max_points_per_frustum points per frustum enter the encoder: a random subset during
        training, an evenly spaced one otherwise.
        :param n_splits_azi:
        :param n_splits_pol:
        :param n_channels_in:
        :param n_channels_embedding:
        :param n_channels_projection:
        :param n_heads:
        :param n_encoders:
        :param max_points_per_frustum:
        :param forward_expansion:
        :param dropout:
        :param checkpointing: Recompute the activations of the encoder blocks in the backward pass instead of storing
            them; these dominate the memory (several per point and channel) while being cheap to evaluate.
        :param zero_init_residual: Initialize the last layer of each residual branch (the output projection of the
            self attention and the second layer of the feed forward networks) with zeros, so that each block starts as
            the identity and the encoder initially passes the embedded points through; the attention is phased in as
            it learns to contribute.
        :param qk_norm: Apply a LayerNorm to the queries and keys (per head) before the dot product, in the self and in
            the cross attention. This bounds the attention logits, which otherwise can grow with the weights and
            saturate the softmax, especially at high learning rates.
        :param pooling: Reduce the enriched points of each frustum by these symmetric functions (scatter reductions over
            the packed points, after a projection to n_channels_projection) instead of the cross attention of the row
            queries; the output then has n_channels_projection channels per function.
        :param rope: The axes of the rotary position encoding of the self attention ({"axis", "wavelengths", ...}, see
            ConfigRotaryAxis), None for none. Per head, the first 2 P channels of the queries and keys (P: the number
            of wavelengths of all axes) are rotated pairwise by the angle 2 pi p / wavelength, p the position of the
            point along the axis of the pair; the logit of two points then depends on the differences of their
            positions only. The positions are passed to forward(); only the self attention is rotated (the row queries
            of the cross attention have no position).
        :param n_queries: The learnable queries per row of the cross attention, each gives n_channels_projection
            channels. With more than one, each has a learnable depth preference (a bias on the logits, linear in the
            distance to the closest point of the frustum), so that they can keep surfaces at different depths apart.
        :param attention_scope: Per encoder block, whether the points attend to their own frustum ("frustum") or also to
            the neighbors around it on the grid, which is closed in azimuth ("neighbors"); None for the own frustum
            everywhere. The reduction always reads the own frustum only, so that its features stay local.
        :param rope_neighbors: The axes of the rotary position encoding of the "neighbors" blocks (as rope). The
            positions of points of different frustums are compared, so the axes must not depend on the frustum. Two
            points that are a wavelength apart look the same: along each angle, one wavelength must span at least
            2 (k + 1) frustums to tell neighbors up to k frustums away apart; one frustum only gives the position within.
        :param neighbor_offsets: The (row, column) offsets on the grid of the frustums that the points of the
            "neighbors" blocks attend to: the own one (0, 0), and with each offset its opposite. None for 3x3 frustums.
        """
        super().__init__()

        self.checkpointing = checkpointing
        self.n_splits_azi = n_splits_azi
        self.n_splits_pol = n_splits_pol
        self.n_splits = n_splits_azi * n_splits_pol

        self.n_channels_in = n_channels_in
        self.n_channels_embedding = n_channels_embedding
        self.n_channels_projection = n_channels_projection

        self.n_heads = n_heads
        self.n_encoders = n_encoders
        self.max_points_per_frustum = max_points_per_frustum
        self.forward_expansion = forward_expansion
        self.dropout = dropout
        assert n_queries >= 1, f"n_queries must be >= 1, got {n_queries}."
        assert not pooling or n_queries == 1, (
            f"n_queries: {n_queries} has no effect with pooling: {list(pooling)}; unset one of them."
        )
        self.n_queries = n_queries

        assert self.n_channels_embedding % self.n_heads == 0, "Embedding dimension not divisible by `n_heads`."
        self.n_channels_per_head = self.n_channels_embedding // self.n_heads
        assert self.n_channels_per_head in (4, 8, 16, 32, 64), "The channels per head must be one of 4, 8, 16, 32, 64."

        self.attention_scope = ["frustum"] * self.n_encoders if attention_scope is None else list(attention_scope)
        assert neighbor_offsets is None or "neighbors" in self.attention_scope, (
            "neighbor_offsets has no effect without a 'neighbors' block in attention_scope."
        )
        neighbor_offsets = NEIGHBORS_3X3 if neighbor_offsets is None else neighbor_offsets
        self.neighbor_offsets = [(row, column) for row, column in neighbor_offsets]
        self._check_attention_scope(rope, rope_neighbors)

        # Rotary position encoding: the frequency and the axis of each rotation pair
        self.rope_axes = [axis["axis"] for axis in rope or []]
        self.rope_neighbors_axes = [axis["axis"] for axis in rope_neighbors or []]
        for name, axes in (("rope", rope or []), ("rope_neighbors", rope_neighbors or [])):
            frequencies = [2 * math.pi / w for axis in axes for w in axis["wavelengths"]]
            axis_index = [i for i, axis in enumerate(axes) for _ in axis["wavelengths"]]
            assert 2 * len(frequencies) <= self.n_channels_per_head, (
                f"{name} needs {2 * len(frequencies)} channels per head, there are {self.n_channels_per_head}."
            )
            self.register_buffer(f"{name}_frequency", torch.tensor(frequencies, dtype=torch.float32), persistent=False)
            self.register_buffer(f"{name}_axis", torch.tensor(axis_index, dtype=torch.long), persistent=False)

        self.fc_pre = None
        if self.n_channels_in != self.n_channels_embedding:
            self.fc_pre = nn.Linear(self.n_channels_in, self.n_channels_embedding)

        self.qkv_self_attention = nn.ModuleList()
        self.out_self_attention = nn.ModuleList()
        self.ffn_self_attention = nn.ModuleList()
        self.norm_self_attention = nn.ModuleList()
        self.q_norm_self_attention = nn.ModuleList()
        self.k_norm_self_attention = nn.ModuleList()
        for _ in range(self.n_encoders):
            self.qkv_self_attention.append(nn.Linear(self.n_channels_embedding, 3 * self.n_channels_embedding))
            self.out_self_attention.append(nn.Linear(self.n_channels_embedding, self.n_channels_embedding))
            self.ffn_self_attention.append(
                self.FeedForward(self.n_channels_embedding, expansion_factor=forward_expansion, dropout=dropout)
            )
            self.norm_self_attention.append(nn.LayerNorm(self.n_channels_embedding))
            self.q_norm_self_attention.append(nn.LayerNorm(self.n_channels_per_head) if qk_norm else nn.Identity())
            self.k_norm_self_attention.append(nn.LayerNorm(self.n_channels_per_head) if qk_norm else nn.Identity())

        # The depth preference of the row queries, only with more than one of them
        self.query_depth_scale = None
        self.pooling = list(pooling) if pooling else None
        if self.pooling is not None:
            for function in self.pooling:
                assert function in SYMMETRIC_FUNCTIONS, (
                    f"Invalid pooling {function}, choose from {[*SYMMETRIC_FUNCTIONS]}."
                )
            self.norm_pooling = nn.LayerNorm(self.n_channels_embedding)
            self.projection_pooling = nn.Linear(self.n_channels_embedding, self.n_channels_projection)
        else:
            self.norm_cross_attention = nn.LayerNorm(self.n_channels_embedding)
            self.kv_cross_attention = nn.Linear(
                self.n_channels_embedding, 2 * self.n_queries * self.n_channels_projection
            )
            self.q_norm_cross_attention = nn.LayerNorm(self.n_channels_projection) if qk_norm else nn.Identity()
            self.k_norm_cross_attention = nn.LayerNorm(self.n_channels_projection) if qk_norm else nn.Identity()
            # One or more learnable queries per row of the featuremap (azimuth invariant)
            decoder_shape = (
                (self.n_splits_pol, self.n_channels_projection)
                if self.n_queries == 1
                else (self.n_splits_pol, self.n_queries, self.n_channels_projection)
            )
            self.decoder = nn.Parameter(torch.empty(decoder_shape))
            nn.init.normal_(self.decoder, std=0.02)
            if self.n_queries > 1:
                # Learnable depth preference per query (breaks symmetry: query 0 prefers near, last prefers far)
                self.query_depth_scale = nn.Parameter(torch.linspace(-0.5, 0.5, self.n_queries))
            self.ffn_cross_attention = self.FeedForward(
                self.n_queries * self.n_channels_projection,
                expansion_factor=forward_expansion,
                dropout=dropout,
            )

        if zero_init_residual:
            residual_outputs = [
                *self.out_self_attention,
                *(ffn.network[-1] for ffn in self.ffn_self_attention),
                *([self.ffn_cross_attention.network[-1]] if self.pooling is None else []),
            ]
            for layer in residual_outputs:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _check_attention_scope(self, rope: Sequence[Mapping] | None, rope_neighbors: Sequence[Mapping] | None) -> None:
        assert len(self.attention_scope) == self.n_encoders and {*self.attention_scope} <= {"frustum", "neighbors"}, (
            f"attention_scope must name 'frustum' or 'neighbors' for each of the {self.n_encoders} encoder blocks, got "
            f"{self.attention_scope}."
        )
        assert not rope or "frustum" in self.attention_scope, (
            "rope has no effect without a 'frustum' block in attention_scope: unset it (the 'neighbors' blocks use "
            "rope_neighbors)."
        )
        if "neighbors" not in self.attention_scope:
            assert not rope_neighbors, "rope_neighbors has no effect without a 'neighbors' block in attention_scope."
            return
        check_grid_offsets(self.neighbor_offsets, n_columns=self.n_splits_azi)
        assert rope_neighbors or not rope, (
            "With rope, the 'neighbors' blocks need their own axes: set rope_neighbors (e.g. azimuthal, polar, radial)."
        )
        for axis in rope_neighbors or []:
            assert axis["axis"] not in ("longitudinal", "lateral"), (
                f"rope_neighbors cannot use {axis['axis']}, which is relative to the frustum of the point: use an input "
                f"channel (e.g. azimuthal, polar, radial)."
            )
            for wavelength in axis["wavelengths"] if axis["axis"] == "azimuthal" else ():
                # Else the encoding jumps at the seam; the tolerance is a phase of 0.001 rad there
                n_waves = 2 * math.pi / wavelength
                assert abs(n_waves - round(n_waves)) < 1.6e-4, (
                    f"The azimuthal wavelength {wavelength} of rope_neighbors does not divide the full circle: use "
                    f"{2 * math.pi / max(round(n_waves), 1):.10f} (2 pi / {max(round(n_waves), 1)})."
                )

    def _pool(
        self,
        x: torch.Tensor,
        segment_ids: torch.Tensor,
        i_unique: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reduce the enriched points of each nonempty frustum by the configured symmetric functions.
        :param x: The enriched points, sorted by frustum [N, E]
        :param segment_ids: The index of the nonempty frustum of each point [N]
        :param i_unique: The indices of the nonempty frustums [I]
        :param counts: The number of points per nonempty frustum [I]
        :return: The featuremap [M, L * n_functions]
        """
        x = self.projection_pooling(self.norm_pooling(x))
        n_frustums = counts.shape[0]
        pooled, context = [], {}
        for function in self.pooling:
            # The reductions run over the nonempty frustums only (the counts are those of the nonempty frustums)
            result, context = SYMMETRIC_FUNCTIONS[function](
                pc=x,
                n_frustums=n_frustums,
                i_frustum=segment_ids,
                i_unique=i_unique,
                i_inv=segment_ids,
                counts_padded=counts,
                context=context,
            )
            pooled.append(result)
        feats = x.new_zeros((self.n_splits, self.n_channels_projection * len(self.pooling)))
        feats[i_unique, :] = torch.cat(pooled, dim=1)
        return feats

    def _rotation(
        self, scope: Literal["frustum", "neighbors"], positions: torch.Tensor | None, reference: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        The cosine and sine of the rotation angle of each point and rotation pair [N, 1, P], None without rope.
        :param scope: The scope of the encoder blocks, selects the axes
        :param positions: The positions along these axes [N, A]
        :param reference: The index of a point per point, which its position is taken relative to [N]. The same one for
            all points that attend to each other leaves the logits unchanged (they depend on the differences only), but
            keeps the angles small and precise in float32. Across frustums there is no such point, hence None: angular
            wavelengths of a frustum width give up to ~1500 rad, where float32 is still precise to ~0.0003 rad.
        """
        axes, frequency, axis = (
            (self.rope_axes, self.rope_frequency, self.rope_axis)
            if scope == "frustum"
            else (self.rope_neighbors_axes, self.rope_neighbors_frequency, self.rope_neighbors_axis)
        )
        if not axes:
            return None
        assert positions is not None and positions.shape[1] == len(axes), (
            f"The rotary encoding needs the positions along {axes}."
        )
        if reference is not None:
            positions = positions - positions[reference]
        angle = positions[:, axis].float() * frequency
        return torch.cos(angle)[:, None, :], torch.sin(angle)[:, None, :]

    def _select_points(self, i_inv: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """
        Select at most max_points_per_frustum points per frustum.
        :param i_inv: The index of the (nonempty) frustum of each point, the points are sorted by frustum [N]
        :param counts: The number of points per nonempty frustum [I]
        :return: The indices of the selected points, still sorted by frustum [S]
        """
        n_points, n_max = i_inv.shape[0], self.max_points_per_frustum
        # The position of each point within its frustum
        position = torch.arange(n_points, device=i_inv.device) - (torch.cumsum(counts, dim=0) - counts)[i_inv]
        if self.training:
            # Shuffle the points within their frustum: pack the frustum index and a 31-bit random tie-breaker into an
            # int64 sort key so adjacent frustums never collide (float32 rounds up into the next frustum and MPS lacks
            # float64). The points stay grouped by frustum; the first max_points_per_frustum of each are selected.
            rand = torch.randint(0, 1 << 31, (n_points,), device=i_inv.device, dtype=torch.int64)
            point_index = torch.sort((i_inv.to(torch.int64) << 31) | rand).indices
            return point_index[position < n_max]
        # Evenly spaced subset: every stride-th point of a frustum
        stride = (counts.float() / n_max).clamp(min=1.0)[i_inv]
        selected = (torch.remainder(position.float(), stride) < 1.0) & (position.float() < stride * n_max)
        return torch.nonzero(selected).squeeze(-1)

    def _encoder_block(  # pylint: disable=too-many-arguments
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        segment_ids: torch.Tensor,
        i_encoder: int,
        dropout_p: float,
        rotation: tuple[torch.Tensor, torch.Tensor] | None = None,
        runs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_points = x.shape[0]
        qkv, out = self.qkv_self_attention[i_encoder], self.out_self_attention[i_encoder]
        # [N, 3E] -> 3 x [N, H, D]
        q, k, v = (
            qkv(self.norm_self_attention[i_encoder](x))
            .reshape(n_points, 3, self.n_heads, self.n_channels_per_head)
            .unbind(1)
        )
        q, k = self.q_norm_self_attention[i_encoder](q), self.k_norm_self_attention[i_encoder](k)
        if rotation is not None:
            q, k = _rotate(q, *rotation), _rotate(k, *rotation)
        attention = segment_attention(
            q, k, v, cu_seqlens=cu_seqlens, segment_ids=segment_ids, dropout_p=dropout_p, runs=runs
        )
        x = out(attention.reshape(n_points, self.n_channels_embedding)) + x
        return self.ffn_self_attention[i_encoder](x)

    def forward(  # pylint: disable=too-many-locals
        self,
        pc: torch.Tensor,
        i_unique: torch.Tensor,
        i_inv: torch.Tensor,
        counts: torch.Tensor,
        positions: torch.Tensor | None = None,
        radial_raw: torch.Tensor | None = None,
        return_radial: bool = False,
        positions_neighbors: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Enrich the pointcloud with the local context and then apply a reduction to the pseudo-image by performing cross
        attention with the decoder query parameter(s).
        :param pc: The (decorated) pointcloud, sorted by frustum [N, F]
        :param i_unique: The indices of the nonempty frustums [I]
        :param i_inv: The index into i_unique for each point [N]
        :param counts: The number of points per nonempty frustum [I]
        :param positions: The positions of the points along the axes of the rotary encoding [N, A] (required with rope)
        :param radial_raw: Optional raw spherical radial distance (meters) per point [N]
        :param return_radial: When True (and pooling is None), also return the attention-weighted radial anchor [M]
            from query 0 (0.0 for empty frustums)
        :param positions_neighbors: As positions, along the axes of rope_neighbors [N, A'] (required with it)
        :return: The featuremap [M, K * L], or ([M, K * L], [M]) when return_radial=True
        """
        # For brevity, the comments use:
        #   N := n_points, I := n_nonempty_frustums, M := n_frustums, K := n_queries
        #   H := n_heads, D := n_channels_per_head, E := n_channels_embedding, L := n_channels_projection
        if self.fc_pre is not None:
            pc = self.fc_pre(pc)

        if pc.shape[0] == 0:
            # No points (e.g. all of them outside the field of view): every frustum gets the features of an empty one
            if self.pooling is not None:
                feats = pc.new_zeros((self.n_splits, self.n_channels_projection * len(self.pooling)))
            else:
                feats = self.ffn_cross_attention(
                    pc.new_zeros((self.n_splits, self.n_queries * self.n_channels_projection))
                )
            if return_radial:
                return feats, pc.new_zeros((self.n_splits,))
            return feats

        x, segment_ids = pc, i_inv
        if self.max_points_per_frustum is not None and int(counts.max()) > self.max_points_per_frustum:
            point_index = self._select_points(i_inv, counts)
            x, segment_ids = pc[point_index], i_inv[point_index]
            counts = counts.clamp(max=self.max_points_per_frustum)
            positions = positions[point_index] if positions is not None else None
            if positions_neighbors is not None:
                positions_neighbors = positions_neighbors[point_index]
            radial_raw = radial_raw[point_index] if radial_raw is not None else None
        n_points, n_frustums = x.shape[0], counts.shape[0]
        cu_seqlens = torch.nn.functional.pad(torch.cumsum(counts, dim=0), (1, 0))
        dropout_p = self.dropout if self.training else 0.0
        # The rotation and the runs of the blocks of each scope (without runs, the points attend to their own frustum)
        per_scope = {}
        if "frustum" in self.attention_scope:
            per_scope["frustum"] = (self._rotation("frustum", positions, cu_seqlens[:-1][segment_ids]), None)
        if "neighbors" in self.attention_scope:
            per_scope["neighbors"] = (
                self._rotation("neighbors", positions_neighbors, None),
                grid_neighbor_runs(i_unique, counts, self.n_splits_azi, self.n_splits_pol, self.neighbor_offsets),
            )

        # SELF ATTENTION (THE POINTS ARE ENRICHED WITH THE CONTEXT OF THEIR FRUSTUM, AND OF ITS NEIGHBORS)
        for i_encoder, scope in enumerate(self.attention_scope):
            args = (x, cu_seqlens, segment_ids, i_encoder, dropout_p, *per_scope[scope])
            if self.checkpointing and self.training and torch.is_grad_enabled():
                # The CPU RNG state is restored on recomputation, hence the same dropout seed is drawn
                x = torch.utils.checkpoint.checkpoint(self._encoder_block, *args, use_reentrant=False)
            else:
                x = self._encoder_block(*args)

        if self.pooling is not None:
            feats = self._pool(x, segment_ids=segment_ids, i_unique=i_unique, counts=counts)
            if return_radial:
                r_anchor = pc.new_zeros((self.n_splits,))
                if radial_raw is not None:
                    r_min = radial_raw.new_zeros((n_frustums,)).scatter_reduce(
                        0, segment_ids, radial_raw, reduce="amin", include_self=False
                    )
                    r_anchor[i_unique] = r_min
                return feats, r_anchor
            return feats

        # CROSS ATTENTION (THE ROW QUERIES ATTEND TO THE ENRICHED POINTS OF EACH FRUSTUM)
        # [N, 2*K*L] -> 2 x [N, K, L]
        k, v = (
            self.kv_cross_attention(self.norm_cross_attention(x))
            .reshape(n_points, 2, self.n_queries, self.n_channels_projection)
            .unbind(1)
        )
        # The query of each nonempty frustum is the one of its row [I, K, L]
        row_idx = torch.div(i_unique, self.n_splits_azi, rounding_mode="floor")
        query = self.decoder[row_idx]
        if self.n_queries == 1:
            query = query[:, None, :]

        logit_bias = None
        if self.query_depth_scale is not None and radial_raw is not None:
            r_min = radial_raw.new_zeros((n_frustums,)).scatter_reduce(
                0, segment_ids, radial_raw, reduce="amin", include_self=False
            )
            r_rel = ((radial_raw - r_min[segment_ids]) / 5.0).clamp(max=10.0).to(k.dtype)
            logit_bias = r_rel[:, None] * self.query_depth_scale[None, :]

        # The normalization applies to the logits only, the residual connection adds the unnormalized query
        pooled = segment_softmax_pooling(
            self.q_norm_cross_attention(query),
            self.k_norm_cross_attention(k),
            v,
            segment_ids=segment_ids,
            n_segments=n_frustums,
            dropout_p=dropout_p,
            training=self.training,
            logit_bias=logit_bias,
            return_weights=return_radial,
        )
        if return_radial:
            attention, weights = pooled
        else:
            attention, weights = pooled, None

        feats = pc.new_zeros((self.n_splits, self.n_queries * self.n_channels_projection))
        feats[i_unique, :] = (attention + query).reshape(n_frustums, self.n_queries * self.n_channels_projection)
        # Apply feed forward network (norm, fully connected network, residual connection, dropout)
        feats = self.ffn_cross_attention(feats)
        if return_radial:
            r_anchor = pc.new_zeros((self.n_splits,))
            if radial_raw is not None and weights is not None:
                # Differentiable attention-weighted depth of query 0 (foreground query when n_queries > 1)
                r_hat = weights.new_zeros((n_frustums,)).index_add(0, segment_ids, weights[:, 0] * radial_raw)
                r_anchor[i_unique] = r_hat
            return feats, r_anchor
        return feats


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the pairs (x[..., j], x[..., P + j]) of the first 2 P channels by the angles of cos/sin [N, 1, P]"""
    n_pairs = cos.shape[-1]
    x1, x2, rest = x[..., :n_pairs], x[..., n_pairs : 2 * n_pairs], x[..., 2 * n_pairs :]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos, rest), dim=-1)


def _create_ffn(n_channels: int, layers: Sequence[int], dropout: float = 0.1):
    network = []
    for layer in layers:
        network.append(nn.Linear(n_channels, layer))
        network.append(nn.GELU())
        n_channels = layer
    network.append(nn.LayerNorm(n_channels))
    network.append(nn.Dropout(dropout))
    return nn.Sequential(*network)


def decorator_distance_to_mean(
    pc_channel: torch.Tensor,
    n_frustums: int,
    counts_padded: torch.Tensor,
    i_frustum: torch.Tensor,
    i_unique: torch.Tensor,
    i_inv: torch.Tensor,
    std: float | None = 1.0,
):
    """
    :param pc_channel:
    :param n_frustums:
    :param counts_padded:
    :param i_frustum:
    :param i_unique:
    :param i_inv:
    :param std: The normalization constant that scales the standard deviation to 1, determined empirically
    :return:
    """
    mean = pc_channel.new_zeros((n_frustums,)).index_add(0, i_frustum, pc_channel)
    mean = mean / counts_padded.clamp(min=1).to(mean.dtype)
    # Subset to the number of non-empty frustums (i_frustum) and then map the frustum mean value to the points (i_inv)
    pc_channel = pc_channel - mean[i_unique][i_inv]
    return (pc_channel / std)[:, None]


def decorator_relative_angle(
    pc_channel: torch.Tensor, delta_rad: float, std: float | None = 1.0, start_rad: float = 0.0
):
    """
    Returns the (rad) angle between the center of the frustum and the point in the respective dimension.
    :param pc_channel:
    :param delta_rad: The angular width of the frustums
    :param std: The normalization constant that scales the standard deviation to 1, determined empirically
    :param start_rad: The start of the field of view, i.e. the boundary of the first frustum
    :return:
    """
    # Normalize output by shifting to the frustum center and dividing by an (empirically estimated) standard deviation
    angle = ((pc_channel - start_rad) % delta_rad - (delta_rad / 2)) / delta_rad
    angle = angle / std
    return angle[:, None]


def decorator_distance_to_mean_local(  # pylint: disable=too-many-arguments
    pc_x: torch.Tensor,
    pc_y: torch.Tensor,
    azimuth_frustum: torch.Tensor,
    n_frustums: int,
    counts_padded: torch.Tensor,
    i_frustum: torch.Tensor,
    component: str,
    std: float | None = 1.0,
):
    """
    The distance of the point to the mean of its frustum in the horizontal plane, rotated into the frame of the frustum
    (by its azimuth) instead of the fixed x/y axes: the longitudinal component along the center ray of the frustum and
    the lateral component perpendicular to it. Unlike the x/y distances, their meaning does not depend on the azimuth,
    as the translation equivariant convolutions along the azimuth require.
    :param pc_x: The x coordinates of the points [N]
    :param pc_y: The y coordinates of the points [N]
    :param azimuth_frustum: The azimuth of the center of the frustum of each point [N]
    :param n_frustums:
    :param counts_padded:
    :param i_frustum:
    :param component: "longitudinal" or "lateral"
    :param std: The normalization constant that scales the standard deviation to 1, determined empirically
    :return:
    """
    counts = counts_padded.clamp(min=1)
    mean_x = pc_x.new_zeros((n_frustums,)).index_add(0, i_frustum, pc_x).div(counts)[i_frustum]
    mean_y = pc_y.new_zeros((n_frustums,)).index_add(0, i_frustum, pc_y).div(counts)[i_frustum]
    delta_x, delta_y = pc_x - mean_x, pc_y - mean_y
    cos, sin = torch.cos(azimuth_frustum), torch.sin(azimuth_frustum)
    if component == "longitudinal":
        distance = cos * delta_x + sin * delta_y
    elif component == "lateral":
        distance = -sin * delta_x + cos * delta_y
    else:
        raise ValueError(f"Invalid component {component}, choose from 'longitudinal' and 'lateral'.")
    return (distance / std)[:, None]


def decorator_distance_to_min(pc_channel: torch.Tensor, n_frustums: int, i_frustum: torch.Tensor, std: float = 1.0):
    """
    The distance of the point to the minimum of its frustum, e.g. for the radial channel, how far the point lies behind
    the closest surface within the frustum.
    :param pc_channel: [N]
    :param n_frustums:
    :param i_frustum:
    :param std: The normalization constant that scales the standard deviation to 1, determined empirically
    :return:
    """
    minimum = pc_channel.new_zeros((n_frustums,)).scatter_reduce(
        0, i_frustum, pc_channel, reduce="amin", include_self=False
    )
    return ((pc_channel - minimum[i_frustum]) / std)[:, None]


class FrustumEncoder(nn.Module):  # pylint: disable=too-many-instance-attributes
    symmetric_functions = SYMMETRIC_FUNCTIONS

    def __init__(  # pylint: disable=too-many-arguments
        self,
        channels_in: Sequence[str],
        discretize: ConfigDiscretize,
        decorate: ConfigDecorate,
        vectorize: ConfigVectorize,
        symmetrize: Sequence[Literal["max", "mean", "std", "skew"]],
        reduce: ConfigReduce,
        transformer_frustum_encoder: ConfigTransformerFrustumEncoder | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.channels_in = channels_in
        self.discretize = discretize
        self.decorate = decorate
        self.vectorize = vectorize
        self.symmetrize = symmetrize
        self.reduce = reduce
        self.tfe = transformer_frustum_encoder
        self.transformer_frustum_encoder_config = transformer_frustum_encoder
        self.dropout = dropout

        if self.tfe is not None:
            for axis in (*(self.tfe.rope or []), *(self.tfe.rope_neighbors or [])):
                assert axis.axis in ("longitudinal", "lateral") or axis.axis in channels_in, (
                    f"Invalid rotary axis {axis.axis}: 'longitudinal', 'lateral' or one of {list(channels_in)}."
                )
            if "neighbors" in (self.tfe.attention_scope or []):
                assert math.isclose(self.discretize.range_azi, 2 * math.pi, rel_tol=1e-5), (
                    f"'neighbors' in attention_scope needs a full circle in azimuth, the field of view has "
                    f"{math.degrees(self.discretize.range_azi):.1f} deg."
                )
            self.tfe = TransformerFrustumEncoder(
                n_splits_azi=self.discretize.n_splits_azi,
                n_splits_pol=self.discretize.n_splits_pol,
                n_channels_in=self.n_channels["decorated"],
                **asdict(self.tfe),
            )

        self.decorator_keep_channels = self.get_decorator_keep_channels()

        # Only for the symmetric functions: DDP refuses parameters that never get a gradient
        self.ffn_vectorize = None
        if len(self.symmetrize) > 0:
            self.ffn_vectorize = _create_ffn(self.n_channels["decorated"], self.vectorize.layers, dropout=dropout)
        self.ffn_reduce = _create_ffn(self.n_channels["squashed"], self.reduce.layers, dropout=dropout)

    @cached_property
    def n_channels(self) -> Mapping:
        """
        The number of channels returned by each of the four stages {input, decorated, squashed, reduced}.
        :return:
        """
        stages = {"input": len(self.channels_in)}

        # Determine the output dimensionality of the decorator
        if self.decorate.n_channels_out is not None:
            stages["decorated"] = self.decorate.n_channels_out
        else:
            stages["decorated"] = stages["input"]

        # Determine the output dimensionality of the vectorizer
        if self.tfe is not None and self.vectorize.n_channels_out is not None:
            assert self.tfe.n_channels_projection == self.vectorize.n_channels_out
            stages["squashed"] = self.vectorize.n_channels_out
        elif self.vectorize.n_channels_out is not None:
            stages["squashed"] = self.vectorize.n_channels_out
        elif self.tfe is not None:
            stages["squashed"] = self.tfe.n_channels_projection
        else:
            stages["squashed"] = stages["decorated"]

        # Determine how many symmetric functions are applied to the vectorized pointcloud
        n_symmetric_functions = len(self.symmetrize)
        if self.tfe is not None:
            # The cross attention gives one reduction per query, the pooling one per symmetric function
            n_symmetric_functions += len(self.tfe.pooling) if self.tfe.pooling else self.tfe.n_queries
        stages["squashed"] *= n_symmetric_functions

        # Determine the output dimensionality of the dimension reduction
        if self.reduce.n_channels_out is not None:
            stages["reduced"] = self.reduce.n_channels_out
        else:
            stages["reduced"] = stages["squashed"]
        return stages

    def get_decorator_keep_channels(self):
        """Evaluates the indices of the input channels that are kept after applying the decorators in correct order."""
        channels = []
        keep_channels = set(self.channels_in).intersection(self.decorate.channels_out)
        for channel in self.channels_in:
            if channel in keep_channels:
                channels.append(self.channels_in.index(channel))
        return channels

    def filter_fov(self, pc: torch.Tensor) -> torch.Tensor:
        channel_index_azi, channel_index_pol = self.channels_in.index("azimuthal"), self.channels_in.index("polar")
        mask = (
            (pc[:, channel_index_azi] >= self.discretize.fov_azi[0])
            & (pc[:, channel_index_azi] < self.discretize.fov_azi[1])
            & (pc[:, channel_index_pol] >= self.discretize.fov_pol[0])
            & (pc[:, channel_index_pol] < self.discretize.fov_pol[1])
        )
        return pc[mask, ...]

    def get_frustum_index(self, pc: torch.Tensor):
        channel_index_azi, channel_index_pol = self.channels_in.index("azimuthal"), self.channels_in.index("polar")
        i_azi = ((pc[:, channel_index_azi] - self.discretize.fov_azi[0]) // self.discretize.delta_azi).to(torch.int64)
        i_pol = ((pc[:, channel_index_pol] - self.discretize.fov_pol[0]) // self.discretize.delta_pol).to(torch.int64)
        return i_azi + i_pol * self.discretize.n_splits_azi

    @staticmethod
    def sort_by_frustum_index(pc: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices, sorting_indices = torch.sort(indices)
        pc = pc[sorting_indices, :]
        return pc, indices

    def _raw_radial(self, pc: torch.Tensor) -> torch.Tensor:
        """Recover raw spherical radial distance (meters) from unnormalized (x, y, polar)."""
        r_xy = torch.hypot(pc[:, self.channels_in.index("x")], pc[:, self.channels_in.index("y")])
        return r_xy / torch.sin(pc[:, self.channels_in.index("polar")]).clamp(min=1e-3)

    @torch.no_grad()
    def compute_radial_map(self, batch: list[torch.Tensor]) -> torch.Tensor:
        """Per-frustum minimum raw spherical radial distance (meters), [B, 1, H, W], 0.0 where empty."""
        batch_size = len(batch)
        radial_map = batch[0].new_zeros((batch_size, self.discretize.n_splits))
        for i, pc in enumerate(batch):
            pc = self.filter_fov(pc)
            if pc.shape[0] == 0:
                continue
            i_frustum = self.get_frustum_index(pc)
            r_raw = self._raw_radial(pc)
            frustum_min = pc.new_zeros((self.discretize.n_splits,))
            radial_map[i] = torch.scatter_reduce(
                input=frustum_min, dim=0, index=i_frustum, reduce="amin", src=r_raw, include_self=False
            )
        return radial_map.view(batch_size, 1, self.discretize.n_splits_pol, self.discretize.n_splits_azi)

    def get_frustum_stats(self, indices):
        i_unique, i_inv, counts = indices.unique_consecutive(return_inverse=True, return_counts=True)
        counts_padded = counts.new_zeros((self.discretize.n_splits,))
        counts_padded[i_unique] = counts
        return i_unique, i_inv, counts, counts_padded

    def rope_positions(
        self, pc: torch.Tensor, i_frustum: torch.Tensor, axes: Sequence[ConfigRotaryAxis] | None
    ) -> torch.Tensor | None:
        """
        The positions of the points along the axes of a rotary encoding of the TFE [N, A], None without axes:
        "longitudinal" and "lateral" in the horizontal frame of the frustum (along and perpendicular to its center ray,
        from x and y, m), any other axis is an input channel scaled by its std (back to its unit).
        """
        if not axes:
            return None
        if any(axis.axis in ("longitudinal", "lateral") for axis in axes):
            i_azi = torch.remainder(i_frustum, self.discretize.n_splits_azi)
            azimuth = self.discretize.fov_azi[0] + (i_azi.to(pc.dtype) + 0.5) * self.discretize.delta_azi
            cos, sin = torch.cos(azimuth), torch.sin(azimuth)
            x, y = pc[:, self.channels_in.index("x")], pc[:, self.channels_in.index("y")]
        columns = []
        for axis in axes:
            if axis.axis == "longitudinal":
                columns.append(cos * x + sin * y)
            elif axis.axis == "lateral":
                columns.append(-sin * x + cos * y)
            else:
                columns.append(pc[:, self.channels_in.index(axis.axis)] * axis.std)
        return torch.stack(columns, dim=1)

    def apply_decorators(
        self,
        pc: torch.Tensor,
        counts_padded: torch.Tensor,
        i_frustum: torch.Tensor,
        i_unique: torch.Tensor,
        i_inv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the configured decorator functions to obtain invariant features.
        :param pc:
        :param counts_padded:
        :param i_frustum:
        :param i_unique:
        :param i_inv:
        :return:
        """
        decorated_channels = []
        for fn in self.decorate.functions:
            pc_channel = pc[:, self.channels_in.index(fn.channel)]
            match fn.id:
                case "relative_angle":
                    delta_rad = {
                        "azimuthal": self.discretize.delta_azi,
                        "polar": self.discretize.delta_pol,
                    }[fn.channel]
                    start_rad = {
                        "azimuthal": self.discretize.fov_azi[0],
                        "polar": self.discretize.fov_pol[0],
                    }[fn.channel]
                    decorated_channels.append(
                        decorator_relative_angle(
                            pc_channel=pc_channel,
                            delta_rad=delta_rad,
                            std=fn.std,
                            start_rad=start_rad,
                        )
                    )
                case "distance_to_mean":
                    decorated_channels.append(
                        decorator_distance_to_mean(
                            pc_channel=pc_channel,
                            n_frustums=self.discretize.n_splits,
                            counts_padded=counts_padded,
                            i_frustum=i_frustum,
                            i_unique=i_unique,
                            i_inv=i_inv,
                            std=fn.std,
                        )
                    )
                case "distance_to_mean_local":
                    # The channel selects the component: x -> longitudinal, y -> lateral (w.r.t. the frustum center)
                    i_azi = torch.remainder(i_frustum, self.discretize.n_splits_azi)
                    azimuth_frustum = (
                        self.discretize.fov_azi[0] + (i_azi.to(pc.dtype) + 0.5) * self.discretize.delta_azi
                    )
                    decorated_channels.append(
                        decorator_distance_to_mean_local(
                            pc_x=pc[:, self.channels_in.index("x")],
                            pc_y=pc[:, self.channels_in.index("y")],
                            azimuth_frustum=azimuth_frustum,
                            n_frustums=self.discretize.n_splits,
                            counts_padded=counts_padded,
                            i_frustum=i_frustum,
                            component={"x": "longitudinal", "y": "lateral"}[fn.channel],
                            std=fn.std,
                        )
                    )
                case "distance_to_min":
                    decorated_channels.append(
                        decorator_distance_to_min(
                            pc_channel=pc_channel, n_frustums=self.discretize.n_splits, i_frustum=i_frustum, std=fn.std
                        )
                    )
                case _:
                    raise NotImplementedError(f"Decorator {fn.id} not implemented.")
        return torch.cat((pc[:, self.decorator_keep_channels], *decorated_channels), dim=1)

    def apply_symmetric_functions(  # pylint: disable=too-many-arguments
        self,
        pc: torch.Tensor,
        n_frustums: int,
        i_frustum: torch.Tensor,
        i_unique: torch.Tensor,
        i_inv: torch.Tensor,
        counts_padded: torch.Tensor,
    ) -> Sequence[torch.Tensor]:
        pseudo_images = []
        context = {}
        for function in self.symmetrize:
            pseudo_image, context = self.symmetric_functions[function](
                pc=pc,
                n_frustums=n_frustums,
                i_frustum=i_frustum,
                i_unique=i_unique,
                i_inv=i_inv,
                counts_padded=counts_padded,
                context=context,
            )
            pseudo_images.append(pseudo_image)
        return pseudo_images

    def vectorize_and_squash(  # pylint: disable=too-many-arguments
        self,
        pc: torch.Tensor,
        i_frustum: torch.Tensor,
        i_unique: torch.Tensor,
        i_inv: torch.Tensor,
        counts: torch.Tensor,
        counts_padded: torch.Tensor,
        positions: torch.Tensor | None = None,
        radial_raw: torch.Tensor | None = None,
        return_radial: bool = False,
        positions_neighbors: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # If the number of symmetric functions (other than the TFE is nonzero, apply vectorization and symmetric fn
        featuremap = []
        if len(self.symmetrize) > 0:
            # Apply PointNet-like encoder to entire PC and then reduce by symmetric function(s)
            featuremap.extend(
                self.apply_symmetric_functions(
                    pc=self.ffn_vectorize(pc),
                    n_frustums=self.discretize.n_splits,
                    i_frustum=i_frustum,
                    i_unique=i_unique,
                    i_inv=i_inv,
                    counts_padded=counts_padded,
                )
            )
        r_anchor = None
        if self.tfe is not None:
            # Apply the TFE to the pc to enrich points with local context and project to output dimension
            tfe_out = self.tfe(
                pc=pc,
                i_unique=i_unique,
                i_inv=i_inv,
                counts=counts,
                positions=positions,
                radial_raw=radial_raw,
                return_radial=return_radial,
                positions_neighbors=positions_neighbors,
            )
            if return_radial:
                tfe_feats, r_anchor = tfe_out
                featuremap.append(tfe_feats)
            else:
                featuremap.append(tfe_out)

        squashed = torch.cat(featuremap, dim=1)
        if return_radial:
            if r_anchor is None:
                r_anchor = pc.new_zeros((self.discretize.n_splits,))
                if radial_raw is not None and radial_raw.numel() > 0:
                    r_anchor = torch.scatter_reduce(
                        input=r_anchor, dim=0, index=i_frustum, reduce="amin", src=radial_raw, include_self=False
                    )
            return squashed, r_anchor
        return squashed

    def forward_with_radial(self, batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass that also returns the per-frustum radial anchor map [B, 1, H, W] (learned when TFE is used)."""
        features, radial_maps = self._encode(batch, return_radial=True)
        radial_map = torch.stack(radial_maps, dim=0).view(
            len(batch), 1, self.discretize.n_splits_pol, self.discretize.n_splits_azi
        )
        return features, radial_map

    def forward(self, batch: list[torch.Tensor]) -> torch.Tensor:
        return self._encode(batch, return_radial=False)[0]

    def _encode(self, batch: list[torch.Tensor], return_radial: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Encode every point cloud of the batch to the pseudo image.
        :param batch:
        :param return_radial: Whether to compute the radial anchors
        :return: The features [B, F, H, W] and the radial anchors, one [H * W] per point cloud (none if not requested)
        """
        batch_size = len(batch)
        features = batch[0].new_empty((batch_size, self.discretize.n_splits, self.n_channels["squashed"]))
        radial_maps = []
        needs_radial = return_radial or (self.tfe is not None and self.tfe.query_depth_scale is not None)
        needs_radial = needs_radial and all(c in self.channels_in for c in ("x", "y", "polar"))

        for i, pc in enumerate(batch):
            pc = self.filter_fov(pc)
            i_frustum = self.get_frustum_index(pc)
            pc, i_frustum = self.sort_by_frustum_index(pc, i_frustum)
            i_unique, i_inv, counts, counts_padded = self.get_frustum_stats(i_frustum)
            # Apply decorators to entire PC
            decorated = self.apply_decorators(
                pc,
                counts_padded=counts_padded,
                i_frustum=i_frustum,
                i_unique=i_unique,
                i_inv=i_inv,
            )
            # Squash irregular number of points to regular array by applying symmetric function
            # PyTorch automatically assigns tensors C-contiguous which matches the creation of the global index
            config = self.transformer_frustum_encoder_config
            positions = self.rope_positions(pc, i_frustum, config.rope if config is not None else None)
            positions_neighbors = self.rope_positions(
                pc, i_frustum, config.rope_neighbors if config is not None else None
            )
            radial_raw = self._raw_radial(pc) if needs_radial and pc.shape[0] > 0 else None
            squashed = self.vectorize_and_squash(
                decorated,
                i_frustum,
                i_unique,
                i_inv,
                counts,
                counts_padded,
                positions=positions,
                radial_raw=radial_raw,
                return_radial=return_radial,
                positions_neighbors=positions_neighbors,
            )
            if return_radial:
                squashed, radial_map = squashed
                radial_maps.append(radial_map)
            features[i, :, :] = squashed

        # Apply dimension reduction to the featuremap
        features = self.ffn_reduce(features)
        # Reshape featuremap to form a pseudo image
        features = features.permute(0, 2, 1).reshape(
            batch_size,
            self.n_channels["reduced"],
            self.discretize.n_splits_pol,
            self.discretize.n_splits_azi,
        )
        return features, radial_maps
