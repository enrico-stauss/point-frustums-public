import pytest
import torch

from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigTransformerFrustumEncoder,
    ConfigVectorize,
    DecoratorFunction,
)
from point_frustums.models.backbones import FrustumEncoder
from point_frustums.models.backbones.frustum_encoder import TransformerFrustumEncoder

N_AZI, N_POL = 8, 4


def make_tfe(max_points=None, dropout: float = 0.0) -> TransformerFrustumEncoder:
    torch.manual_seed(0)
    return TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=6,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1), (1, 1)],
        max_points_per_frustum=max_points,
        dropout=dropout,
    )


def frustum_layout(counts: list[int], frustums: list[int]):
    """Sorted points with the given number of points in each of the given (nonempty) frustums."""
    i_unique = torch.tensor(frustums)
    counts = torch.tensor(counts)
    i_inv = torch.repeat_interleave(torch.arange(len(counts)), counts)
    return i_unique, i_inv, counts


@pytest.mark.parametrize("training", [True, False])
def test_select_points(training: bool):
    tfe = make_tfe(max_points=5).train(training)
    _, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    point_index = tfe._select_points(i_inv, counts)  # pylint: disable=protected-access
    # Each point is selected at most once and the selection remains sorted by frustum
    assert point_index.unique().numel() == point_index.numel()
    assert (i_inv[point_index].diff() >= 0).all()
    # At most max_points_per_frustum per frustum, all points of the smaller frustums
    assert torch.equal(torch.bincount(i_inv[point_index], minlength=len(counts)), counts.clamp(max=5))


def test_select_points_preserves_frustum_boundaries_on_large_grid(monkeypatch):
    """Ensure that training point selection never swaps points across frustums on a 56x480 grid and samples randomly."""
    n_frustums, points_per_frustum, n_max = 56 * 480, 20, 10
    tfe = make_tfe(max_points=n_max).train()
    counts = torch.full((n_frustums,), points_per_frustum, dtype=torch.int64)
    i_inv = torch.repeat_interleave(torch.arange(n_frustums, dtype=torch.int64), counts)
    expected_frustums = torch.repeat_interleave(torch.arange(n_frustums, dtype=torch.int64), counts.clamp(max=n_max))

    torch.manual_seed(0)
    first = tfe._select_points(i_inv, counts)  # pylint: disable=protected-access
    assert first.unique().numel() == first.numel()
    assert (i_inv[first].diff() >= 0).all()
    assert torch.equal(i_inv[first], expected_frustums)
    assert torch.equal(torch.bincount(i_inv[first], minlength=n_frustums), counts.clamp(max=n_max))

    # Adversarial tie-reversing sort (mimics unstable GPU/MPS radix/bitonic sort reordering equal keys across frustums)
    orig_sort = torch.sort

    def reverse_tie_sort(values, *args, **kwargs):
        sorted_values, rev_idx = orig_sort(values.flip(0), *args, **{**kwargs, "stable": True})
        return torch.return_types.sort((sorted_values, values.shape[0] - 1 - rev_idx))

    monkeypatch.setattr(torch, "sort", reverse_tie_sort)
    torch.manual_seed(0)
    adversarial = tfe._select_points(i_inv, counts)  # pylint: disable=protected-access
    assert adversarial.unique().numel() == adversarial.numel()
    assert (i_inv[adversarial].diff() >= 0).all()
    assert torch.equal(i_inv[adversarial], expected_frustums)
    monkeypatch.undo()

    # Over-full frustums are genuinely randomly sampled across repeated calls, including high-index frustums (>= 2**14)
    second = tfe._select_points(i_inv, counts)  # pylint: disable=protected-access
    assert torch.equal(i_inv[second], expected_frustums)
    assert set(first[-n_max:].tolist()) != set(second[-n_max:].tolist())


def test_output_is_invariant_to_the_point_order():
    tfe = make_tfe().eval()
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc = torch.randn(int(counts.sum()), 6)
    out = tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)
    assert out.shape == (N_AZI * N_POL, 12)
    # Empty frustums are zero before the final FFN, hence equal; nonempty ones differ
    assert not torch.allclose(out[i_unique], out[1].expand(len(i_unique), -1))

    # Shuffle the points within their frustum
    permutation = torch.sort(i_inv.float() + torch.rand(len(i_inv))).indices
    out_shuffled = tfe(pc[permutation], i_unique=i_unique, i_inv=i_inv, counts=counts)
    torch.testing.assert_close(out, out_shuffled)


def test_frustum_encoder_with_tfe_backward():
    discretize = ConfigDiscretize(
        n_splits_azi=N_AZI, n_splits_pol=N_POL, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
    )
    encoder = FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=discretize,
        decorate=ConfigDecorate(
            functions=[
                DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29),
                DecoratorFunction(id="distance_to_mean", channel="radial", std=0.55),
            ],
            channels_out=["z", "intensity", "radial", "delta_azi", "delta_r"],
        ),
        vectorize=ConfigVectorize(layers=[16]),
        symmetrize=[],
        reduce=ConfigReduce(layers=[16]),
        transformer_frustum_encoder=ConfigTransformerFrustumEncoder(
            n_channels_embedding=8,
            n_channels_projection=16,
            n_heads=2,
            attention_windows=[(1, 1)],
            max_points_per_frustum=None,
        ),
    )
    batch = []
    for n_points in (300, 50):
        radial = 1 + 30 * torch.rand(n_points)
        polar = torch.deg2rad(60 + 40 * torch.rand(n_points))
        azimuthal = torch.deg2rad(-180 + 360 * torch.rand(n_points))
        xyz = torch.stack(
            [
                radial * torch.sin(polar) * torch.cos(azimuthal),
                radial * torch.sin(polar) * torch.sin(azimuthal),
                radial * torch.cos(polar),
            ],
            dim=1,
        )
        batch.append(torch.cat([xyz, torch.rand(n_points, 2), radial[:, None], polar[:, None], azimuthal[:, None]], 1))
    features = encoder.train()(batch)
    assert features.shape == (2, 16, N_POL, N_AZI)
    features.sum().backward()
    assert encoder.tfe.decoder.grad is not None and encoder.tfe.decoder.grad.abs().sum() > 0


def test_checkpointing_gives_the_same_gradients():
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc = torch.randn(int(counts.sum()), 6)
    grads = []
    for checkpointing in (False, True):
        tfe = make_tfe(dropout=0.2).train()
        tfe.checkpointing = checkpointing
        torch.manual_seed(1)
        tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts).sum().backward()
        grads.append([p.grad.clone() for p in tfe.parameters()])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b)


def test_feed_forward_dropout_leaves_the_identity_path_intact():
    ffn = TransformerFrustumEncoder.FeedForward(16, dropout=0.5).train()
    # With a residual branch that outputs zero, the block is the identity even while dropout is active
    torch.nn.init.zeros_(ffn.network[-1].weight)
    torch.nn.init.zeros_(ffn.network[-1].bias)
    x = torch.randn(100, 16)
    torch.testing.assert_close(ffn(x), x, rtol=0, atol=0)


@pytest.mark.parametrize("zero_init_residual", [True, False])
def test_zero_init_residual_starts_the_blocks_as_identity(zero_init_residual: bool):
    tfe = TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=8,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1), (1, 1)],
        dropout=0.2,
        zero_init_residual=zero_init_residual,
    ).train()
    _, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    x = torch.randn(int(counts.sum()), 8)
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(counts, dim=0), (1, 0))
    out = tfe._encoder_block(x, cu_seqlens, i_inv, 0, 0.2)  # pylint: disable=protected-access
    assert torch.equal(out, x) == zero_init_residual


@pytest.mark.parametrize("qk_norm", [True, False])
def test_qk_norm_makes_the_attention_invariant_to_the_query_and_key_scale(qk_norm: bool):
    tfe = TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=8,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1)],
        dropout=0.0,
        zero_init_residual=False,
        qk_norm=qk_norm,
    ).eval()
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc = torch.randn(int(counts.sum()), 8)
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(counts, dim=0), (1, 0))

    def outputs():
        block = tfe._encoder_block(pc, cu_seqlens, i_inv, 0, 0.0)  # pylint: disable=protected-access
        return block, tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)

    block, out = outputs()
    # Scale the query and key projections of the self attention and the key projection of the cross attention (as
    #   the weights may grow during training): with the normalization, the logits and hence the outputs do not change
    with torch.no_grad():
        tfe.qkv_self_attention[0].weight[:16] *= 50
        tfe.qkv_self_attention[0].bias[:16] *= 50
        tfe.kv_cross_attention.weight[:12] *= 50
        tfe.kv_cross_attention.bias[:12] *= 50
    block_scaled, out_scaled = outputs()
    assert torch.allclose(block, block_scaled, atol=1e-4) == qk_norm
    assert torch.allclose(out, out_scaled, atol=1e-4) == qk_norm


@pytest.mark.parametrize("pooling", [["max"], ["mean", "std"], ["mean", "std", "skew"]])
def test_symmetric_pooling_replaces_the_cross_attention(pooling):
    torch.manual_seed(0)
    tfe = TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=6,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1), (1, 1)],
        dropout=0.0,
        pooling=pooling,
    ).eval()
    assert not hasattr(tfe, "decoder")
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc = torch.randn(int(counts.sum()), 6, requires_grad=True)
    out = tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)
    assert out.shape == (N_AZI * N_POL, 12 * len(pooling))
    empty = torch.ones(N_AZI * N_POL, dtype=torch.bool)
    empty[i_unique] = False
    assert (out[empty] == 0).all()

    # The pooled features are the reductions of the projected points of each frustum
    x = tfe.fc_pre(pc)
    for i in range(tfe.n_encoders):
        x = tfe._encoder_block(x, torch.nn.functional.pad(counts.cumsum(0), (1, 0)), i_inv, i, 0.0)  # pylint: disable=protected-access
    x = tfe.projection_pooling(tfe.norm_pooling(x))
    reference = {
        "max": lambda p: p.max(0).values,
        "mean": lambda p: p.mean(0),
        "std": lambda p: p.std(0, unbiased=False),
    }
    for i_frustum, frustum in enumerate(i_unique.tolist()):
        points = x[i_inv == i_frustum]
        for j, function in enumerate(pooling):
            if function in reference:
                torch.testing.assert_close(out[frustum, 12 * j : 12 * (j + 1)], reference[function](points))

    # Invariant to the point order within the frustums
    permutation = torch.sort(i_inv.float() + torch.rand(len(i_inv))).indices
    torch.testing.assert_close(out, tfe(pc[permutation], i_unique=i_unique, i_inv=i_inv, counts=counts))
    out.sum().backward()
    assert torch.isfinite(pc.grad).all() and pc.grad.abs().sum() > 0


def test_mean_pooling_equals_the_cross_attention_with_a_constant_query():
    """
    The cross attention reduces to mean pooling of the projected values when the row queries carry no information: a
    zero query gives zero logits (also after the query LayerNorm), hence uniform weights over the points of each frustum.
    With the value projection as the pooling projection and the final FFN at its (zero init) identity, both
    implementations then agree exactly; learned row queries generalize the mean to a weighted mean per row.
    """
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc = torch.randn(int(counts.sum()), 6)
    kwargs = dict(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=6,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1), (1, 1)],
        dropout=0.0,
        zero_init_residual=True,
    )
    torch.manual_seed(0)
    cross = TransformerFrustumEncoder(**kwargs).eval()
    pool = TransformerFrustumEncoder(**kwargs, pooling=["mean"]).eval()
    # Shared input projection and self attention blocks
    missing, _ = pool.load_state_dict(cross.state_dict(), strict=False)
    assert set(missing) == {
        "norm_pooling.weight",
        "norm_pooling.bias",
        "projection_pooling.weight",
        "projection_pooling.bias",
    }
    with torch.no_grad():
        # Random (non-identity) normalization and value projection, shared by both
        cross.norm_cross_attention.weight.normal_()
        cross.norm_cross_attention.bias.normal_()
        pool.norm_pooling.load_state_dict(cross.norm_cross_attention.state_dict())
        # The keys and values are [N, 2, 1, L]: the values are the second half of the projection
        pool.projection_pooling.weight.copy_(cross.kv_cross_attention.weight[12:])
        pool.projection_pooling.bias.copy_(cross.kv_cross_attention.bias[12:])
        cross.decoder.zero_()
    # The final FFN of the cross attention starts as the identity
    assert (cross.ffn_cross_attention.network[-1].weight == 0).all()
    out_cross = cross(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)
    out_pool = pool(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)
    torch.testing.assert_close(out_cross, out_pool)

    # With learned row queries, the cross attention weights the points (and adds the query): no longer the mean
    with torch.no_grad():
        cross.decoder.normal_()
    assert not torch.allclose(cross(pc, i_unique=i_unique, i_inv=i_inv, counts=counts)[i_unique], out_pool[i_unique])


@pytest.mark.parametrize("pooling", [None, ["max"], ["mean", "std"]])
def test_empty_pointcloud_gives_the_features_of_empty_frustums(pooling):
    torch.manual_seed(0)
    tfe = TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=6,
        n_channels_embedding=8,
        n_channels_projection=12,
        n_heads=2,
        attention_windows=[(1, 1), (1, 1)],
        max_points_per_frustum=5,
        dropout=0.0,
        pooling=pooling,
    ).eval()
    empty = tfe(torch.zeros(0, 6), i_unique=torch.zeros(0, dtype=torch.long), i_inv=torch.zeros(0, dtype=torch.long),
                counts=torch.zeros(0, dtype=torch.long))  # fmt: skip
    # Each frustum equals an empty frustum of a nonempty pointcloud
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    out = tfe(torch.randn(int(counts.sum()), 6), i_unique=i_unique, i_inv=i_inv, counts=counts)
    torch.testing.assert_close(empty, out[1].expand_as(empty))


ROPE = [
    {"axis": "longitudinal", "wavelengths": [0.25, 1.0]},
    {"axis": "lateral", "wavelengths": [0.1]},
    {"axis": "timestamp", "wavelengths": [0.2], "std": 0.5},
]


def make_rope_tfe(max_points=None, n_heads=2, rope=None) -> TransformerFrustumEncoder:
    torch.manual_seed(0)
    return TransformerFrustumEncoder(
        n_splits_azi=N_AZI,
        n_splits_pol=N_POL,
        n_channels_in=6,
        n_channels_embedding=16,
        n_channels_projection=12,
        n_heads=n_heads,
        attention_windows=[(1, 1), (1, 1)],
        max_points_per_frustum=max_points,
        dropout=0.0,
        zero_init_residual=False,
        rope=ROPE if rope is None else rope,
    ).eval()


def test_rotation_makes_the_logits_depend_on_the_position_differences():
    from point_frustums.models.backbones.frustum_encoder import _rotate  # pylint: disable=import-outside-toplevel

    q, k = torch.randn(1, 1, 8), torch.randn(1, 1, 8)
    angle_q, angle_k = torch.randn(1, 1, 3), torch.randn(1, 1, 3)
    rotated = (_rotate(q, angle_q.cos(), angle_q.sin()) * _rotate(k, angle_k.cos(), angle_k.sin())).sum()
    relative = (_rotate(q, (angle_q - angle_k).cos(), (angle_q - angle_k).sin()) * k).sum()
    torch.testing.assert_close(rotated, relative)
    # The channels beyond the rotated pairs are untouched
    torch.testing.assert_close(_rotate(q, angle_q.cos(), angle_q.sin())[..., 6:], q[..., 6:])


@pytest.mark.parametrize("max_points", [None, 4])
def test_rope_depends_on_the_relative_positions_within_a_frustum_only(max_points):
    tfe = make_rope_tfe(max_points=max_points)
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc, positions = torch.randn(int(counts.sum()), 6), 3 * torch.randn(int(counts.sum()), 3)
    out = tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts, positions=positions)
    # A different offset of all points of each frustum along each axis: the same output
    shift = 50 * torch.randn(len(counts), 3)
    shifted = tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts, positions=positions + shift[i_inv])
    torch.testing.assert_close(out, shifted, atol=1e-4, rtol=1e-4)
    # Moving points relative to each other changes it (in the frustums with more than one point)
    moved = tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts, positions=positions * 1.5)
    assert not torch.allclose(out[i_unique[1:]], moved[i_unique[1:]], atol=1e-4)
    torch.testing.assert_close(out[i_unique[0]], moved[i_unique[0]])


def test_rope_needs_enough_channels_per_head():
    with pytest.raises(AssertionError, match="rotary encoding needs 10 channels per head, there are 4"):
        make_rope_tfe(n_heads=4, rope=[*ROPE, {"axis": "lateral", "wavelengths": [0.5]}])


def test_rope_checkpointing_gives_the_same_gradients():
    i_unique, i_inv, counts = frustum_layout([1, 5, 12, 3], [0, 3, 9, 30])
    pc, positions = torch.randn(int(counts.sum()), 6), torch.randn(int(counts.sum()), 3)
    grads = []
    for checkpointing in (False, True):
        tfe = make_rope_tfe().train()
        tfe.checkpointing = checkpointing
        tfe(pc, i_unique=i_unique, i_inv=i_inv, counts=counts, positions=positions).sum().backward()
        grads.append([p.grad.clone() for p in tfe.parameters()])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b)


def test_frustum_encoder_rope_positions_and_backward():
    from point_frustums.config_dataclasses.point_frustums import (  # pylint: disable=import-outside-toplevel
        ConfigRotaryAxis,
    )

    discretize = ConfigDiscretize(
        n_splits_azi=N_AZI, n_splits_pol=N_POL, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
    )
    encoder = FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=discretize,
        decorate=ConfigDecorate(
            functions=[DecoratorFunction(id="distance_to_mean", channel="radial", std=0.55)],
            channels_out=["z", "intensity", "radial", "delta_r"],
        ),
        vectorize=ConfigVectorize(layers=[16]),
        symmetrize=[],
        reduce=ConfigReduce(layers=[16]),
        transformer_frustum_encoder=ConfigTransformerFrustumEncoder(
            n_channels_embedding=16,
            n_channels_projection=16,
            n_heads=2,
            attention_windows=[(1, 1), (1, 1)],
            rope=[
                ConfigRotaryAxis(axis="longitudinal", wavelengths=[0.25, 1.0]),
                ConfigRotaryAxis(axis="lateral", wavelengths=[0.1]),
                ConfigRotaryAxis(axis="timestamp", wavelengths=[0.2], std=0.5),
            ],
        ),  # fmt: skip
    )
    # The positions: along and across the center ray of the frustum of each point, the timestamp in its unit
    azimuth = torch.tensor([0.1, 0.1, 2.0])
    radial = torch.tensor([10.0, 12.0, 5.0])
    lateral = torch.tensor([0.05, -0.02, 0.0])
    i_frustum = torch.tensor([4, 4, 6]) + N_AZI  # azimuth bins of 45 deg, centred at -157.5 + 45 i
    center = -torch.pi + (torch.remainder(i_frustum, N_AZI) + 0.5) * (2 * torch.pi / N_AZI)
    x = radial * torch.cos(center) - lateral * torch.sin(center)
    y = radial * torch.sin(center) + lateral * torch.cos(center)
    pc = torch.zeros(3, 8)
    pc[:, 0], pc[:, 1], pc[:, 4], pc[:, 7] = x, y, torch.tensor([0.0, 0.2, 0.4]), azimuth
    positions = encoder.rope_positions(pc, i_frustum)
    torch.testing.assert_close(positions, torch.stack([radial, lateral, torch.tensor([0.0, 0.1, 0.2])], 1))

    batch = []
    for n_points in (300, 0):
        radial = 1 + 30 * torch.rand(n_points)
        polar = torch.deg2rad(60 + 40 * torch.rand(n_points))
        azimuthal = torch.deg2rad(-180 + 360 * torch.rand(n_points))
        xyz = torch.stack([radial * torch.sin(polar) * torch.cos(azimuthal),
                           radial * torch.sin(polar) * torch.sin(azimuthal), radial * torch.cos(polar)], 1)  # fmt: skip
        batch.append(torch.cat([xyz, torch.rand(n_points, 2), radial[:, None], polar[:, None], azimuthal[:, None]], 1))
    features = encoder.train()(batch)
    assert features.shape == (2, 16, N_POL, N_AZI)
    features.sum().backward()
    # (zero_init_residual: the attention branches start at zero, their output projections get the first gradient)
    assert encoder.tfe.out_self_attention[0].weight.grad.abs().sum() > 0
