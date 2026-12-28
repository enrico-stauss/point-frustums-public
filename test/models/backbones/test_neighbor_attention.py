"""The encoder blocks of the TFE that attend to the neighboring frustums (attention_scope)."""

import math

import pytest
import torch

from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigRotaryAxis,
    ConfigTransformerFrustumEncoder,
    ConfigVectorize,
    DecoratorFunction,
)
from point_frustums.models.backbones import FrustumEncoder

N_AZI, N_POL = 16, 6
DELTA_AZI, DELTA_POL = 2 * math.pi / N_AZI, math.radians(60) / N_POL
SCOPE = ["frustum", "neighbors", "frustum"]
ROPE = [
    ConfigRotaryAxis(axis="longitudinal", wavelengths=[1.0, 4.0]),
    ConfigRotaryAxis(axis="lateral", wavelengths=[2]),
]
ROPE_NEIGHBORS = [
    ConfigRotaryAxis(axis="azimuthal", wavelengths=[DELTA_AZI, 4 * DELTA_AZI]),
    ConfigRotaryAxis(axis="polar", wavelengths=[DELTA_POL]),
    ConfigRotaryAxis(axis="radial", wavelengths=[4.0], std=10.0),
]


def make_encoder(scope=SCOPE, rope=ROPE, rope_neighbors=ROPE_NEIGHBORS, fov_azi_deg=(-180, 180), **tfe):
    """An encoder whose attention branches contribute from the start (no zero initialization)."""
    torch.manual_seed(0)
    options = {"n_encoders": 3, "zero_init_residual": False, "dropout": 0.0, "n_queries": 2} | tfe
    return FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=ConfigDiscretize(
            n_splits_azi=N_AZI, n_splits_pol=N_POL, fov_azi_deg=fov_azi_deg, fov_pol_deg=(60, 120)
        ),
        decorate=ConfigDecorate(
            functions=[
                DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29),
                DecoratorFunction(id="distance_to_min", channel="radial", std=0.4),
            ],
            channels_out=["z", "intensity", "timestamp", "radial", "delta_azi", "delta_r_min"],
        ),
        vectorize=ConfigVectorize(layers=[]),
        symmetrize=[],
        reduce=ConfigReduce(layers=[8]),
        transformer_frustum_encoder=ConfigTransformerFrustumEncoder(
            n_channels_embedding=16,
            n_channels_projection=8,
            n_heads=2,
            attention_scope=scope,
            rope=rope,
            rope_neighbors=rope_neighbors,
            **options,
        ),
        dropout=0.0,
    ).eval()


def make_point_cloud(column, row, seed=0):
    """One point per given cell (column, row), not at its boundary."""
    generator = torch.Generator().manual_seed(seed)
    column, row = torch.as_tensor(column), torch.as_tensor(row)
    offset = 0.1 + 0.8 * torch.rand(2, len(column), generator=generator)
    azimuthal = -math.pi + (column + offset[0]) * DELTA_AZI
    polar = math.radians(60) + (row + offset[1]) * DELTA_POL
    radial = 5 + 30 * torch.rand(len(column), generator=generator)
    r_xy = radial * torch.sin(polar)
    xyz = torch.stack((r_xy * torch.cos(azimuthal), r_xy * torch.sin(azimuthal), radial * torch.cos(polar)), dim=1)
    other = torch.rand(len(column), 2, generator=generator)
    return torch.cat((xyz, other, radial[:, None] / 10, polar[:, None], azimuthal[:, None]), dim=1)


def random_point_cloud(n_points=300, seed=0):
    generator = torch.Generator().manual_seed(seed)
    column = torch.randint(0, N_AZI, (n_points,), generator=generator)
    return make_point_cloud(column, torch.randint(0, N_POL, (n_points,), generator=generator), seed)


@pytest.mark.parametrize("neighbor", [(1, 2), (N_AZI - 1, 1), (N_AZI - 1, 3)])
@pytest.mark.parametrize("offsets, reach", [(None, (1, 1)), ([[0, d] for d in range(-2, 3)], (0, 2))])
def test_a_frustum_sees_its_neighbors_and_nothing_beyond(neighbor, offsets, reach):
    """Ensure that a point changes the features of the frustums that attend to it, across the seam, and of no others."""
    # Every frustum has two points, the last point of the cloud is the one that changes
    column, row = torch.meshgrid(torch.arange(N_AZI), torch.arange(N_POL), indexing="ij")
    cells = torch.stack((column.flatten(), row.flatten()), 1).repeat(2, 1)
    cells = torch.cat((cells, torch.tensor([neighbor])))
    pc = make_point_cloud(cells[:, 0], cells[:, 1])
    changed = pc.clone()
    changed[-1, 3] += 1.0  # The intensity, so that the point stays where it is

    encoder = make_encoder(neighbor_offsets=offsets)
    difference = (encoder([pc]) - encoder([changed]))[0].abs().amax(0)  # [H, W]
    d_column = (torch.arange(N_AZI) - neighbor[0]).abs()
    near_column = torch.minimum(d_column, N_AZI - d_column) <= reach[1]
    near = near_column & ((torch.arange(N_POL) - neighbor[1]).abs() <= reach[0])[:, None]
    assert (difference[near] > 1e-6).all()
    assert (difference[~near] == 0).all()


def test_rotating_the_point_cloud_rotates_the_features():
    """Ensure that a rotation by whole frustums only shifts the featuremap, so the seam is like any other place."""
    encoder = make_encoder()
    pc = random_point_cloud()
    n_cells = 5
    rotated = pc.clone()
    azimuthal = pc[:, 7] + n_cells * DELTA_AZI
    rotated[:, 7] = torch.where(azimuthal >= math.pi, azimuthal - 2 * math.pi, azimuthal)
    r_xy = torch.hypot(pc[:, 0], pc[:, 1])
    rotated[:, 0], rotated[:, 1] = r_xy * torch.cos(rotated[:, 7]), r_xy * torch.sin(rotated[:, 7])
    torch.testing.assert_close(encoder([rotated]), encoder([pc]).roll(n_cells, dims=-1), atol=1e-4, rtol=1e-4)


def test_neighbor_blocks_encode_positions_across_frustums():
    """Ensure that a shift of all positions changes nothing, but a different one per frustum does."""
    tfe = make_encoder(rope=None).tfe
    counts = torch.tensor([3, 5, 2])
    i_unique, i_inv = torch.tensor([17, 18, 34]), torch.repeat_interleave(torch.arange(3), counts)
    pc, positions = torch.randn(10, 6), torch.randn(10, 3)
    kwargs = {"pc": pc, "i_unique": i_unique, "i_inv": i_inv, "counts": counts}
    out = tfe(**kwargs, positions_neighbors=positions)
    shift = torch.tensor([[0.3, -0.2, 1.7]])
    torch.testing.assert_close(tfe(**kwargs, positions_neighbors=positions + shift), out, atol=1e-4, rtol=1e-4)
    moved = tfe(**kwargs, positions_neighbors=positions + shift * i_inv[:, None])
    assert not torch.allclose(moved[i_unique], out[i_unique], atol=1e-3)


def test_neighbor_blocks_alone_need_no_frame_of_the_frustum():
    """Ensure that without a 'frustum' block nothing is computed for one, neither its rotation nor its frame (x, y)."""
    encoder = make_encoder(scope=["neighbors"] * 3, rope=None)
    pc = random_point_cloud()
    rotation, scopes = encoder.tfe._rotation, []
    encoder.tfe._rotation = lambda scope, *args: scopes.append(scope) or rotation(scope, *args)
    assert torch.isfinite(encoder([pc])).all()
    assert scopes == ["neighbors"]

    positions = encoder.rope_positions(pc, encoder.get_frustum_index(pc), ROPE_NEIGHBORS)
    encoder.channels_in = encoder.channels_in[2:]
    without_xy = pc[:, 2:]
    i_frustum = encoder.get_frustum_index(without_xy)
    assert torch.equal(encoder.rope_positions(without_xy, i_frustum, ROPE_NEIGHBORS), positions)


def test_checkpointing_and_point_cap_give_the_same_gradients():
    """Ensure that recomputing the blocks repeats the mixed scopes, with a point cap, dropout and an empty cloud."""
    batch = [random_point_cloud(600), random_point_cloud(0)]
    results = []
    for checkpointing in (False, True):
        encoder = make_encoder(checkpointing=checkpointing, max_points_per_frustum=4, dropout=0.2).train()
        torch.manual_seed(1)
        features, anchors = encoder.forward_with_radial(batch)
        (features.square().sum() + anchors.sum()).backward()
        results.append([features, anchors, *(p.grad for p in encoder.parameters())])
    for stored, recomputed in zip(*results, strict=True):
        torch.testing.assert_close(stored, recomputed)
        assert torch.isfinite(stored).all()


def test_scopes_keep_the_parameters_and_the_default():
    """Ensure that checkpoints load with and without neighbor blocks, and that 'frustum' everywhere is the default."""
    pc = random_point_cloud()
    default = make_encoder(scope=None, rope_neighbors=None)
    explicit = make_encoder(scope=["frustum"] * 3, rope_neighbors=None)
    neighbors = make_encoder()
    assert {k: v.shape for k, v in default.state_dict().items()} == {
        k: v.shape for k, v in neighbors.state_dict().items()
    }
    neighbors.load_state_dict(default.state_dict())
    assert torch.equal(default([pc]), explicit([pc]))
    assert not torch.allclose(default([pc]), neighbors([pc]), atol=1e-3)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"scope": ["frustum", "neighbors"]}, "for each of the 3 encoder blocks"),
        ({"scope": []}, "for each of the 3 encoder blocks"),
        ({"scope": ["frustum", "grid", "frustum"]}, "must name 'frustum' or 'neighbors'"),
        ({"rope_neighbors": None}, "set rope_neighbors"),
        ({"scope": None}, "rope_neighbors has no effect"),
        ({"scope": ["neighbors"] * 3}, "rope has no effect"),
        ({"scope": None, "rope_neighbors": None, "neighbor_offsets": [[0, 0]]}, "neighbor_offsets has no effect"),
        ({"neighbor_offsets": []}, "need the cell itself"),
        ({"neighbor_offsets": [[0, 0], [0, 1]]}, "must be symmetric"),
        ({"rope_neighbors": ROPE}, "cannot use longitudinal"),
        ({"rope_neighbors": [ConfigRotaryAxis(axis="azimuthal", wavelengths=[0.01309])]}, "use 0.0130899694"),
        ({"rope_neighbors": [ConfigRotaryAxis(axis="range", wavelengths=[1.0])]}, "Invalid rotary axis range"),
        ({"fov_azi_deg": (-90, 90)}, "needs a full circle in azimuth"),
    ],
)
def test_configs_without_a_meaning_are_refused(kwargs, message):
    """Ensure that a scope or an encoding that cannot work is refused with what to change."""
    with pytest.raises((AssertionError, ValueError), match=message):
        make_encoder(**kwargs)
