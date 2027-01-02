"""The TFE with attention to the neighboring frustums (neighbor_offsets)."""

import math

import pytest
import torch
from jsonargparse import ArgumentParser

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
from point_frustums.ops.segment_attention import NEIGHBORS_3X3

N_AZI, N_POL = 16, 6
DELTA_AZI, DELTA_POL = 2 * math.pi / N_AZI, math.radians(60) / N_POL
ROPE = [
    ConfigRotaryAxis(axis="azimuthal", wavelengths=[DELTA_AZI, 4 * DELTA_AZI]),
    ConfigRotaryAxis(axis="polar", wavelengths=[DELTA_POL]),
    ConfigRotaryAxis(axis="radial", wavelengths=[4.0], std=10.0),
]


def make_encoder(neighbor_offsets=NEIGHBORS_3X3, rope=ROPE, fov_azi_deg=(-180, 180), **tfe):
    """An encoder whose attention branches contribute from the start (no zero initialization)."""
    torch.manual_seed(0)
    options = {"n_encoders": 2, "zero_init_residual": False, "dropout": 0.0, "n_queries": 2} | tfe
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
            rope=rope,
            neighbor_offsets=neighbor_offsets,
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


HORIZ_3 = [[0, -1], [0, 0], [0, 1]]
HORIZ_5 = [[0, d] for d in range(-2, 3)]


@pytest.mark.parametrize("neighbor", [(1, 2), (N_AZI - 1, 1), (N_AZI - 1, 3)])
@pytest.mark.parametrize(
    "offsets, n_encoders, total_reach",
    [
        (None, 2, (0, 0)),
        (NEIGHBORS_3X3, 2, (2, 2)),
        (HORIZ_5, 2, (0, 4)),
        ([None, HORIZ_3], 2, (0, 1)),
        ([None, HORIZ_3, HORIZ_3], 3, (0, 2)),
        ([None, HORIZ_3, HORIZ_5], 3, (0, 3)),
        ([[[0, 0]], NEIGHBORS_3X3], 2, (1, 1)),
    ],
)
def test_every_block_attends_to_the_neighbors(neighbor, offsets, n_encoders, total_reach):
    """Ensure that a point affects exactly the frustums within the cumulative reach of all blocks."""
    # Every frustum has two points, the last point of the cloud is the one that changes
    column, row = torch.meshgrid(torch.arange(N_AZI), torch.arange(N_POL), indexing="ij")
    cells = torch.stack((column.flatten(), row.flatten()), 1).repeat(2, 1)
    cells = torch.cat((cells, torch.tensor([neighbor])))
    pc = make_point_cloud(cells[:, 0], cells[:, 1])
    changed = pc.clone()
    changed[-1, 3] += 1.0  # The intensity, so that the point stays where it is

    encoder = make_encoder(neighbor_offsets=offsets, n_encoders=n_encoders).double()
    difference = (encoder([pc.double()]) - encoder([changed.double()]))[0].abs().amax(0)  # [H, W]
    d_column = (torch.arange(N_AZI) - neighbor[0]).abs()
    near_column = torch.minimum(d_column, N_AZI - d_column) <= total_reach[1]
    near = near_column & ((torch.arange(N_POL) - neighbor[1]).abs() <= total_reach[0])[:, None]
    assert (difference[near] > 0).all()
    assert (difference[~near] == 0).all()


@pytest.mark.parametrize(
    "offsets, n_encoders",
    [
        (NEIGHBORS_3X3, 2),
        ([None, HORIZ_3, HORIZ_5], 3),
    ],
)
def test_rotating_the_point_cloud_rotates_the_features(offsets, n_encoders):
    """Ensure that a rotation by whole frustums only shifts the featuremap, so the seam is like any other place."""
    encoder = make_encoder(neighbor_offsets=offsets, n_encoders=n_encoders)
    pc = random_point_cloud()
    n_cells = 5
    rotated = pc.clone()
    azimuthal = pc[:, 7] + n_cells * DELTA_AZI
    rotated[:, 7] = torch.where(azimuthal >= math.pi, azimuthal - 2 * math.pi, azimuthal)
    r_xy = torch.hypot(pc[:, 0], pc[:, 1])
    rotated[:, 0], rotated[:, 1] = r_xy * torch.cos(rotated[:, 7]), r_xy * torch.sin(rotated[:, 7])
    torch.testing.assert_close(encoder([rotated]), encoder([pc]).roll(n_cells, dims=-1), atol=1e-4, rtol=1e-4)


def test_positions_are_compared_across_frustums():
    """Ensure that a shift of all positions changes nothing, but a different one per frustum does."""
    tfe = make_encoder().tfe
    counts = torch.tensor([3, 5, 2])
    i_unique, i_inv = torch.tensor([17, 18, 34]), torch.repeat_interleave(torch.arange(3), counts)
    pc, positions = torch.randn(10, 6), torch.randn(10, 3)
    kwargs = {"pc": pc, "i_unique": i_unique, "i_inv": i_inv, "counts": counts}
    out = tfe(**kwargs, positions=positions)
    shift = torch.tensor([[0.3, -0.2, 1.7]])
    torch.testing.assert_close(tfe(**kwargs, positions=positions + shift), out, atol=1e-4, rtol=1e-4)
    moved = tfe(**kwargs, positions=positions + shift * i_inv[:, None])
    assert not torch.allclose(moved[i_unique], out[i_unique], atol=1e-3)


def test_axes_of_input_channels_need_no_x_and_y():
    """Ensure that the frame of the frustum is only computed for the axes that are relative to it."""
    encoder, pc = make_encoder(), random_point_cloud()
    positions = encoder.rope_positions(pc, encoder.get_frustum_index(pc))
    encoder.channels_in = encoder.channels_in[2:]
    without_xy = pc[:, 2:]
    assert torch.equal(encoder.rope_positions(without_xy, encoder.get_frustum_index(without_xy)), positions)


@pytest.mark.parametrize(
    "offsets, n_encoders",
    [
        (NEIGHBORS_3X3, 2),
        ([None, HORIZ_3, HORIZ_5], 3),
    ],
)
def test_checkpointing_and_point_cap_give_the_same_gradients(offsets, n_encoders):
    """Ensure that recomputing the blocks repeats them, with a point cap, dropout and an empty cloud."""
    batch = [random_point_cloud(600), random_point_cloud(0)]
    results = []
    for checkpointing in (False, True):
        encoder = make_encoder(
            neighbor_offsets=offsets,
            n_encoders=n_encoders,
            checkpointing=checkpointing,
            max_points_per_frustum=4,
            dropout=0.2,
        ).train()
        torch.manual_seed(1)
        features, anchors = encoder.forward_with_radial(batch)
        (features.square().sum() + anchors.sum()).backward()
        results.append([features, anchors, *(p.grad for p in encoder.parameters())])
    for stored, recomputed in zip(*results, strict=True):
        torch.testing.assert_close(stored, recomputed)
        assert torch.isfinite(stored).all()


def test_each_block_gets_its_own_offsets():
    """Ensure that each encoder block receives the runs table of its own configured stencil in order."""
    encoder = make_encoder([None, HORIZ_3, NEIGHBORS_3X3], n_encoders=3)
    block, seen = encoder.tfe._encoder_block, {}  # pylint: disable=protected-access

    def record(*args):
        seen[args[3]] = args[6]
        return block(*args)

    encoder.tfe._encoder_block = record  # pylint: disable=protected-access
    encoder([random_point_cloud()])
    assert [None if seen[i] is None else seen[i].shape[1] for i in range(3)] == [None, 2, 6]


def test_neighbors_keep_the_parameters():
    """Ensure that checkpoints load across stencil layouts, repeated stencils match uniform ones, and order matters."""
    pc = random_point_cloud()
    default, own, neighbors = make_encoder(None), make_encoder([[0, 0]]), make_encoder()
    neighbors.load_state_dict(default.state_dict())
    torch.testing.assert_close(own([pc]), default([pc]), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(make_encoder([None, None])([pc]), default([pc]))
    torch.testing.assert_close(make_encoder([[[0, 0]], None])([pc]), default([pc]))
    torch.testing.assert_close(make_encoder([HORIZ_3, HORIZ_3])([pc]), make_encoder(HORIZ_3)([pc]))
    assert not torch.allclose(default([pc]), neighbors([pc]), atol=1e-3)

    local_then_nbr = make_encoder([None, HORIZ_3])
    nbr_then_local = make_encoder([HORIZ_3, None])
    nbr_then_local.load_state_dict(local_then_nbr.state_dict())
    assert not torch.allclose(local_then_nbr([pc]), nbr_then_local([pc]), atol=1e-4)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"neighbor_offsets": []}, "need the cell itself"),
        ({"neighbor_offsets": [[0, 0], [0, 1]]}, "must be symmetric"),
        ({"neighbor_offsets": [None]}, "one entry per encoder block"),
        ({"neighbor_offsets": [None, []]}, "need the cell itself"),
        ({"neighbor_offsets": [None, [[0, 0], [0, 1]]]}, "must be symmetric"),
        ({"neighbor_offsets": [[0, 0], None]}, "must be a \\(row, col\\) pair"),
        ({"rope": [ConfigRotaryAxis(axis="longitudinal", wavelengths=[1.0])]}, "cannot use longitudinal"),
        (
            {
                "neighbor_offsets": [None, NEIGHBORS_3X3],
                "rope": [ConfigRotaryAxis(axis="longitudinal", wavelengths=[1.0])],
            },
            "cannot use longitudinal",
        ),
        ({"rope": [ConfigRotaryAxis(axis="azimuthal", wavelengths=[0.01309])]}, "use 0.0130899694"),
        ({"fov_azi_deg": (-90, 90)}, "needs a full circle in azimuth"),
        ({"neighbor_offsets": [None, NEIGHBORS_3X3], "fov_azi_deg": (-90, 90)}, "needs a full circle in azimuth"),
    ],
)
def test_configs_without_a_meaning_are_refused(kwargs, message):
    """Ensure that offsets or an encoding that cannot work are refused with what to change."""
    with pytest.raises((AssertionError, ValueError), match=message):
        make_encoder(**kwargs)


def test_per_block_neighbor_offsets_cli_yaml_parsing():
    """Ensure that jsonargparse in omegaconf mode parses both uniform and per-block neighbor_offsets configs."""
    parser = ArgumentParser(parser_mode="omegaconf")
    parser.add_class_arguments(ConfigTransformerFrustumEncoder, "tfe")
    base = "tfe:\n  n_channels_embedding: 16\n  n_channels_projection: 8\n  n_encoders: 3\n"

    uniform = parser.parse_string(base + "  neighbor_offsets: [[0, -1], [0, 0], [0, 1]]\n")
    assert uniform.tfe.neighbor_offsets == [(0, -1), (0, 0), (0, 1)]

    per_block = parser.parse_string(
        base + "  neighbor_offsets:\n"
        "    - null\n"
        "    - [[0, -1], [0, 0], [0, 1]]\n"
        "    - [[0, -2], [0, -1], [0, 0], [0, 1], [0, 2]]\n"
    )
    assert per_block.tfe.neighbor_offsets == [
        None,
        [(0, -1), (0, 0), (0, 1)],
        [(0, -2), (0, -1), (0, 0), (0, 1), (0, 2)],
    ]
