import math

import torch

from point_frustums.config_dataclasses.fpn import ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    DecoratorFunction,
    ConfigDiscretize,
    ConfigReduce,
    ConfigVectorize,
    Logging,
    Loss,
    Losses,
    Predictions,
    TargetAssignment,
)
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch, sph_to_cart_torch
from point_frustums.models.backbones import PointFrustumsBackbone
from point_frustums.models.backbones.frustum_encoder import FrustumEncoder
from point_frustums.models.heads import PointFrustumsHead
from point_frustums.models.necks import PointFrustumsNeck
from point_frustums.models.necks.spherical_coos_fpn import (
    FPN,
    DepthContextBlock,
    DepthMetaKernel,
    downsample_radial_map,
    fill_radial_map,
)
from point_frustums.models.point_frustums import PointFrustums, PointFrustumsModel


def _make_encoder(n_pol: int = 8, n_azi: int = 16) -> FrustumEncoder:
    return FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=ConfigDiscretize(
            n_splits_azi=n_azi,
            n_splits_pol=n_pol,
            fov_azi_deg=(-180.0, 180.0),
            fov_pol_deg=(80.0, 120.0),
        ),
        decorate=ConfigDecorate(
            functions=[
                DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29),
                DecoratorFunction(id="distance_to_min", channel="radial", std=0.4),
            ],
            channels_out=["z", "intensity", "timestamp", "radial", "delta_azi", "delta_r_min"],
        ),
        vectorize=ConfigVectorize(layers=[16]),
        symmetrize=["max"],
        reduce=ConfigReduce(layers=[16]),
        dropout=0.0,
    )


def _make_point_cloud(xyz: torch.Tensor, normalize_z_r: bool = True) -> torch.Tensor:
    sph = cart_to_sph_torch(xyz)
    n = xyz.shape[0]
    pc = torch.zeros((n, 8), dtype=torch.float32)
    pc[:, 0:3] = xyz
    pc[:, 5] = sph[:, 0]
    pc[:, 6] = sph[:, 1]
    pc[:, 7] = sph[:, 2]
    if normalize_z_r:
        # Mimic Normalize on z and radial; x, y, polar, azimuthal remain unnormalized
        pc[:, 2] = (pc[:, 2] + 0.6121) / 2.1382
        pc[:, 5] = (pc[:, 5] - 13.51) / 12.9925
    return pc


def test_compute_radial_map_recovers_raw_meters_after_normalization():
    """Ensure that the radial map holds the closest distance in meters, although the input channels are normalized."""
    enc = _make_encoder(n_pol=8, n_azi=16)
    # Two points in the same frustum at r=10m and r=35m, plus one in another frustum at r=22m
    pts_sph = torch.tensor(
        [
            [10.0, math.radians(95.0), math.radians(10.0)],
            [35.0, math.radians(95.0), math.radians(10.0)],
            [22.0, math.radians(105.0), math.radians(-170.0)],
        ],
        dtype=torch.float32,
    )
    pc = _make_point_cloud(sph_to_cart_torch(pts_sph), normalize_z_r=True)
    r_map = enc.compute_radial_map([pc])
    assert r_map.shape == (1, 1, 8, 16)
    nonzero = r_map[r_map > 0].sort().values
    assert torch.allclose(nonzero, torch.tensor([10.0, 22.0]), atol=1e-4)


def test_fill_and_downsample_radial_map_circular_and_aligned():
    """Ensure that filling and downsampling take the closest valid neighbor, across the azimuth seam too."""
    r_map = torch.zeros((1, 1, 8, 16))
    # Place a point on the circular azimuth seam (col=0) and a farther point next to it (col=15)
    r_map[0, 0, 2, 0] = 15.0
    r_map[0, 0, 2, 15] = 40.0
    filled = fill_radial_map(r_map, steps=1)
    # Empty col=14 inherits 40.0; col=1 inherits 15.0; existing entries stay unchanged
    assert math.isclose(filled[0, 0, 2, 0].item(), 15.0)
    assert math.isclose(filled[0, 0, 2, 15].item(), 40.0)
    assert math.isclose(filled[0, 0, 2, 1].item(), 15.0)
    assert math.isclose(filled[0, 0, 2, 14].item(), 40.0)

    layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=True, downsampling_vertical=True),
    }
    maps = downsample_radial_map(r_map, layers)
    assert maps["l0"].shape == (1, 1, 8, 16)
    assert maps["l1"].shape == (1, 1, 4, 8)
    # Node (1, 0) of l1 is centered on (2, 0) of l0 and sees {15.0, 40.0} -> min is 15.0
    assert math.isclose(maps["l1"][0, 0, 1, 0].item(), 15.0)


def test_depth_blocks_zero_init_identity_and_circular_equivariance():
    """Ensure that the depth blocks start as the identity and commute with a rotation in azimuth."""
    torch.manual_seed(0)
    x = torch.randn(2, 16, 8, 16, requires_grad=True)
    r_map = torch.rand(2, 1, 8, 16) * 40.0
    r_map[r_map < 5.0] = 0.0

    ctx = DepthContextBlock(16)
    meta = DepthMetaKernel(16)
    assert torch.allclose(ctx(x, r_map), x)
    assert torch.allclose(meta(x, r_map), x)

    # After perturbing final weights, verify circular equivariance along azimuth and gradient flow
    with torch.no_grad():
        ctx.mlp[-1].weight.normal_(std=0.1)
        meta.out_proj.weight.normal_(std=0.1)

    y_ctx = ctx(x, r_map)
    y_ctx_roll = ctx(torch.roll(x, shifts=3, dims=-1), torch.roll(r_map, shifts=3, dims=-1))
    assert torch.allclose(torch.roll(y_ctx, shifts=3, dims=-1), y_ctx_roll, atol=1e-5)

    y_meta = meta(x, r_map)
    y_meta_roll = meta(torch.roll(x, shifts=3, dims=-1), torch.roll(r_map, shifts=3, dims=-1))
    assert torch.allclose(torch.roll(y_meta, shifts=3, dims=-1), y_meta_roll, atol=1e-5)

    (y_ctx.sum() + y_meta.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_point_frustums_radial_anchor_and_depth_aware_roundtrip():
    """Ensure that encoding and decoding a center with an anchor are inverse, and gradients reach the depth blocks."""
    torch.manual_seed(0)
    enc = _make_encoder(n_pol=8, n_azi=16)
    layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=True, downsampling_vertical=True),
    }
    fpn = FPN(n_channels_in=16, n_channels_out=16, layers=layers, dropout=0.0, depth_aware=True)
    head = PointFrustumsHead(
        n_channels_in=16,
        layers_in=["l0", "l1"],
        n_classes=3,
        n_attributes=2,
        n_convolutions_classification=1,
        n_convolutions_regression=1,
        share_weights=False,
        norm_group_size=8,
        dropout=0.0,
    )
    model = PointFrustumsModel(
        backbone=PointFrustumsBackbone(lidar=enc),
        neck=PointFrustumsNeck(target_sensor="LIDAR_TOP", fpn=fpn),
        head=head,
        radial_anchor=True,
    )
    runtime = PointFrustums(
        model=model,
        target_assignment=TargetAssignment(),
        losses=Losses(label=Loss(), attribute=Loss(), vfl=Loss()),
        predictions=Predictions(score_vfl_factor=0.5, score_threshold=0.01),
        logging=Logging(),
    )

    # Encode/decode roundtrip with radial anchor
    n_feat = runtime.featuremap_parametrization.total_size
    gt_sph = torch.stack(
        [
            torch.linspace(5.0, 50.0, n_feat),
            runtime.feature_vectors_angular_centers[:, 0] + 0.01,
            runtime.feature_vectors_angular_centers[:, 1] - 0.01,
        ],
        dim=-1,
    )
    anchors = torch.linspace(4.0, 48.0, n_feat).unsqueeze(-1)
    encoded = runtime._encode_center(gt_sph, radial_anchor=anchors)
    assert torch.allclose(encoded[:, 0], gt_sph[:, 0] - anchors[:, 0], atol=1e-5)
    decoded = runtime._decode_center(encoded, radial_anchor=anchors)
    assert torch.allclose(decoded, gt_sph, atol=1e-4)

    # Full forward + backward pass with radial_anchor and depth_aware
    pts_sph = torch.stack(
        [
            torch.linspace(8.0, 45.0, 64),
            torch.linspace(math.radians(82.0), math.radians(118.0), 64),
            torch.linspace(math.radians(-175.0), math.radians(175.0), 64),
        ],
        dim=-1,
    )
    pc = _make_point_cloud(sph_to_cart_torch(pts_sph), normalize_z_r=True)
    out = model(lidar={"LIDAR_TOP": [pc]})
    assert "radial_anchor" in out
    assert out["radial_anchor"]["l0"].shape == (1, 1, 8, 16)
    assert out["radial_anchor"]["l1"].shape == (1, 1, 4, 8)
    loss = sum(v.sum() for k, d in out.items() if k != "radial_anchor" for v in d.values())
    loss.backward()
    assert fpn.depth_meta.weight_mlp[0].weight.grad is not None
