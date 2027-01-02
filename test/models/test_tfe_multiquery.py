import math

import pytest
import torch

from point_frustums.config_dataclasses.fpn import ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigRotaryAxis,
    ConfigTransformerFrustumEncoder,
    ConfigVectorize,
    DecoratorFunction,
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
from point_frustums.models.necks.spherical_coos_fpn import FPN
from point_frustums.models.point_frustums import PointFrustums, PointFrustumsModel


def _make_slim_tfe_encoder(n_pol: int = 8, n_azi: int = 16, n_queries: int = 2, pooling=None) -> FrustumEncoder:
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
        vectorize=ConfigVectorize(layers=[]),
        symmetrize=[],
        reduce=ConfigReduce(layers=[32 * n_queries]),
        transformer_frustum_encoder=ConfigTransformerFrustumEncoder(
            n_channels_embedding=32,
            n_channels_projection=32,
            n_heads=2,
            attention_windows=[(1, 1), (1, 1), (1, 1)],
            max_points_per_frustum=64,
            forward_expansion=2,
            dropout=0.0,
            checkpointing=False,
            zero_init_residual=True,
            qk_norm=True,
            pooling=pooling,
            n_queries=n_queries,
            rope=[
                ConfigRotaryAxis(axis="longitudinal", wavelengths=[0.25, 1.0, 4.0], std=1.0),
                ConfigRotaryAxis(axis="lateral", wavelengths=[0.02, 0.1, 0.5], std=1.0),
                ConfigRotaryAxis(axis="timestamp", wavelengths=[0.2, 1.0], std=0.1445),
            ],
        ),
        dropout=0.0,
    )


def _make_point_cloud(xyz: torch.Tensor) -> torch.Tensor:
    sph = cart_to_sph_torch(xyz)
    pc = torch.zeros((xyz.shape[0], 8), dtype=torch.float32)
    pc[:, 0:3] = xyz
    pc[:, 5] = (sph[:, 0] - 13.51) / 12.9925
    pc[:, 6] = sph[:, 1]
    pc[:, 7] = sph[:, 2]
    pc[:, 2] = (pc[:, 2] + 0.6121) / 2.1382
    return pc


def test_multiquery_tfe_shapes_and_near_query_bias():
    """Ensure that each query adds its channels, and that query 0 prefers the near one of two surfaces."""
    torch.manual_seed(0)
    enc = _make_slim_tfe_encoder(n_pol=8, n_azi=16, n_queries=2)
    assert enc.n_channels["squashed"] == 64
    assert enc.tfe.decoder.shape == (8, 2, 32)
    assert enc.tfe.query_depth_scale is not None

    # Two points in the exact same frustum at r=10m and r=40m
    pts_sph = torch.tensor(
        [
            [10.0, math.radians(95.0), math.radians(10.0)],
            [40.0, math.radians(95.0), math.radians(10.0)],
        ],
        dtype=torch.float32,
    )
    pc = _make_point_cloud(sph_to_cart_torch(pts_sph))
    feats, r_map = enc.forward_with_radial([pc])
    assert feats.shape == (1, 64, 8, 16)
    assert r_map.shape == (1, 1, 8, 16)
    # Query 0 has negative depth bias (-0.5), so its weighted radial estimate is pulled closer to 10m than the midpoint 25m
    r_val = r_map[r_map > 0].item()
    assert 10.0 <= r_val < 20.0


def test_single_query_tfe_keeps_legacy_decoder_shape():
    """Ensure that a single query keeps the parameters of the checkpoints from before n_queries."""
    enc = _make_slim_tfe_encoder(n_pol=8, n_azi=16, n_queries=1)
    assert enc.tfe.decoder.shape == (8, 32)
    assert enc.tfe.query_depth_scale is None


@pytest.mark.parametrize("n_queries", [1, 2])
def test_point_cloud_without_points_in_view_gives_zero_anchor(n_queries):
    """Ensure that a batch with an empty point cloud encodes, with the same features in every column and no anchor."""
    enc = _make_slim_tfe_encoder(n_queries=n_queries)
    feats, r_map = enc.forward_with_radial([_make_point_cloud(torch.zeros((0, 3)))])
    assert feats.shape == (1, 32 * n_queries, 8, 16)
    assert torch.isfinite(feats).all()
    assert torch.equal(feats, feats[..., :1].expand_as(feats))
    assert torch.equal(r_map, torch.zeros((1, 1, 8, 16)))


def test_pooled_tfe_encodes_and_anchors_at_the_closest_point():
    """Ensure that the encoder with pooling instead of row queries runs, its anchor being the closest point."""
    enc = _make_slim_tfe_encoder(n_queries=1, pooling=["max"])
    pts_sph = torch.tensor([[10.0, math.radians(95.0), 0.1], [40.0, math.radians(95.0), 0.1]])
    pc = _make_point_cloud(sph_to_cart_torch(pts_sph))
    feats, r_map = enc.forward_with_radial([pc])
    assert torch.equal(enc([pc]), feats)
    assert torch.allclose(r_map[r_map > 0], torch.tensor([10.0]), atol=1e-4)


def test_several_queries_with_pooling_are_refused():
    """Ensure that n_queries is refused with pooling, where it would have no effect."""
    with pytest.raises(AssertionError, match="unset one of them"):
        _make_slim_tfe_encoder(n_queries=2, pooling=["max"])


def test_tfe_radial_anchor_is_differentiable_through_center_loss():
    """Ensure that the radial center loss reaches the readout of the encoder through the anchor."""
    torch.manual_seed(0)
    enc = _make_slim_tfe_encoder(n_pol=8, n_azi=16, n_queries=2)
    layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=True, downsampling_vertical=True),
    }
    fpn = FPN(n_channels_in=64, n_channels_out=64, layers=layers, dropout=0.0, depth_aware=True)
    head = PointFrustumsHead(
        n_channels_in=64,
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
        radial_anchor="tfe",
    )
    runtime = PointFrustums(
        model=model,
        target_assignment=TargetAssignment(),
        losses=Losses(label=Loss(), attribute=Loss(), vfl=Loss()),
        predictions=Predictions(score_vfl_factor=0.0, score_threshold=0.01),
        logging=Logging(),
    )

    pts_sph = torch.stack(
        [
            torch.linspace(8.0, 45.0, 64),
            torch.linspace(math.radians(82.0), math.radians(118.0), 64),
            torch.linspace(math.radians(-175.0), math.radians(175.0), 64),
        ],
        dim=-1,
    )
    pc = _make_point_cloud(sph_to_cart_torch(pts_sph))
    out = model(lidar={"LIDAR_TOP": [pc]})
    assert "radial_anchor" in out
    flat = runtime._flatten_output_channels_last(out)

    # Supervise center loss on a foreground feature with a non-zero radial anchor and verify gradients reach TFE readout
    fg_idx = torch.nonzero(flat["radial_anchor"][0, :, 0] > 0, as_tuple=False)[:2, 0]
    assert fg_idx.numel() > 0
    target_center = sph_to_cart_torch(
        torch.stack(
            [
                torch.full((fg_idx.numel(),), 20.0),
                runtime.feature_vectors_angular_centers[fg_idx, 0],
                runtime.feature_vectors_angular_centers[fg_idx, 1],
            ],
            dim=-1,
        )
    )
    losses = runtime._loss_center(
        predictions_center_fg=flat["center"][0, fg_idx, :],
        foreground_idx=fg_idx,
        targets_center=[target_center],
        targets_indices_fg=[torch.arange(fg_idx.numel())],
        radial_anchor_fg=flat["radial_anchor"][0, fg_idx, :],
    )
    losses["center_radial"].backward()
    assert enc.tfe.decoder.grad is not None and torch.isfinite(enc.tfe.decoder.grad).all()
    assert enc.tfe.query_depth_scale.grad is not None
    assert enc.tfe.kv_cross_attention.weight.grad is not None
