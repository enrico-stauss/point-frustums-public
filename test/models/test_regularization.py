from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.config_dataclasses.fpn import ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigVectorize,
    DecoratorFunction,
    Logging,
    Loss,
    Losses,
    Predictions,
    TargetAssignment,
)
from point_frustums.models.backbones import PointFrustumsBackbone
from point_frustums.models.backbones.frustum_encoder import FrustumEncoder
from point_frustums.models.drop_path import DropPath
from point_frustums.models.heads import PointFrustumsHead
from point_frustums.models.necks import PointFrustumsNeck
from point_frustums.models.necks.spherical_coos_fpn import FPN
from point_frustums.models.point_frustums import PointFrustums, PointFrustumsModel
from point_frustums.models.training.ema import ModelEMA


def _make_runtime(
    *,
    optimizer: str = "muon",
    weight_decay: float = 0.01,
    ema_decay: float = 0.0,
    drop_path: float = 0.0,
) -> PointFrustums:
    encoder = FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=ConfigDiscretize(
            n_splits_azi=16, n_splits_pol=8, fov_azi_deg=(-180.0, 180.0), fov_pol_deg=(80.0, 120.0)
        ),
        decorate=ConfigDecorate(
            functions=[DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29)],
            channels_out=["z", "intensity", "timestamp", "radial", "delta_azi"],
        ),
        vectorize=ConfigVectorize(layers=[16]),
        symmetrize=["max"],
        reduce=ConfigReduce(layers=[16]),
        dropout=0.0,
    )
    fpn = FPN(
        n_channels_in=16,
        n_channels_out=32,
        layers={
            "l0": ConfigFPNLayer(n_blocks=2, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False),
            "l1": ConfigFPNLayer(n_blocks=2, n_channels=8, downsampling_horizontal=True, downsampling_vertical=True),
        },
        dropout=0.0,
        drop_path=drop_path,
    )
    head = PointFrustumsHead(
        n_channels_in=32,
        layers_in=["l0", "l1"],
        n_classes=2,
        n_attributes=2,
        n_convolutions_classification=2,
        n_convolutions_regression=2,
        norm_group_size=8,
        dropout=0.0,
        drop_path=drop_path,
    )
    model = PointFrustumsModel(
        backbone=PointFrustumsBackbone(lidar=encoder),
        neck=PointFrustumsNeck(target_sensor="LIDAR_TOP", fpn=fpn),
        head=head,
    )
    return PointFrustums(
        model=model,
        target_assignment=TargetAssignment(),
        losses=Losses(
            label=Loss(weight=1.0),
            attribute=Loss(weight=1.0),
            center_radial=Loss(weight=1.0),
            center_azimuthal=Loss(weight=1.0),
            center_polar=Loss(weight=1.0),
            wlh=Loss(weight=1.0),
            orientation=Loss(weight=1.0),
            velocity=Loss(weight=1.0),
            vfl=Loss(weight=1.0),
        ),
        predictions=Predictions(),
        logging=Logging(),
        lr=1e-3,
        lr_schedule="constant",
        optimizer=optimizer,
        weight_decay=weight_decay,
        ema_decay=ema_decay,
    )


def test_drop_path_train_eval_empty_and_validation():
    """Ensure that DropPath drops whole sample branches in train mode, is an identity in eval, and validates inputs."""
    dp = DropPath(0.5)
    x = torch.ones((64, 8, 4, 4))
    dp.train()
    torch.manual_seed(0)
    y = dp(x)
    per_sample_means = y.mean(dim=(1, 2, 3))
    # Every sample is either completely zeroed or scaled by 1 / (1 - p) = 2.0
    assert ((per_sample_means == 0.0) | (per_sample_means == 2.0)).all()
    assert (per_sample_means == 0.0).any() and (per_sample_means == 2.0).any()

    dp.eval()
    assert torch.equal(dp(x), x)

    empty = torch.zeros((0, 8, 4, 4))
    dp.train()
    assert dp(empty).shape == (0, 8, 4, 4)

    with pytest.raises(ValueError, match="drop_prob"):
        DropPath(-0.1)
    with pytest.raises(ValueError, match="drop_prob"):
        DropPath(1.0)


def test_drop_path_in_fpn_and_head_keeps_state_dict_and_affects_train():
    """Ensure that drop_path in FPN and Head adds no state_dict keys, is deterministic in eval, and varies in train."""
    rt_off = _make_runtime(drop_path=0.0)
    rt_on = _make_runtime(drop_path=0.5)
    assert set(rt_off.state_dict().keys()) == set(rt_on.state_dict().keys())
    rt_on.load_state_dict(rt_off.state_dict())

    x = torch.randn(4, 16, 8, 16)
    rt_off.eval()
    rt_on.eval()
    with torch.no_grad():
        out_off = rt_off.model.head(rt_off.model.neck.fpn(x))
        out_on = rt_on.model.head(rt_on.model.neck.fpn(x))
    torch.testing.assert_close(out_off["class"]["l0"], out_on["class"]["l0"])

    rt_on.train()
    torch.manual_seed(1)
    out_a = rt_on.model.head(rt_on.model.neck.fpn(x))["center"]["l0"]
    torch.manual_seed(2)
    out_b = rt_on.model.head(rt_on.model.neck.fpn(x))["center"]["l0"]
    assert not torch.allclose(out_a, out_b)


@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_weight_decay_config_reaches_optimizer(opt_name: str):
    """Ensure that PointFrustums passes weight_decay to both MuonAdamW and AdamW and rejects negative values."""
    rt = _make_runtime(optimizer=opt_name, weight_decay=0.04)
    opt = rt.configure_optimizers()["optimizer"]
    assert all(pytest.approx(0.04) == g["weight_decay"] for g in opt.param_groups)

    with pytest.raises(ValueError, match="weight_decay"):
        _make_runtime(optimizer=opt_name, weight_decay=-0.01)


def test_model_ema_update_swap_restore_and_checkpoint_roundtrip():
    """Ensure that ModelEMA tracks shadow weights, swaps/restores live weights cleanly, and roundtrips state."""
    layer = nn.Linear(4, 2)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.fill_(0.0)
    ema = ModelEMA(layer, decay=0.9)
    assert ema.num_updates == 0

    with torch.no_grad():
        layer.weight.fill_(3.0)
    ema.update(layer)
    # First update uses warmed-up decay (1 + 1) / (10 + 1) = 2 / 11
    expected = 1.0 * (2.0 / 11.0) + 3.0 * (9.0 / 11.0)
    torch.testing.assert_close(ema.shadow["weight"], torch.full_like(layer.weight, expected))

    ema.apply(layer)
    assert ema.is_applied
    torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, expected))
    ema.restore(layer)
    assert not ema.is_applied
    torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, 3.0))

    state = ema.state_dict()
    ema2 = ModelEMA(nn.Linear(4, 2), decay=0.9)
    ema2.load_state_dict(state)
    assert ema2.num_updates == 1
    torch.testing.assert_close(ema2.shadow["weight"], ema.shadow["weight"])


def test_point_frustums_ema_lifecycle_and_checkpoint_safety():
    """Ensure that PointFrustums EMA keeps state_dict keys unchanged, saves live weights, and handles legacy ckpts."""
    rt_no_ema = _make_runtime(ema_decay=0.0)
    rt = _make_runtime(ema_decay=0.99)
    cfg_path = Path(__file__).parents[2] / "configs" / "datasets" / "nuscenes.yaml"
    ann = Annotations(**yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["init_args"]["dataset"]["annotations"])
    rt._annotations = ann  # pylint: disable=protected-access
    assert set(rt.state_dict().keys()) == set(rt_no_ema.state_dict().keys())

    # Simulate an optimizer step modifying a live parameter
    first_param = next(p for p in rt.model.parameters() if p.is_floating_point())
    orig_val = first_param.detach().clone()
    with torch.no_grad():
        first_param.add_(10.0)
    live_val = first_param.detach().clone()
    rt.on_before_zero_grad(None)

    # Validation swaps in EMA weights (strictly between orig_val and live_val)
    rt.on_validation_start()
    ema_val = first_param.detach().clone()
    assert not torch.allclose(ema_val, live_val)
    assert not torch.allclose(ema_val, orig_val)

    # Even if a checkpoint is saved while EMA weights are applied, state_dict keeps live weights
    ckpt = {"state_dict": {k: v.clone() for k, v in rt.state_dict().items()}}
    rt.on_save_checkpoint(ckpt)
    first_name = next(n for n, p in rt.model.named_parameters() if p.is_floating_point())
    torch.testing.assert_close(ckpt["state_dict"][f"model.{first_name}"], live_val)
    torch.testing.assert_close(ckpt["ema"]["shadow"][first_name], ema_val)

    rt.on_validation_end()
    torch.testing.assert_close(first_param, live_val)

    # Loading into a fresh model restores both live and EMA weights; use_ema_weights switches to EMA (analysis path)
    rt_loaded = _make_runtime(ema_decay=0.99)
    rt_loaded.load_state_dict(ckpt["state_dict"])
    rt_loaded.on_load_checkpoint(ckpt)
    loaded_param = dict(rt_loaded.model.named_parameters())[first_name]
    torch.testing.assert_close(loaded_param, live_val)
    rt_loaded.use_ema_weights()
    torch.testing.assert_close(loaded_param, ema_val)

    # Loading a legacy checkpoint without "ema" resets EMA shadow to the loaded live weights
    rt_legacy = _make_runtime(ema_decay=0.99)
    rt_legacy.load_state_dict(ckpt["state_dict"])
    rt_legacy.on_load_checkpoint({"state_dict": ckpt["state_dict"], "Annotations": ann.serialize()})
    rt_legacy.use_ema_weights()
    torch.testing.assert_close(dict(rt_legacy.model.named_parameters())[first_name], live_val)

    with pytest.raises(ValueError, match="ema_decay"):
        _make_runtime(ema_decay=1.0)
    with pytest.raises(ValueError, match="ema_decay"):
        _make_runtime(ema_decay=-0.1)
