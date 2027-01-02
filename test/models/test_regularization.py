from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models.resnet import Bottleneck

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
from point_frustums.models.necks.spherical_coos_fpn import FPN, BottleneckRangeImage
from point_frustums.models.point_frustums import PointFrustums, PointFrustumsModel
from point_frustums.models.point_pillars import PointPillars, PointPillarsModel
from point_frustums.models.training.ema import EMAMixin, ModelEMA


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

    for bad_wd in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay"):
            _make_runtime(optimizer=opt_name, weight_decay=bad_wd)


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

    # Simulate an optimizer step modifying a live parameter (global_step advances from 0 -> 1)
    first_param = next(p for p in rt.model.parameters() if p.is_floating_point())
    orig_val = first_param.detach().clone()
    with torch.no_grad():
        first_param.add_(10.0)
    live_val = first_param.detach().clone()
    rt._ema.update(rt.model)  # pylint: disable=protected-access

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

    # Loading in Lightning's real order (on_load_checkpoint BEFORE load_state_dict) restores both live and EMA
    rt_loaded = _make_runtime(ema_decay=0.99)
    rt_loaded.on_load_checkpoint(ckpt)
    rt_loaded.load_state_dict(ckpt["state_dict"])
    loaded_param = dict(rt_loaded.model.named_parameters())[first_name]
    torch.testing.assert_close(loaded_param, live_val)
    rt_loaded.use_ema_weights()
    torch.testing.assert_close(loaded_param, ema_val)

    # Loading a legacy checkpoint without "ema" in Lightning's real order builds shadow from checkpoint["state_dict"]
    rt_legacy = _make_runtime(ema_decay=0.99)
    rt_legacy.on_load_checkpoint({"state_dict": ckpt["state_dict"], "Annotations": ann.serialize()})
    rt_legacy.load_state_dict(ckpt["state_dict"])
    rt_legacy.use_ema_weights()
    torch.testing.assert_close(dict(rt_legacy.model.named_parameters())[first_name], live_val)

    with pytest.raises(ValueError, match="ema_decay"):
        _make_runtime(ema_decay=1.0)
    with pytest.raises(ValueError, match="ema_decay"):
        _make_runtime(ema_decay=-0.1)


def test_point_pillars_checkpoint_hooks_roundtrip():
    """Ensure that PointPillars can save and load checkpoints through its borrowed PointFrustums hooks."""
    cfg_path = Path(__file__).parents[2] / "configs" / "datasets" / "nuscenes.yaml"
    ann = Annotations(**yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["init_args"]["dataset"]["annotations"])
    pp = PointPillars(
        model=PointPillarsModel(
            n_cells=16,
            extent=16.0,
            n_channels_pillars=8,
            channels=[8, 8],
            n_convs=[1, 1],
            strides=[1, 2],
            n_up=8,
            n_classes=ann.n_classes,
            n_attributes=ann.n_attributes,
        ),
        predictions=Predictions(),
        logging=Logging(),
    )
    pp._annotations = ann  # pylint: disable=protected-access
    ckpt: dict = {"state_dict": pp.state_dict()}
    pp.on_save_checkpoint(ckpt)
    assert "Annotations" in ckpt
    assert "ema" not in ckpt

    pp2 = PointPillars(model=pp.model, predictions=Predictions(), logging=Logging())
    pp2.on_load_checkpoint(ckpt)
    assert pp2._annotations.n_classes == ann.n_classes  # pylint: disable=protected-access


def test_bottleneck_range_image_matches_torchvision_when_drop_path_zero():
    """Ensure that BottleneckRangeImage.forward with drop_path=0 matches torchvision Bottleneck.forward."""
    block = BottleneckRangeImage(inplanes=16, planes=4, norm_layer=lambda c: nn.GroupNorm(4, c), drop_path=0.0).eval()
    x = torch.randn(2, 16, 8, 12)
    with torch.no_grad():
        torch.testing.assert_close(block(x), Bottleneck.forward(block, x))


class _TinyEMAModule(EMAMixin, pl.LightningModule):
    """Minimal LightningModule exercising EMAMixin and PointFrustums' weight_decay/checkpoint hooks in a real Trainer."""

    def __init__(self, *, ema_decay: float = 0.9, weight_decay: float = 0.01, lr: float = 0.5):
        super().__init__()
        self.model = nn.Linear(2, 1, bias=False)
        self.lr = lr
        self.lr_schedule = "constant"
        self.warmup_steps = 0
        self.optimizer_name = "adamw"
        self.weight_decay = weight_decay
        self._init_ema(ema_decay)
        self.val_weights_seen: list[torch.Tensor] = []

    def _warmup_factor(self, step: int) -> float:
        return 1.0

    def _define_metrics(self) -> None:
        pass

    configure_optimizers = PointFrustums.configure_optimizers
    on_train_start = PointFrustums.on_train_start

    def training_step(self, batch, batch_idx):
        x, y = batch
        return ((self.model(x) - y) ** 2).mean()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self._ema_update_after_step()

    def validation_step(self, batch, batch_idx):
        self.val_weights_seen.append(self.model.weight.detach().clone())

    def on_save_checkpoint(self, checkpoint):
        self._ema_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        self._ema_load_checkpoint(checkpoint)


def test_ema_trainer_step_sync_accumulation_and_fit_start_callback():
    """Ensure that EMA resets after on_fit_start callbacks and updates strictly after optimizer.step under grad accum."""
    init_value = 7.0

    class _SetWeights(pl.Callback):
        def on_fit_start(self, trainer, pl_module):
            with torch.no_grad():
                pl_module.model.weight.fill_(init_value)

    ds = TensorDataset(torch.ones(4, 2), torch.zeros(4, 1))
    loader = DataLoader(ds, batch_size=2)
    mod = _TinyEMAModule(ema_decay=0.9, lr=0.1)
    with torch.no_grad():
        mod.model.weight.fill_(-99.0)
    mod._ema.reset(mod.model)  # pylint: disable=protected-access

    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        accumulate_grad_batches=2,
        num_sanity_val_steps=1,
        logger=False,
        enable_checkpointing=False,
        callbacks=[_SetWeights()],
    )
    trainer.fit(mod, loader, loader)
    # Sanity validation (index 0) must see the callback-initialized weight (7.0), not the pre-callback -99.0
    torch.testing.assert_close(mod.val_weights_seen[0], torch.full((1, 2), init_value))
    # 2 batches with accumulate_grad_batches=2 -> exactly 1 optimizer step and 1 EMA update
    assert mod._ema.num_updates == 1  # pylint: disable=protected-access
    # Post-epoch validation (index 1) must already incorporate step 1 (strictly different from init_value)
    assert not torch.allclose(mod.val_weights_seen[1], torch.full((1, 2), init_value))
    assert torch.allclose(mod.val_weights_seen[1], mod._ema.shadow["weight"])  # pylint: disable=protected-access


def test_ema_trainer_validate_legacy_checkpoint_and_weight_decay_resume(tmp_path):
    """Ensure that Trainer.validate on a legacy ckpt uses loaded weights (not random init) and resume updates wd."""
    ds = TensorDataset(torch.ones(2, 2), torch.zeros(2, 1))
    loader = DataLoader(ds, batch_size=2)

    # Train and save a legacy checkpoint (ema_decay=0.0, weight_decay=0.01)
    legacy = _TinyEMAModule(ema_decay=0.0, weight_decay=0.01, lr=0.1)
    with torch.no_grad():
        legacy.model.weight.fill_(3.25)
    ckpt_path = tmp_path / "legacy.ckpt"
    trainer1 = pl.Trainer(accelerator="cpu", max_epochs=1, logger=False, enable_checkpointing=False)
    trainer1.fit(legacy, loader)
    saved_weight = legacy.model.weight.detach().clone()
    trainer1.save_checkpoint(ckpt_path)

    # Validate legacy checkpoint with ema_decay=0.99: must evaluate saved_weight, NOT random init
    eval_mod = _TinyEMAModule(ema_decay=0.99, weight_decay=0.01)
    with torch.no_grad():
        eval_mod.model.weight.fill_(-50.0)
    pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False).validate(
        eval_mod, loader, ckpt_path=ckpt_path
    )
    torch.testing.assert_close(eval_mod.val_weights_seen[0], saved_weight)

    # Resume with a new weight_decay=0.05: optimizer param groups must pick up 0.05
    resumed = _TinyEMAModule(ema_decay=0.99, weight_decay=0.05, lr=0.1)
    trainer2 = pl.Trainer(accelerator="cpu", max_epochs=2, logger=False, enable_checkpointing=False)
    trainer2.fit(resumed, loader, ckpt_path=ckpt_path)
    assert all(pytest.approx(0.05) == g["weight_decay"] for g in trainer2.optimizers[0].param_groups)


def test_ema_trainer_model_checkpoint_save_and_resume(tmp_path):
    """Ensure that Trainer + ModelCheckpoint saves live/EMA weights cleanly and resuming continues EMA without reset."""
    ds = TensorDataset(torch.ones(2, 2), torch.zeros(2, 1))
    loader = DataLoader(ds, batch_size=2)
    ckpt_cb = pl.callbacks.ModelCheckpoint(dirpath=tmp_path, filename="ep", save_last=True)

    mod = _TinyEMAModule(ema_decay=0.9, lr=0.2)
    with torch.no_grad():
        mod.model.weight.fill_(2.0)
    mod._ema.reset(mod.model)  # pylint: disable=protected-access

    trainer1 = pl.Trainer(accelerator="cpu", max_epochs=1, logger=False, callbacks=[ckpt_cb], num_sanity_val_steps=0)
    trainer1.fit(mod, loader, loader)
    live_ep1 = mod.model.weight.detach().clone()
    ema_ep1 = mod._ema.shadow["weight"].detach().clone()  # pylint: disable=protected-access
    assert mod._ema.num_updates == 1  # pylint: disable=protected-access
    assert not torch.allclose(live_ep1, ema_ep1)

    saved = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    torch.testing.assert_close(saved["state_dict"]["model.weight"], live_ep1)
    torch.testing.assert_close(saved["ema"]["shadow"]["weight"], ema_ep1)
    assert saved["ema"]["num_updates"] == 1

    # Resume for epoch 2: on_fit_start must NOT reset num_updates, and step 2 must advance num_updates to 2
    resumed = _TinyEMAModule(ema_decay=0.9, lr=0.2)
    trainer2 = pl.Trainer(
        accelerator="cpu", max_epochs=2, logger=False, enable_checkpointing=False, num_sanity_val_steps=0
    )
    trainer2.fit(resumed, loader, loader, ckpt_path=tmp_path / "last.ckpt")
    assert resumed._ema.num_updates == 2  # pylint: disable=protected-access
    assert resumed._ema_last_step == 2  # pylint: disable=protected-access
    assert not torch.allclose(resumed._ema.shadow["weight"], ema_ep1)  # pylint: disable=protected-access


def test_point_pillars_weight_decay_and_ema_checkpoint_roundtrip():
    """Ensure that PointPillars wires weight_decay to the optimizer and supports EMA swap and checkpoint round-trip."""
    cfg_path = Path(__file__).parents[2] / "configs" / "datasets" / "nuscenes.yaml"
    ann = Annotations(**yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["init_args"]["dataset"]["annotations"])

    def _make_pp(weight_decay: float = 0.03, ema_decay: float = 0.9, optimizer: str = "muon") -> PointPillars:
        m = PointPillarsModel(
            n_cells=16,
            extent=10.0,
            n_channels_pillars=8,
            channels=[8, 8],
            n_convs=[1, 1],
            strides=[1, 2],
            n_up=8,
            n_classes=10,
            n_attributes=8,
            n_rotations=2,
        )
        pp = PointPillars(
            model=m,
            predictions=Predictions(),
            logging=Logging(),
            lr=1e-3,
            lr_schedule="constant",
            optimizer=optimizer,
            weight_decay=weight_decay,
            ema_decay=ema_decay,
        )
        pp._annotations = ann  # pylint: disable=protected-access
        return pp

    for opt_name in ("muon", "adamw"):
        pp = _make_pp(weight_decay=0.03, ema_decay=0.0, optimizer=opt_name)
        cfg = pp.configure_optimizers()
        opt = cfg["optimizer"]
        assert all(pytest.approx(0.03) == g["weight_decay"] for g in opt.param_groups)

    for bad_wd in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay"):
            _make_pp(weight_decay=bad_wd)
    with pytest.raises(ValueError, match="ema_decay"):
        _make_pp(ema_decay=1.0)

    pp = _make_pp(weight_decay=0.03, ema_decay=0.9)
    with torch.no_grad():
        pp.model.pillars.linear.weight.fill_(1.0)
    pp._ema.reset(pp.model)  # pylint: disable=protected-access
    with torch.no_grad():
        pp.model.pillars.linear.weight.fill_(3.0)
    pp._ema.update(pp.model)  # pylint: disable=protected-access

    live_w = pp.model.pillars.linear.weight.detach().clone()
    ema_w = pp._ema.shadow["pillars.linear.weight"].detach().clone()  # pylint: disable=protected-access
    assert not torch.allclose(live_w, ema_w)

    pp.on_validation_start()
    torch.testing.assert_close(pp.model.pillars.linear.weight, ema_w)
    # Saving during validation swap still persists live weights in state_dict and EMA in checkpoint["ema"]
    ckpt = {"state_dict": {f"model.{k}": v.clone() for k, v in pp.model.state_dict().items()}}
    pp.on_save_checkpoint(ckpt)
    torch.testing.assert_close(ckpt["state_dict"]["model.pillars.linear.weight"], live_w)
    torch.testing.assert_close(ckpt["ema"]["shadow"]["pillars.linear.weight"], ema_w)
    pp.on_validation_end()
    torch.testing.assert_close(pp.model.pillars.linear.weight, live_w)

    restored = _make_pp(weight_decay=0.03, ema_decay=0.9)
    restored.on_load_checkpoint(ckpt)
    torch.testing.assert_close(restored._ema.shadow["pillars.linear.weight"], ema_w)  # pylint: disable=protected-access
