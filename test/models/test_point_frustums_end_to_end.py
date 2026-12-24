"""The real PointFrustums model (encoder, FPN, head, assignment, losses, detections) at a small size on CPU"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.cli import LightningCLI
from torch.utils.data import DataLoader

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.config_dataclasses.fpn import ConfigFPNExtraLayer, ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import (
    ConfigDecorate,
    ConfigDiscretize,
    ConfigReduce,
    ConfigTransformerFrustumEncoder,
    ConfigVectorize,
    DecoratorFunction,
    Logging,
    Loss,
    Losses,
    Predictions,
    TargetAssignment,
)
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.geometry.rotation_matrix import rz_from_yaw
from point_frustums.models.backbones import PointFrustumsBackbone
from point_frustums.models.backbones.frustum_encoder import FrustumEncoder
from point_frustums.models.heads import PointFrustumsHead
from point_frustums.models.necks import PointFrustumsNeck
from point_frustums.models.necks.spherical_coos_fpn import FPN
from point_frustums.models.point_frustums import PointFrustums, PointFrustumsModel

CONFIGS = Path(__file__).parents[2] / "configs"
ANNOTATIONS = Annotations(
    **yaml.safe_load((CONFIGS / "datasets" / "nuscenes.yaml").read_text(encoding="utf-8"))["init_args"]["dataset"][
        "annotations"
    ]
)
PEDESTRIAN, CAR = (ANNOTATIONS.classes.from_name(name).value for name in ("pedestrian", "car"))
MOVING, PARKED = (ANNOTATIONS.attributes.from_name(name).value for name in ("moving", "parked"))

# The channels of each head and the size of each level (8 x 32 frustums, halved per level)
HEADS = {"class": 10, "attribute": 8, "center": 3, "wlh": 3, "orientation": 6, "velocity": 2, "vfl": 10}
LEVELS = {"l0": (8, 32), "l1": (4, 16), "l2": (2, 8)}

# Without the zero initialization of the residual branches, which gives the layers before them a zero gradient at first
TFE = ConfigTransformerFrustumEncoder(
    n_channels_embedding=16, n_channels_projection=16, n_heads=2, dropout=0.0, zero_init_residual=False
)
VARIANTS = {
    "base": {},
    "transformer": {"transformer": TFE, "symmetrize": ()},
    "transformer and max": {"transformer": TFE},
    "shared head": {"share_weights": True},
    "extra layer": {"extra_layer": True},
    "bilinear upsampling": {"upsampling_mode": "bilinear"},
}


def build(
    transformer: ConfigTransformerFrustumEncoder | None = None,
    symmetrize: tuple[str, ...] = ("max",),
    share_weights: bool = False,
    extra_layer: bool = False,
    upsampling_mode: str = "aligned",
) -> dict:
    """The arguments of a small PointFrustums; the assignment and the losses as in configs/models/point_frustums.yaml"""
    encoder = FrustumEncoder(
        channels_in=["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"],
        discretize=ConfigDiscretize(n_splits_azi=32, n_splits_pol=8, fov_azi_deg=(-180, 180), fov_pol_deg=(70, 110)),
        decorate=ConfigDecorate(
            functions=[
                DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29),
                DecoratorFunction(id="relative_angle", channel="polar", std=0.29),
                DecoratorFunction(id="distance_to_mean_local", channel="x", std=3.5),
                DecoratorFunction(id="distance_to_min", channel="radial", std=0.4),
            ],
            channels_out=["z", "radial", "delta_azi", "delta_pol", "delta_longitudinal", "delta_r_min"],
        ),
        vectorize=ConfigVectorize(layers=[16]),
        symmetrize=symmetrize,
        reduce=ConfigReduce(layers=[16]),
        transformer_frustum_encoder=transformer,
        dropout=0.0,
    )
    down = {"downsampling_horizontal": True, "downsampling_vertical": True}
    layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, n_channels=8, **down),
    }
    extra_layers = {"l2": ConfigFPNExtraLayer(**down)} if extra_layer else {}
    fpn = FPN(
        n_channels_in=16,
        n_channels_out=16,
        layers=layers,
        extra_layers=extra_layers,
        upsampling_mode=upsampling_mode,
    )
    head = PointFrustumsHead(
        n_channels_in=16,
        layers_in=[*layers, *extra_layers],
        n_classes=ANNOTATIONS.n_classes,
        n_attributes=ANNOTATIONS.n_attributes,
        n_convolutions_classification=1,
        n_convolutions_regression=1,
        share_weights=share_weights,
        norm_group_size=8,
    )
    return {
        "model": PointFrustumsModel(
            PointFrustumsBackbone(lidar=encoder), PointFrustumsNeck(target_sensor="LIDAR_TOP", fpn=fpn), head
        ),
        "target_assignment": TargetAssignment(
            alpha=1.5,
            beta=1,
            gamma=1.2,
            max_iter=1000,
            min_k=5,
            max_k=30,
            epsilon=0.1,
            threshold=1e-3,
            upper_bound_multiplier=4.0,
            lower_bound_multiplier=1.6,
            dynamic_k="quality_mass",
            limit_positives_to_k=True,
        ),
        "losses": Losses(
            label=Loss(weight=2),
            attribute=Loss(),
            vfl=Loss(),
            center_radial=Loss(weight=2, kwargs={"beta": 0.2}),
            center_polar=Loss(kwargs={"beta": 0.05}),
            center_azimuthal=Loss(kwargs={"beta": 0.05}),
        ),
        "predictions": Predictions(score_vfl_factor=0.3, score_threshold=0.05, nms_threshold=0.4),
        "logging": Logging(),
        "optimizer": "muon",
        "final_div_factor": 100,
    }


def lidar(points: torch.Tensor) -> torch.Tensor:
    """The point cloud of cartesian points with the channels of the dataset, z and radial roughly normalized"""
    radial, polar, azimuthal = cart_to_sph_torch(points).unbind(-1)
    x, y, z = points.unbind(-1)
    zeros = torch.zeros_like(x)
    return torch.stack((x, y, z / 2, zeros, zeros, (radial - 10) / 10, polar, azimuthal), dim=1)


def target(label: int, attribute: int, center: list, wlh: list, yaw: float, velocity: list) -> dict[str, torch.Tensor]:
    return {
        "class": torch.tensor([label]),
        "attribute": torch.tensor([attribute]),
        "center": torch.tensor([center]),
        "wlh": torch.tensor([wlh]),
        "orientation": rz_from_yaw(torch.tensor([yaw])),
        "velocity": torch.tensor([velocity]),
    }


def make_batch() -> dict:
    """Two samples with one object each (a car, and a pedestrian at the +-180 deg seam), on scattered background"""
    generator = torch.Generator().manual_seed(0)
    targets = [
        target(CAR, PARKED, [8.0, 3.0, -0.8], [1.9, 4.6, 1.7], 0.5, [0.0, 0.0, 0.0]),
        target(PEDESTRIAN, MOVING, [-6.0, 0.05, -0.5], [0.7, 0.7, 1.8], -1.0, [1.0, -0.5, 0.0]),
    ]
    clouds = []
    for t in targets:
        width, length, height = t["wlh"][0]
        inside = (torch.rand(60, 3, generator=generator) - 0.5) * torch.stack((length, width, height))
        background = (torch.rand(300, 3, generator=generator) - 0.5) * torch.tensor([40.0, 40.0, 4.0])
        clouds.append(lidar(torch.cat((inside @ t["orientation"][0].T + t["center"], background))))
    return {
        "lidar": {"LIDAR_TOP": clouds},
        "targets": targets,
        "metadata": [{"velocity": torch.tensor([2.0, 0.0, 0.0])}, {"velocity": torch.zeros(3)}],
    }


def make_module(**variant) -> PointFrustums:
    """A module attached to an idle trainer (no logging), which knows the annotations as after loading a checkpoint"""
    torch.manual_seed(0)
    module = PointFrustums(**build(**variant))
    module.trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    module.on_load_checkpoint({"Annotations": ANNOTATIONS.serialize()})
    return module


def flat(output: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {f"{head}/{level}": x for head, levels in output.items() for level, x in levels.items()}


def detect(module: PointFrustums, batch: dict) -> list[dict[str, torch.Tensor]]:
    module.eval()
    with torch.no_grad():
        output = module(lidar=batch["lidar"])
    return module.get_detections(output, [sample["velocity"] for sample in batch["metadata"]])


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_follows_the_config(variant):
    """Ensure that every head returns a finite featuremap of the configured size for every level, in their order."""
    output = make_module(**VARIANTS[variant]).model(lidar=make_batch()["lidar"])
    levels = LEVELS if variant == "extra layer" else {level: LEVELS[level] for level in ("l0", "l1")}
    assert {name: list(x) for name, x in output.items()} == {name: list(levels) for name in HEADS}
    expected = {f"{head}/{level}": (2, n, *size) for head, n in HEADS.items() for level, size in levels.items()}
    assert {name: tuple(x.shape) for name, x in flat(output).items()} == expected
    assert all(x.isfinite().all() for x in flat(output).values())


def test_share_weights():
    """Ensure that the levels share one head with `share_weights` and have their own parameters without."""
    for share_weights in (True, False):
        head = make_module(share_weights=share_weights).model.head
        for levels in (head.head_classification, head.head_regression):
            l0, l1 = ({id(p) for p in level.parameters()} for level in levels)
            assert (l0 == l1) if share_weights else l0.isdisjoint(l1)


# The transformer alone leaves parameters unused, see the test below
@pytest.mark.parametrize("variant", [name for name in VARIANTS if name != "transformer"])
def test_training_step_reaches_every_parameter(variant):
    """Ensure that all losses are finite and that every parameter gets a finite gradient that is not all zero."""
    module = make_module(**VARIANTS[variant]).train()
    losses = module.training_step(make_batch(), 0)["losses"]
    assert set(losses) == set(module.loss_ids())
    assert all(loss.isfinite() and loss > 0 for loss in losses.values()), losses
    losses["sum"].backward()
    gradients = {name: p.grad for name, p in module.named_parameters()}
    assert [name for name, grad in gradients.items() if grad is None] == []
    assert [name for name, grad in gradients.items() if not grad.isfinite().all()] == []
    assert [name for name, grad in gradients.items() if not grad.any()] == []


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="FrustumEncoder builds ffn_vectorize also without symmetric functions"
)
def test_transformer_alone_has_no_unused_parameters():
    """Ensure that the transformer encoder without symmetric functions leaves no parameter out of the loss (DDP stops
    at the second step otherwise)."""
    module = make_module(**VARIANTS["transformer"]).train()
    module.training_step(make_batch(), 0)["loss"].backward()
    assert [name for name, p in module.named_parameters() if p.grad is None] == []


def without_targets(batch: dict, samples: tuple[int, ...]):
    for i in samples:
        batch["targets"][i] = {key: value[:0] for key, value in batch["targets"][i].items()}


def with_unknown_velocity(batch: dict):
    batch["targets"][0]["velocity"].fill_(torch.nan)


def with_points(batch: dict, clouds: list[torch.Tensor]):
    batch["lidar"]["LIDAR_TOP"] = clouds


DEGENERATE = {
    "no targets": lambda batch: without_targets(batch, (0, 1)),
    "no targets in one sample": lambda batch: without_targets(batch, (0,)),
    "unknown velocity": with_unknown_velocity,
    "one point": lambda batch: with_points(batch, [pc[:1] for pc in batch["lidar"]["LIDAR_TOP"]]),
    "no points in one sample": lambda batch: with_points(batch, [torch.zeros(0, 8), batch["lidar"]["LIDAR_TOP"][1]]),
    "no points": lambda batch: with_points(batch, [torch.zeros(0, 8)] * 2),
    "all points outside the field of view": lambda batch: with_points(
        batch, [lidar(torch.tensor([[1.0, 0.0, 50.0], [0.0, 1.0, -50.0]]))] * 2
    ),
}


@pytest.mark.parametrize("variant", ["base", "transformer"])
@pytest.mark.parametrize("degenerate", DEGENERATE.values(), ids=DEGENERATE)
def test_degenerate_batch(degenerate, variant):
    """Ensure that the losses, the gradients and the detections stay finite for a batch with missing targets or points,
    and that the losses of the boxes are left out only without any target."""
    module, batch = make_module(**VARIANTS[variant]).train(), make_batch()
    degenerate(batch)
    losses = module.training_step(batch, 0)["losses"]
    any_target = any(len(targets["class"]) > 0 for targets in batch["targets"])
    assert set(losses) == (set(module.loss_ids()) if any_target else {"class", "attribute", "vfl", "sum"})
    assert all(loss.isfinite() for loss in losses.values()), losses
    losses["sum"].backward()
    assert all(p.grad.isfinite().all() for p in module.parameters() if p.grad is not None)
    for detections in detect(module, batch):
        assert all(value.isfinite().all() for value in detections.values())


@pytest.mark.parametrize("threshold", [0.0, 1.1])
def test_detections_of_an_untrained_model(threshold):
    """Ensure that the detections are well-formed: at most n_detections, and none above an unreachable threshold."""
    module = make_module()
    module.predictions = replace(module.predictions, score_threshold=threshold)
    batch = make_batch()
    detections = detect(module, batch)
    assert len(detections) == 2
    n = module.predictions.n_detections if threshold == 0 else 0
    for sample in detections:
        shapes = {"score": (n,), "class": (n,), "attribute": (n,), "center": (n, 3), "wlh": (n, 3)}
        shapes |= {"orientation": (n, 3, 3), "velocity": (n, 2)}
        assert {key: tuple(value.shape) for key, value in sample.items()} == shapes
        assert all(value.isfinite().all() for value in sample.values())
        assert ((sample["score"] > 0) & (sample["score"] < 1)).all()
        assert (sample["wlh"] > 0).all()
        assert (sample["class"] < ANNOTATIONS.n_classes).all() and (
            sample["attribute"] < ANNOTATIONS.n_attributes
        ).all()


class RepeatedBatch(pl.LightningDataModule):
    """One batch as every training step and as the validation split"""

    dataset = SimpleNamespace(annotations=ANNOTATIONS)

    def train_dataloader(self) -> DataLoader:
        return DataLoader([make_batch() for _ in range(150)], batch_size=None)

    def val_dataloader(self) -> DataLoader:
        return DataLoader([make_batch()], batch_size=None)


class RecordLosses(pl.Callback):
    def __init__(self):
        self.steps = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps.append({name: loss.item() for name, loss in outputs["losses"].items()})


@pytest.fixture(scope="module")
def fitted(tmp_path_factory) -> SimpleNamespace:
    """The base model fitted to one batch by a real trainer. Shared: the tests must not change the module."""
    torch.manual_seed(0)
    module = PointFrustums(**build())
    record = RecordLosses()
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        num_sanity_val_steps=0,
        log_every_n_steps=50,
        gradient_clip_val=1,
        default_root_dir=tmp_path_factory.mktemp("fit"),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[record],
    )
    trainer.fit(module, datamodule=RepeatedBatch())
    return SimpleNamespace(module=module.eval(), trainer=trainer, losses=record.steps)


def test_fit_reduces_every_loss(fitted):
    """Ensure that fitting one batch reduces each loss clearly, not only their sum."""
    first, last = fitted.losses[0], fitted.losses[-1]
    assert set(first) == set(fitted.module.loss_ids())
    assert {name: (first[name], last[name]) for name in first if not last[name] < 0.2 * first[name]} == {}


def test_fitted_model_detects_the_objects(fitted):
    """Ensure that the best detection of each sample is its object, with every property of the box."""
    batch = make_batch()
    for detections, targets in zip(detect(fitted.module, batch), batch["targets"], strict=True):
        best = {key: value[detections["score"].argmax()] for key, value in detections.items()}
        assert best["score"] > 0.3
        assert best["class"] == targets["class"][0]
        assert best["attribute"] == targets["attribute"][0]
        assert (best["center"] - targets["center"][0]).norm() < 0.5
        assert (best["wlh"] / targets["wlh"][0]).log().abs().max() < 0.25
        assert (best["orientation"] - targets["orientation"][0]).abs().max() < 0.2
        assert (best["velocity"] - targets["velocity"][0, :2]).norm() < 0.3


def test_validation_logs_the_metrics(fitted):
    """Ensure that the validation logs its losses and the NDS that the checkpoint callback monitors."""
    metrics = fitted.trainer.callback_metrics
    assert {f"Loss/{name}/val" for name in fitted.module.loss_ids()} <= set(metrics)
    assert metrics["Metric/NDS/val"] > 0
    # Two of the ten classes occur, both detected: a mean AP close to 0.2
    assert 0.15 < metrics["Metric/mAP/val"] <= 0.2


def test_checkpoint_round_trip(fitted, tmp_path):
    """Ensure that a model loaded from a checkpoint has the outputs and the annotations of the saved one."""
    path = tmp_path / "model.ckpt"
    fitted.trainer.save_checkpoint(path)
    torch.manual_seed(1)
    arguments, batch = build(), make_batch()
    with torch.no_grad():
        initial = arguments["model"].eval()(lidar=batch["lidar"])
        loaded = PointFrustums.load_from_checkpoint(path, map_location="cpu", **arguments).eval()
        output = loaded(lidar=batch["lidar"])
        expected = fitted.module(lidar=batch["lidar"])
    assert loaded.annotations == ANNOTATIONS
    for name, x in flat(expected).items():
        torch.testing.assert_close(flat(output)[name], x)
        assert not torch.allclose(flat(initial)[name], x)


def test_base_config_builds_the_model(monkeypatch):
    """Ensure that the CLI builds the model from configs/point_frustums.yaml and that it runs a training step."""
    # The datamodule looks up the raw dataset, which the model does not need, and asks for its path on a terminal
    monkeypatch.setattr("point_frustums.dataloaders.nuscenes.data_root_getter", lambda *args, **kwargs: None)
    torch.manual_seed(0)
    cli = LightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        run=False,
        args=[
            "--config", str(CONFIGS / "point_frustums.yaml"),
            "--trainer.logger=false",
            "--trainer.accelerator=cpu",
            "--seed_everything=false",
        ],
    )  # fmt: skip
    module = cli.model
    assert isinstance(module, PointFrustums) and isinstance(module.model, PointFrustumsModel)
    module.trainer = cli.trainer
    module.on_load_checkpoint({"Annotations": cli.datamodule.dataset.annotations.serialize()})
    step = module.training_step(make_batch(), 0)
    grid = module.model.backbone.lidar.discretize
    sizes = [
        (grid.n_splits_pol // pol, grid.n_splits_azi // azi) for pol, azi in module.model.neck.fpn.strides.values()
    ]
    assert {head: [tuple(x.shape[2:]) for x in levels.values()] for head, levels in step["network_output"].items()} == {
        head: sizes for head in HEADS
    }
    assert set(step["losses"]) == set(module.loss_ids())
    assert all(loss.isfinite() for loss in step["losses"].values()), step["losses"]
