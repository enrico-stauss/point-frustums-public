import os
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from matplotlib import pyplot
from pytorch_lightning.loggers import Logger, TensorBoardLogger

import point_frustums

from point_frustums.geometry.rotation_matrix import rz_from_yaw
from point_frustums.logging import (
    WRITERS,
    ExpmgrWriter,
    Frame,
    Layout,
    TargetAssignment3D,
    TensorBoardWriter,
    Watch,
    Writer,
    log_media,
    writer_for,
)


def boxes(n: int, score: bool = False) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(n)
    b = {
        "class": torch.arange(n) % 3,
        "center": torch.rand(n, 3, generator=g) * 20 - 10,
        "wlh": torch.rand(n, 3, generator=g) + 1,
        "orientation": rz_from_yaw(torch.rand(n, generator=g)),
        "velocity": torch.rand(n, 2, generator=g),
    }
    if score:
        b["score"] = torch.rand(n, generator=g)
    return b


def frame(source: str = "val") -> Frame:
    points = torch.cat((torch.randn(200, 3) * 10, torch.rand(200, 1) * 255), dim=1)
    return Frame(points=points, targets=boxes(3), detections=boxes(5, score=True), class_names=["car", "ped", "cone"],
                 source=source, sample="token", index=7 if source == "val" else None, epoch=2)  # fmt: skip


class FakeTensorBoardLogger(TensorBoardLogger):
    def __init__(self):
        super().__init__(save_dir="unused")
        self._fake = Mock()

    @property
    def experiment(self):
        return self._fake


class FakeExpmgrLogger(Logger):
    """The media API of expmgr's ExpmgrLogger, recording the calls"""

    def __init__(self):
        super().__init__()
        self.pointclouds, self.images = [], []

    name, version = "fake", 0

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass

    def log_image(self, tag, image, step):
        self.images.append((tag, image, step))

    def log_pointcloud(self, tag, step, points, boxes=None, *, source, sample=None, epoch=None, max_points=60000,
                       meta=None, **named):  # fmt: skip
        """The signature of the expmgr packages before the named channels, plus `named` (channels) to record them"""
        self.pointclouds.append({"tag": tag, "step": step, "points": points, "boxes": boxes, "source": source,
                                 "sample": sample, "epoch": epoch, "meta": meta, **named})  # fmt: skip


def test_lookup_by_class_name_and_media_api():
    assert isinstance(writer_for(FakeTensorBoardLogger()), TensorBoardWriter)
    assert isinstance(writer_for(FakeExpmgrLogger()), ExpmgrWriter)
    # By name, without importing expmgr
    assert isinstance(writer_for(type("ExpmgrLogger", (), {})()), ExpmgrWriter)
    assert writer_for(object()) is None
    # A DummyLogger (fast_dev_run) answers every attribute, but has no writer
    from pytorch_lightning.loggers.logger import DummyLogger  # pylint: disable=import-outside-toplevel

    assert writer_for(DummyLogger()) is None


def test_tensorboard_writer():
    logger = FakeTensorBoardLogger()
    assert log_media([logger], frame(), step=5) == 1
    tag, fig, step = logger.experiment.add_figure.call_args.args
    assert tag == "Val Sample: token" and step == 5 and isinstance(fig, pyplot.Figure)
    pyplot.close(fig)
    log_media([logger], Layout({"Losses": {"Loss/sum": ["Loss/sum/train", "Loss/sum/val"]}}))
    logger.experiment.add_custom_scalars.assert_called_once_with(
        {"Losses": {"Loss/sum": ["Multiline", ["Loss/sum/train", "Loss/sum/val"]]}}
    )
    # Neither watching nor the 3D target assignment
    assert log_media([logger], Watch(torch.nn.Linear(1, 1))) == 0


def test_expmgr_writer():
    logger = FakeExpmgrLogger()
    f = frame()
    assert log_media([logger], f, step=11) == 1
    (pc,) = logger.pointclouds
    assert pc["tag"] == "val/7" and pc["step"] == 11 and pc["source"] == "val" and pc["sample"] == "token"
    assert pc["epoch"] == 2 and pc["meta"]["classes"] == ["car", "ped", "cone"]
    # Region and dataset in the meta, the default channel unnamed: what an expmgr package before them takes as well
    assert pc["meta"]["region"] is None and pc["meta"]["dataset"] is None and "channels" not in pc
    assert isinstance(pc["points"], np.ndarray) and np.allclose(pc["points"], f.points.numpy())
    assert pc["boxes"]["gt"]["corners"].shape == (3, 8, 3) and "scores" not in pc["boxes"]["gt"]
    assert pc["boxes"]["det"]["corners"].shape == (5, 8, 3) and len(pc["boxes"]["det"]["scores"]) == 5
    assert pc["boxes"]["det"]["velocities"].shape == (5, 2) and pc["boxes"]["gt"]["classes"] == [0, 1, 2]
    (image,) = logger.images
    assert image[0] == "Val Sample: token" and image[2] == 11 and isinstance(image[1], pyplot.Figure)
    empty = frame("train")
    empty.detections = None
    log_media([logger], empty)
    assert logger.pointclouds[-1]["tag"] == "train" and set(logger.pointclouds[-1]["boxes"]) == {"gt"}
    region = {"kind": "azimuth_range", "min_deg": -40, "max_deg": 40}
    log_media([logger], Frame(**{**vars(f), "channels": ("intensity", "timestamp"), "region": region, "dataset": "k"}))
    pc = logger.pointclouds[-1]
    assert pc["channels"] == ["intensity", "timestamp"]
    assert pc["meta"]["region"] == region and pc["meta"]["dataset"] == "k"
    # Layouts are not for expmgr (yet)
    assert log_media([logger], Layout({})) == 0


def test_wandb_writer():
    pytest.importorskip("wandb")
    from pytorch_lightning.loggers import WandbLogger  # pylint: disable=import-outside-toplevel

    class FakeWandbLogger(WandbLogger):
        def __init__(self):  # pylint: disable=super-init-not-called
            self._fake = Mock()

        @property
        def experiment(self):
            return self._fake

    logger = FakeWandbLogger()
    assert log_media([logger], frame(), step=3) == 1
    logged = logger.experiment.log.call_args.args[0]
    assert logged["trainer/global_step"] == 3 and "Val Sample: token" in logged
    module = torch.nn.Linear(1, 1)
    assert log_media([logger], Watch(module, log_freq=7)) == 1
    logger.experiment.watch.assert_called_once_with(module, log_freq=7, log="all")
    corners = torch.rand(2, 8, 3)
    assert log_media([logger], TargetAssignment3D(corners, corners, torch.tensor([0, 1]))) == 1
    assert "Pointcloud" in logger.experiment.log.call_args.args[0]


def test_registry_is_extendable(monkeypatch):
    calls = []

    class SpyWriter(Writer):
        def write_frame(self, payload, step):
            calls.append(step)

    monkeypatch.setitem(WRITERS, "SpyLogger", SpyWriter)
    assert log_media([type("SpyLogger", (), {})()], frame(), step=4) == 1 and calls == [4]


def test_no_logger_import_at_import_time():
    code = "import sys, point_frustums.logging, point_frustums.models.point_frustums; " \
           "print(sorted(m for m in ('wandb', 'expmgr') if m in sys.modules))"  # fmt: skip
    # The package under test, not another installed copy
    root = os.path.dirname(os.path.dirname(point_frustums.__file__))
    env = {**os.environ, "PYTHONPATH": root}
    out = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "[]"
