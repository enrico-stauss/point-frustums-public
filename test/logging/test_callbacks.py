"""A short fit of a small PointPillars with the logging callbacks: with TensorBoard, without any logger and with an
expmgr-like logger (the media API only)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from point_frustums.augmentations.augmentations_other import NormalizationParameters, Normalize
from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.logging import LogFrames, LogLayout, WatchModel
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES
from test.logging.test_writers import FakeExpmgrLogger
from test.models.test_point_pillars import module, targets

N_SAMPLES, BATCH_SIZE = 4, 2
NORMALIZATION = NormalizationParameters(channels=[0, 1, 2], mean=[0.0, 0.0, -1.0], std=[5.0, 5.0, 1.0])


def sample(k: int) -> dict:
    t = targets(seed=k)
    points = torch.cat([c + torch.randn(20, 3) * 0.2 for c in t["center"]] + [torch.randn(60, 3) * 6])
    metadata = {"augmentations": {}, "sample_token": f"token{k}", "velocity": torch.zeros(3),
                "LIDAR_TOP": {"translation": [0.9, 0.0, 1.8]}}  # fmt: skip
    lidar = Normalize(lidar=NORMALIZATION, apply_to={"lidar"}).lidar(points, metadata)
    return {"lidar": torch.cat((lidar, torch.zeros(len(lidar), 5)), dim=1), "targets": t, "metadata": metadata}


def collate(samples: list[dict]) -> dict:
    return {
        "lidar": {"LIDAR_TOP": [s["lidar"] for s in samples]},
        "targets": [s["targets"] for s in samples],
        "metadata": [s["metadata"] for s in samples],
    }


class DataModule(pl.LightningDataModule):
    def __init__(self):
        super().__init__()
        self.dataset = SimpleNamespace(
            name="nuScenes",
            version="v1.0-mini",
            annotations=Annotations("LIDAR_TOP", 0.0, list(NUSCENES_CLASS_RANGES), {}, {}, {}),
        )
        self.samples = [sample(k) for k in range(N_SAMPLES)]

    def train_dataloader(self):
        return DataLoader(self.samples, batch_size=BATCH_SIZE, collate_fn=collate)

    def val_dataloader(self):
        return DataLoader(self.samples, batch_size=BATCH_SIZE, collate_fn=collate)


def fit(tmp_path, logger) -> pl.Trainer:
    torch.manual_seed(0)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        limit_train_batches=2,
        limit_val_batches=2,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        logger=logger,
        callbacks=[LogFrames(train_every_n_steps=1, val_samples=(0, 3)), LogLayout(), WatchModel()],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(module(), datamodule=DataModule())
    return trainer


def test_fit_with_tensorboard(tmp_path):
    pytest.importorskip("tensorboard")
    # pylint: disable=import-outside-toplevel
    from pytorch_lightning.loggers import TensorBoardLogger
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    trainer = fit(tmp_path, TensorBoardLogger(save_dir=str(tmp_path)))
    events = EventAccumulator(trainer.logger.log_dir, size_guidance={"images": 0})
    events.Reload()
    images = set(events.Tags()["images"])
    # The first batch of each of the 2 steps, the validation samples 0 and 3
    assert {"Train Sample: token0", "Train Sample: token2", "Val Sample: token0", "Val Sample: token3"} == images
    assert "Loss/sum/train" in events.Tags()["scalars"]


def test_fit_without_logger(tmp_path):
    fit(tmp_path, False)


def test_fit_with_expmgr_like_logger(tmp_path):
    logger = FakeExpmgrLogger()
    logger.experiment = Mock()
    fit(tmp_path, logger)
    tags = [(pc["tag"], pc["sample"], pc["step"]) for pc in logger.pointclouds]
    # on_train_batch_end comes after the optimizer step
    assert tags == [("train", "token0", 1), ("train", "token2", 2), ("val/0", "token0", 2), ("val/3", "token3", 2)]
    # The de-normalized points (the sensor frame), not the normalized ones the model received
    first = logger.pointclouds[0]["points"]
    expected = torch.cat([c + torch.zeros(1, 3) for c in targets(seed=0)["center"]])
    assert torch.cdist(torch.as_tensor(first[:60, :3]), expected).min(dim=0).values.max() < 1.5
    assert all(pc["boxes"]["gt"]["corners"].shape == (3, 8, 3) for pc in logger.pointclouds)
    # The dataset id from the dataset config (no local stream with an expmgr descriptor here)
    assert all(pc["meta"]["dataset"] == "nuscenes/v1.0-mini" for pc in logger.pointclouds)
    assert len(logger.images) == 4
    # PointPillars has no frustums
    logger.experiment.add_artifact.assert_not_called()
