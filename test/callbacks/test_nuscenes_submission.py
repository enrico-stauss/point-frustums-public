"""The submission callback writes into the first logger's version directory whatever that logger is."""

import asyncio
import json
import os
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import Logger, TensorBoardLogger

from point_frustums.callbacks.nuscenes_submission import (
    CreateNuScenesSubmission,
    first_logger_dir,
    preprocess_boxes,
    retrieve_boxes,
)
from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor


class VersionedLogger(Logger):
    """Not a TensorBoardLogger or CSVLogger, with a version directory of its own (as expmgr's ExpmgrLogger)"""

    def __init__(self, save_dir: str):
        super().__init__()
        self._save_dir = save_dir

    name, version = "lightning_logs", 0
    save_dir = property(lambda self: self._save_dir)
    log_dir = property(lambda self: os.path.join(self._save_dir, self.name, f"version_{self.version}"))

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass


def _minimal_annotations() -> Annotations:
    return Annotations(
        coos="EGO",
        visibility=0.0,
        class_aliases=["car"],
        alias_to_class={"car": "vehicle.car"},
        alias_to_category={"car": "vehicle"},
        category_to_attributes={"vehicle": ["moving", "parked", "stopped"]},
    )


def _minimal_dataset_config() -> DatasetConfig:
    fov = {"polar": 180, "azimuthal": 360}
    ori = {"polar": 0, "azimuthal": 0}
    return DatasetConfig(
        name="nuscenes",
        version="v1.0-mini",
        sensors={
            "LIDAR_TOP": Sensor(
                active=True,
                modality="lidar",
                channels_out=["x", "y", "z"],
                angle_of_view_degrees=fov,
                orientation_degrees=ori,
            ),
            "CAM_FRONT": Sensor(
                active=False,
                modality="camera",
                channels_out=["r", "g", "b"],
                angle_of_view_degrees=fov,
                orientation_degrees=ori,
            ),
            "RADAR_FRONT": Sensor(
                active=False,
                modality="radar",
                channels_out=["x", "y", "z"],
                angle_of_view_degrees=fov,
                orientation_degrees=ori,
            ),
        },
        annotations=_minimal_annotations(),
    )


def _sample_detection(score: float = 0.9) -> dict[str, torch.Tensor]:
    return {
        "score": torch.tensor([score], dtype=torch.float32),
        "class": torch.tensor([0], dtype=torch.long),
        "attribute": torch.tensor([0], dtype=torch.long),
        "center": torch.tensor([[1.0, 2.0, 0.5]], dtype=torch.float32),
        "wlh": torch.tensor([[1.8, 4.2, 1.5]], dtype=torch.float32),
        "orientation": torch.eye(3, dtype=torch.float32).unsqueeze(0),
        "velocity": torch.tensor([[0.5, 0.0]], dtype=torch.float32),
    }


def _sample_metadata(token: str) -> dict:
    return {
        "sample_token": token,
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "translation": [0.0, 0.0, 0.0],
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ddp_submission_worker(rank: int, port: int, base_dir: str):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        rank_dir = os.path.join(base_dir, f"rank{rank}")
        os.makedirs(rank_dir, exist_ok=True)
        trainer = Trainer(accelerator="cpu", logger=False, default_root_dir=rank_dir, enable_progress_bar=False)
        config = _minimal_dataset_config()
        dataset = SimpleNamespace(sample_tokens=["tok_r0", "tok_r1", "tok_missing"], dataset=config)

        cb = CreateNuScenesSubmission()
        cb.on_epoch_start(log_dir=first_logger_dir(trainer))
        token = f"tok_r{rank}"
        cb.on_batch_end(
            detections=[_sample_detection(score=0.5 + 0.25 * rank)],
            metadata=[_sample_metadata(token)],
            annotations=config.annotations,
        )
        cb.on_epoch_end(trainer, dataset)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("first", ["versioned", "tensorboard", "none"])
def test_submission_store_lands_in_the_first_loggers_directory(tmp_path, first):
    loggers = {
        "versioned": [VersionedLogger(str(tmp_path)), TensorBoardLogger(str(tmp_path))],
        "tensorboard": [TensorBoardLogger(str(tmp_path)), VersionedLogger(str(tmp_path))],
        "none": False,
    }[first]
    trainer = Trainer(accelerator="cpu", logger=loggers, default_root_dir=str(tmp_path), enable_progress_bar=False)
    expected = trainer.log_dir if first != "versioned" else os.path.join(tmp_path, "lightning_logs", "version_0")
    assert first_logger_dir(trainer) == expected
    os.makedirs(expected, exist_ok=True)
    CreateNuScenesSubmission().on_validation_epoch_start(trainer, None)
    assert os.path.exists(os.path.join(expected, "submission"))


def test_preprocess_boxes_enforces_positive_wlh():
    """Ensure that preprocess_boxes floors non-positive box wlh dimensions to at least 1e-8."""
    boxes = {
        "wlh": torch.tensor([[0.0, -3.5, 1.5]], dtype=torch.float32),
        "orientation": torch.eye(3, dtype=torch.float32).unsqueeze(0),
    }
    processed = preprocess_boxes(boxes)
    expected = torch.tensor([[1e-8, 1e-8, 1.5]], dtype=torch.float32)
    assert torch.allclose(processed["wlh"], expected)


@pytest.mark.parametrize("store_kind", ["hash", "file"])
def test_retrieve_boxes_returns_empty_list_for_missing_keys(tmp_path, store_kind):
    """Ensure that retrieve_boxes returns an empty list for keys missing from HashStore or FileStore."""
    store = dist.HashStore() if store_kind == "hash" else dist.FileStore(str(tmp_path / "submission"))
    store.set("present", json.dumps([{"sample_token": "present"}]))
    result = asyncio.run(retrieve_boxes(store=store, keys=["present", "missing"], timeout=timedelta(milliseconds=50)))
    assert result == {"present": [{"sample_token": "present"}], "missing": []}


def test_submission_meta_respects_active_sensors(tmp_path):
    """Ensure that submission metadata only marks modalities of active sensors as used."""
    trainer = Trainer(accelerator="cpu", logger=False, default_root_dir=str(tmp_path), enable_progress_bar=False)
    config = _minimal_dataset_config()
    dataset = SimpleNamespace(sample_tokens=["tok_0"], dataset=config)

    cb = CreateNuScenesSubmission()
    cb.on_epoch_start(log_dir=first_logger_dir(trainer))
    cb.on_batch_end(
        detections=[_sample_detection()],
        metadata=[_sample_metadata("tok_0")],
        annotations=config.annotations,
    )
    cb.on_epoch_end(trainer, dataset)

    submission_path = tmp_path / "submissions" / "epoch=0-step=0.json"
    with open(submission_path, encoding="utf-8") as f:
        submission = json.load(f)

    assert submission["meta"] == {
        "use_camera": False,
        "use_lidar": True,
        "use_radar": False,
        "use_map": False,
        "use_external": False,
    }


def test_submission_ddp_gathers_all_ranks_and_writes_only_on_rank_zero(tmp_path):
    """Ensure that CreateNuScenesSubmission gathers detections across DDP ranks and writes the JSON only on rank 0."""
    mp.spawn(_ddp_submission_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)

    rank0_submission = tmp_path / "rank0" / "submissions" / "epoch=0-step=0.json"
    rank1_submissions_dir = tmp_path / "rank1" / "submissions"
    assert rank0_submission.exists()
    assert not rank1_submissions_dir.exists()

    with open(rank0_submission, encoding="utf-8") as f:
        submission = json.load(f)

    assert submission["meta"] == {
        "use_camera": False,
        "use_lidar": True,
        "use_radar": False,
        "use_map": False,
        "use_external": False,
    }
    assert set(submission["results"].keys()) == {"tok_r0", "tok_r1", "tok_missing"}
    assert len(submission["results"]["tok_r0"]) == 1
    assert submission["results"]["tok_r0"][0]["detection_score"] == pytest.approx(0.5)
    assert len(submission["results"]["tok_r1"]) == 1
    assert submission["results"]["tok_r1"][0]["detection_score"] == pytest.approx(0.75)
    assert submission["results"]["tok_missing"] == []
