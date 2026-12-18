"""Regression tests for NuScenes CAN bus fallback and NuScenesDataModule loader setup."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor
from point_frustums.dataloaders import nuscenes as nuscenes_module
from point_frustums.dataloaders.nuscenes import NuScenes, NuScenesDataModule


def _dataset_config(*, load_can: bool = False) -> DatasetConfig:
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
        },
        annotations=Annotations(
            coos="EGO",
            visibility=0.0,
            class_aliases=["car"],
            alias_to_class={"car": "vehicle.car"},
            alias_to_category={"car": "vehicle"},
            category_to_attributes={"vehicle": ["moving"]},
        ),
        load_can=load_can,
    )


def _fake_db_with_ego_poses():
    tables = {
        "sample_data": {
            "sd_curr": {"ego_pose_token": "ep_curr", "prev": "sd_prev", "next": ""},
            "sd_prev": {"ego_pose_token": "ep_prev", "prev": "", "next": "sd_curr"},
        },
        "ego_pose": {
            "ep_prev": {
                "timestamp": 1_000_000,
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            },
            "ep_curr": {
                "timestamp": 2_000_000,
                "translation": [3.0, 4.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            },
        },
    }

    class FakeDB:
        def get(self, table: str, token: str):
            return tables[table][token]

    return FakeDB()


def test_load_pose_from_can_empty_records_falls_back_to_ego_interpolation():
    """Ensure that an empty CAN pose list returns (None, None) and falls back to ego-pose velocity interpolation."""
    ds = NuScenes(db=_fake_db_with_ego_poses(), dataset=_dataset_config(load_can=True), split="val")
    fake_can = MagicMock()
    fake_can.get_messages.return_value = []
    ds.__dict__["can_bus_api"] = fake_can

    assert ds.load_pose_from_can("scene-0061", "pose") == (None, None)

    velocity = ds.get_ego_velocity(
        scene={"name": "scene-0061"},
        sample={"timestamp": 2_000_000, "data": {"LIDAR_TOP": "sd_curr"}},
    )
    assert np.allclose(velocity, np.array([3.0, 4.0, 0.0], dtype=np.float32))


def test_load_pose_from_can_handles_missing_can_bus_and_reraises_unexpected_errors():
    """Ensure that load_pose_from_can ignores blacklisted scenes without CAN data and reraises unexpected errors."""
    ds = NuScenes(db=_fake_db_with_ego_poses(), dataset=_dataset_config(load_can=True), split="val")
    fake_can = MagicMock()
    fake_can.get_messages.side_effect = [
        Exception("Error: scene-0161 does not have any CAN bus data!"),
        RuntimeError("unexpected io failure"),
    ]
    ds.__dict__["can_bus_api"] = fake_can

    assert ds.load_pose_from_can("scene-0161", "pose") == (None, None)
    with pytest.raises(RuntimeError, match="unexpected io failure"):
        ds.load_pose_from_can("scene-0162", "pose")


def test_test_dataloader_standard_uses_test_database(tmp_path):
    """Ensure that test_dataloader_standard binds nuscenes_database_test instead of nuscenes_database."""
    dm = NuScenesDataModule(dataset=_dataset_config(), augmentations={}, data_root=str(tmp_path))
    trainval_db = object()
    test_db = object()
    dm.__dict__["nuscenes_database"] = trainval_db
    dm.__dict__["nuscenes_database_test"] = test_db

    dl = dm.test_dataloader_standard()
    assert dl.dataset.db is test_db
    assert dl.dataset.split == "test"
    assert dl.dataset.load_annotations is False


def test_predict_dataloader_standard_respects_predict_split(tmp_path):
    """Ensure that predict_dataloader_standard uses self.predict_split instead of hardcoding val."""
    pred_aug = [object()]
    dm = NuScenesDataModule(
        dataset=_dataset_config(),
        augmentations={"val": [object()], "predict": pred_aug},
        predict_split="train",
        data_root=str(tmp_path),
    )
    dm.__dict__["nuscenes_database"] = object()

    dl = dm.predict_dataloader_standard()
    assert dl.dataset.split == "train"
    assert dl.dataset.augmentations == pred_aug
    assert dl.dataset.load_annotations is False


def test_predict_dataloader_streaming_respects_predict_split_and_augmentations(tmp_path, monkeypatch):
    """Ensure that predict_dataloader_streaming uses self.predict_split and predict augmentations."""
    dm = NuScenesDataModule(
        dataset=_dataset_config(),
        augmentations={"val": [object()], "predict": [object()]},
        predict_split="train",
        data_root=str(tmp_path),
        streaming_data_root=str(tmp_path / "stream"),
    )
    recorded = {}

    def fake_streaming_dataset(split: str, augmentations: str):
        recorded["split"] = split
        recorded["augmentations"] = augmentations
        return object()

    monkeypatch.setattr(dm, "streaming_dataset", fake_streaming_dataset)
    monkeypatch.setattr(nuscenes_module, "StreamingDataLoader", lambda **kwargs: SimpleNamespace(**kwargs))

    dm.predict_dataloader_streaming()
    assert recorded == {"split": "train", "augmentations": "predict"}


def test_dataloaders_accept_none_augmentations(tmp_path, monkeypatch):
    """Ensure that standard and streaming dataloaders accept augmentations=None without crashing."""

    class StubDB:
        def field2token(self, table: str, field: str, value: str):
            return [f"scene_{value}"]

        def get(self, table: str, token: str):
            if table == "scene":
                return {"first_sample_token": f"sample_{token}"}
            return {"next": ""}

    dm = NuScenesDataModule(
        dataset=_dataset_config(),
        augmentations=None,
        data_root=str(tmp_path),
        streaming_data_root=str(tmp_path / "stream"),
    )
    dm.__dict__["nuscenes_database"] = StubDB()
    dm.__dict__["nuscenes_database_test"] = StubDB()

    for loader_fn in (
        dm.train_dataloader_standard,
        dm.val_dataloader_standard,
        dm.test_dataloader_standard,
        dm.predict_dataloader_standard,
    ):
        dl = loader_fn()
        assert dl.dataset.augmentations is None

    fake_view = SimpleNamespace(input_dir=str(tmp_path / "stream" / "val"), index_path=None)
    monkeypatch.setattr(dm, "split_view", lambda split: fake_view)
    captured = {}

    def fake_streaming_cls(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(nuscenes_module, "NuScenesStreamingDataset", fake_streaming_cls)
    dm.streaming_dataset("val", "val")
    assert captured["augmentations"] is None
