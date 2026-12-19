import json
import os

import pytorch_lightning as pl
import torch
from litdata import StreamingDataLoader
from litdata.streaming.writer import BinaryWriter
from torch import nn

from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor
from point_frustums.dataloaders.nuscenes import NuScenesDataModule, NuScenesStreamingDataset, compact_lidar
from point_frustums.dataloaders.sampling import SamplingConfig


def _dataset_config(version: str = "v1.0-trainval") -> DatasetConfig:
    return DatasetConfig(
        name="NuScenes",
        version=version,
        sensors={
            "LIDAR_TOP": Sensor(
                active=True,
                modality="lidar",
                channels_out=["x", "y", "z", "intensity", "timestamp", "r", "theta", "phi"],
                angle_of_view_degrees={"polar": 40, "azimuthal": 360},
                orientation_degrees={"polar": 90, "azimuthal": 0},
                sweeps=1,
            )
        },
        annotations=Annotations(
            coos="LIDAR_TOP",
            visibility=40.0,
            class_aliases=["car", "pedestrian", "bicycle"],
            alias_to_class={"car": "vehicle.car", "pedestrian": "human.pedestrian", "bicycle": "vehicle.bicycle"},
            alias_to_category={"car": "vehicle", "pedestrian": "pedestrian", "bicycle": "cycle"},
            category_to_attributes={"vehicle": ["moving"], "pedestrian": ["moving"], "cycle": ["without_rider"]},
        ),
    )


def _write_streaming_split(split_dir, split: str, n_items: int, with_annotations: bool = True):
    writer = BinaryWriter(str(split_dir), chunk_size=2)
    for i in range(n_items):
        xyz = torch.tensor([[1.0 + i, 2.0, 0.5], [2.0, 1.0, -0.5], [3.0, 0.5, 0.0], [4.0, -1.0, 0.2]])
        pc = torch.cat([xyz, torch.zeros((4, 5))], dim=1)
        sample = {
            "lidar": {"LIDAR_TOP": compact_lidar(pc)},
            "camera": None,
            "radar": None,
            "targets": None,
            "metadata": {"sample_token": f"{split}-{i}", "sample_index": i},
        }
        if with_annotations:
            sample["targets"] = {
                "class": torch.tensor([i % 3], dtype=torch.int64),
                "attribute": torch.zeros((1,), dtype=torch.int64),
                "center": torch.zeros((1, 3), dtype=torch.float32),
                "wlh": torch.ones((1, 3), dtype=torch.float32),
                "orientation": torch.eye(3, dtype=torch.float32).unsqueeze(0),
                "velocity": torch.zeros((1, 3), dtype=torch.float32),
            }
        writer[i] = sample
    writer.done()
    writer.merge()


def _make_nuscenes_stream(root, include_test: bool = True):
    _write_streaming_split(root / "train", "train", n_items=8)
    _write_streaming_split(root / "val", "val", n_items=4)
    if include_test:
        _write_streaming_split(root / "test", "test", n_items=4, with_annotations=False)
    return root


class _RecordingModule(pl.LightningModule):
    """Minimal LightningModule recording per-rank dataloader types and tokens seen during fit."""

    def __init__(self, out_dir: str):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.out_dir = out_dir
        self.train_tokens: list[str] = []
        self.val_tokens: list[str] = []

    def training_step(self, batch, batch_idx):
        self.train_tokens.extend(m["sample_token"] for m in batch["metadata"])
        pt = batch["lidar"]["LIDAR_TOP"][0]
        return (pt.sum() * 0.0 + self.weight).square().mean()

    def validation_step(self, batch, batch_idx):
        self.val_tokens.extend(m["sample_token"] for m in batch["metadata"])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1e-2)

    def on_fit_end(self):
        train_dl = self.trainer.train_dataloader
        val_dl = self.trainer.val_dataloaders
        record = {
            "train_dataset": type(train_dl.dataset).__name__,
            "val_loader": type(val_dl).__name__,
            "val_dataset": type(val_dl.dataset).__name__,
            "train_tokens": self.train_tokens,
            "val_tokens": self.val_tokens,
        }
        with open(os.path.join(self.out_dir, f"rank{self.global_rank}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f)


def test_streaming_dataloaders_dispatch_without_prepare_data(tmp_path, monkeypatch):
    """Ensure that all dataloaders dispatch to streaming without prepare_data() and fall back to standard when unset."""
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=True)
    dm = NuScenesDataModule(
        dataset=_dataset_config(),
        streaming_data_root=str(stream),
        streaming_cache_dir=str(tmp_path / "cache"),
        batch_size=2,
        num_workers=0,
        drop_last=False,
    )
    # Fail fast if any path accidentally falls back to the raw NuScenes database
    dm.data_root = None

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()
    predict_loader = dm.predict_dataloader()

    for loader in (train_loader, val_loader, test_loader, predict_loader):
        assert isinstance(loader, StreamingDataLoader)
        assert isinstance(loader.dataset, NuScenesStreamingDataset)

    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    test_batch = next(iter(test_loader))
    assert train_batch["lidar"]["LIDAR_TOP"][0].shape == (4, 8)
    assert len(val_batch["targets"]) == 2
    assert "targets" not in test_batch

    standard_dm = NuScenesDataModule(dataset=_dataset_config(), streaming_data_root=None)
    called = []
    for name in ("train", "val", "test", "predict"):
        monkeypatch.setattr(standard_dm, f"{name}_dataloader_standard", lambda n=name: called.append(n) or n)
    assert [
        standard_dm.train_dataloader(),
        standard_dm.val_dataloader(),
        standard_dm.test_dataloader(),
        standard_dm.predict_dataloader(),
    ] == ["train", "val", "test", "predict"]
    assert called == ["train", "val", "test", "predict"]


def test_ddp_spawn_streaming_all_ranks(tmp_path):
    """Ensure that all ranks in 2-process CPU DDP use streaming dataloaders and safely cache target_counts.pt."""
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=False)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    dm = NuScenesDataModule(
        dataset=_dataset_config(version="v1.0-mini"),
        streaming_data_root=str(stream),
        streaming_cache_dir=str(tmp_path / "cache"),
        sampling=SamplingConfig(strategy="target_count", num_samples=8),
        batch_size=2,
        num_workers=0,
        drop_last=False,
    )
    dm.data_root = None
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
        max_epochs=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(_RecordingModule(str(out_dir)), datamodule=dm)

    assert (stream / "train" / "target_counts.pt").is_file()
    for rank in range(2):
        record = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert record["train_dataset"] == "IndexedStreamingDataset"
        assert record["val_loader"] == "StreamingDataLoader"
        assert record["val_dataset"] == "NuScenesStreamingDataset"
        assert len(record["train_tokens"]) > 0
        assert len(record["val_tokens"]) > 0
