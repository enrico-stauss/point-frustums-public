import hashlib
import json
import os
import sys

import pytest
import pytorch_lightning as pl
import torch
from litdata import StreamingDataLoader
from litdata.streaming.writer import BinaryWriter
from torch import nn

from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor
from point_frustums.dataloaders import nuscenes as nuscenes_module
from point_frustums.dataloaders.nuscenes import NuScenesDataModule, NuScenesStreamingDataset, compact_lidar
from point_frustums.dataloaders.sampling import IndexedStreamingDataset, SamplingConfig
from point_frustums.utils import catalog, storage, stream_sync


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


def _write_streaming_split(split_dir, split: str, n_items: int, groups: list[str], with_annotations: bool = True):
    writer = BinaryWriter(str(split_dir), chunk_size=2)
    counts = torch.zeros((n_items, 3), dtype=torch.int64)
    tokens = []
    for i in range(n_items):
        token = f"{split}-{i}"
        tokens.append(token)
        # 4 points with 8 channels, stored in compact format like NuScenesDataModule.optimize_split
        xyz = torch.tensor([[1.0 + i, 2.0, 0.5], [2.0, 1.0, -0.5], [3.0, 0.5, 0.0], [4.0, -1.0, 0.2]])
        pc = torch.cat([xyz, torch.zeros((4, 5))], dim=1)
        sample = {
            "lidar": {"LIDAR_TOP": compact_lidar(pc)},
            "camera": None,
            "radar": None,
            "targets": None,
            "metadata": {"sample_token": token, "sample_index": i},
        }
        if with_annotations:
            cls = torch.tensor([i % 3], dtype=torch.int64)
            counts[i, i % 3] = 1
            sample["targets"] = {
                "class": cls,
                "attribute": torch.zeros((1,), dtype=torch.int64),
                "center": torch.zeros((1, 3), dtype=torch.float32),
                "wlh": torch.ones((1, 3), dtype=torch.float32),
                "orientation": torch.eye(3, dtype=torch.float32).unsqueeze(0),
                "velocity": torch.zeros((1, 3), dtype=torch.float32),
            }
        writer[i] = sample
    writer.done()
    writer.merge()

    index = (split_dir / "index.json").read_bytes()
    counts_payload = None
    if with_annotations:
        counts_payload = {
            "fingerprint": hashlib.sha1(index).hexdigest(),
            "counts": counts,
            "sample_tokens": tokens,
        }
        torch.save(counts_payload, split_dir / "target_counts.pt")
    entries = catalog.loads(None)
    catalog.add_chunks(
        entries,
        index,
        counts_payload,
        groups,
        lambda name: storage.sha256_file(str(split_dir / name)),
    )
    (split_dir / catalog.CATALOG_FILE).write_bytes(catalog.dumps(entries))


def _make_nuscenes_stream(root, include_test: bool = True):
    _write_streaming_split(root / "train", "train", n_items=8, groups=["1", "1", "2", "2"])
    _write_streaming_split(root / "val", "val", n_items=4, groups=["1", "2"])
    if include_test:
        _write_streaming_split(root / "test", "test", n_items=4, groups=["1", "2"], with_annotations=False)
    (root / "build_config.yaml").write_text("dataset: test\n")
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
            "rank": self.global_rank,
            "train_loader": type(train_dl).__name__,
            "train_dataset": type(train_dl.dataset).__name__,
            "val_loader": type(val_dl).__name__,
            "val_dataset": type(val_dl.dataset).__name__,
            "train_tokens": self.train_tokens,
            "val_tokens": self.val_tokens,
        }
        with open(os.path.join(self.out_dir, f"rank{self.global_rank}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f)


def test_streaming_dataloaders_work_without_prepare_data_local(tmp_path):
    """Ensure that all streaming dataloaders dispatch to streaming without calling prepare_data() on a local stream."""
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

    assert len(train_batch["lidar"]["LIDAR_TOP"]) == 2
    assert train_batch["lidar"]["LIDAR_TOP"][0].shape == (4, 8)
    assert len(val_batch["targets"]) == 2
    assert "targets" not in test_batch


def test_standard_dataloaders_dispatch_when_streaming_root_is_none(monkeypatch):
    """Ensure that standard dataloaders are dispatched when streaming_data_root is None."""
    dm = NuScenesDataModule(dataset=_dataset_config(), streaming_data_root=None)
    called = []
    for name in ("train", "val", "test", "predict"):
        monkeypatch.setattr(dm, f"{name}_dataloader_standard", lambda n=name: called.append(n) or n)
    assert dm.train_dataloader() == "train"
    assert dm.val_dataloader() == "val"
    assert dm.test_dataloader() == "test"
    assert dm.predict_dataloader() == "predict"
    assert called == ["train", "val", "test", "predict"]


def test_remote_s3_dispatch_and_prepare_data_without_moto(tmp_path, monkeypatch):
    """Ensure that an s3:// streaming_data_root dispatches without prepare_data() and pre-warms litdata's cache
    in prepare_data()."""
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=True)
    remote_root = "s3://test-r2-bucket/nuscenes-trainval"
    cache_dir = str(tmp_path / "cache")

    def _to_local(path: str) -> str:
        assert path.startswith(remote_root + "/")
        return str(stream / path[len(remote_root) + 1 :])

    monkeypatch.setattr(storage, "exists", lambda p, storage_options=None: os.path.exists(_to_local(p)))
    monkeypatch.setattr(storage, "read_bytes", lambda p, storage_options=None: open(_to_local(p), "rb").read())

    # Route remote StreamingDataset reads to the local mirror while preserving the s3:// root and view index_path
    captured: list[tuple[str, str | None]] = []

    def _fake_streaming_dataset(*, augmentations, input_dir, index_path, max_cache_size, cache_dir):
        captured.append((input_dir, index_path))
        return NuScenesStreamingDataset(
            augmentations=augmentations,
            input_dir=_to_local(input_dir),
            index_path=None,
            max_cache_size=max_cache_size,
            cache_dir=cache_dir,
        )

    monkeypatch.setattr(nuscenes_module, "NuScenesStreamingDataset", _fake_streaming_dataset)

    # Simulate rank > 0: instantiate without calling prepare_data()
    rank1_dm = NuScenesDataModule(
        dataset=_dataset_config(),
        streaming_data_root=remote_root,
        streaming_cache_dir=cache_dir,
        selection={"train": {"groups": ["1"]}},
        sampling=SamplingConfig(strategy="target_count", num_samples=4),
        batch_size=2,
        num_workers=0,
        drop_last=False,
    )
    rank1_dm.data_root = None

    train_loader = rank1_dm.train_dataloader()
    val_loader = rank1_dm.val_dataloader()
    test_loader = rank1_dm.test_dataloader()
    predict_loader = rank1_dm.predict_dataloader()

    assert isinstance(train_loader.dataset, IndexedStreamingDataset)
    assert all(isinstance(dl, StreamingDataLoader) for dl in (val_loader, test_loader, predict_loader))
    # Selection on remote s3:// generated a view index_path under cache_dir
    train_input_dir, train_index_path = captured[0]
    assert train_input_dir == f"{remote_root}/train"
    assert train_index_path is not None and train_index_path.startswith(cache_dir) and os.path.isfile(train_index_path)

    # Simulate rank 0: prepare_data() verifies remote splits and warms the cache without rebinding methods
    captured.clear()
    rank0_dm = NuScenesDataModule(
        dataset=_dataset_config(),
        streaming_data_root=remote_root,
        streaming_cache_dir=cache_dir,
        selection={"train": {"groups": ["1"]}},
    )
    rank0_dm.prepare_data()
    assert [inp for inp, _ in captured] == [f"{remote_root}/train", f"{remote_root}/val"]
    assert "train_dataloader" not in rank0_dm.__dict__


# TEMPORARY: see map/temporary.md. litdata joins remote chunk paths with os.path.join on Windows.
@pytest.mark.skipif(sys.platform == "win32", reason="litdata builds S3 keys with os.path.join (a backslash on Windows)")
def test_streaming_dataloaders_work_without_prepare_data_s3(tmp_path, bucket, monkeypatch):
    """Ensure that streaming dataloaders dispatch to streaming without prepare_data() for an s3:// bucket."""
    # litdata's obstore prefetch client rejects http:// endpoints (moto) unless AWS_ALLOW_HTTP is enabled
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=True)
    stream_sync.sync(str(stream), bucket)

    dm = NuScenesDataModule(
        dataset=_dataset_config(),
        streaming_data_root=bucket,
        streaming_cache_dir=str(tmp_path / "cache"),
        selection={"train": {"groups": ["1"]}},
        sampling=SamplingConfig(strategy="target_count", num_samples=4),
        batch_size=2,
        num_workers=0,
        drop_last=False,
    )
    dm.data_root = None

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()
    predict_loader = dm.predict_dataloader()

    assert isinstance(train_loader.dataset, IndexedStreamingDataset)
    assert isinstance(train_loader.dataset.dataset, NuScenesStreamingDataset)
    for loader in (val_loader, test_loader, predict_loader):
        assert isinstance(loader, StreamingDataLoader)
        assert isinstance(loader.dataset, NuScenesStreamingDataset)

    train_batch = next(iter(train_loader))
    assert {m["sample_token"] for m in train_batch["metadata"]} <= {f"train-{i}" for i in range(4)}
    val_batch = next(iter(val_loader))
    assert len(val_batch["lidar"]["LIDAR_TOP"]) == 2


@pytest.mark.parametrize(
    ("with_sampling", "with_selection"),
    [(False, False), (True, False), (True, True)],
)
def test_ddp_spawn_local_streaming_all_ranks(tmp_path, with_sampling, with_selection):
    """Ensure that all ranks in 2-process CPU DDP use streaming dataloaders on a local stream even though
    prepare_data() runs only on rank 0."""
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=False)
    if with_sampling and not with_selection:
        # Remove cached target_counts.pt to exercise concurrent multi-rank count_targets_streaming writes
        (stream / "train" / "target_counts.pt").unlink()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    dm = NuScenesDataModule(
        dataset=_dataset_config(version="v1.0-mini"),
        streaming_data_root=str(stream),
        streaming_cache_dir=str(tmp_path / "cache"),
        selection={"train": {"groups": ["1"]}} if with_selection else None,
        sampling=SamplingConfig(strategy="target_count", num_samples=4 if with_selection else 8)
        if with_sampling
        else None,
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

    expected_train_dataset = "IndexedStreamingDataset" if with_sampling else "NuScenesStreamingDataset"
    for rank in range(2):
        record = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert record["train_dataset"] == expected_train_dataset
        assert record["val_loader"] == "StreamingDataLoader"
        assert record["val_dataset"] == "NuScenesStreamingDataset"
        assert len(record["train_tokens"]) > 0
        assert len(record["val_tokens"]) > 0
        if with_selection:
            assert set(record["train_tokens"]) <= {f"train-{i}" for i in range(4)}


# TEMPORARY: see map/temporary.md. litdata joins remote chunk paths with os.path.join on Windows.
@pytest.mark.skipif(sys.platform == "win32", reason="litdata builds S3 keys with os.path.join (a backslash on Windows)")
@pytest.mark.parametrize("with_selection", [False, True])
def test_ddp_spawn_s3_streaming_all_ranks(tmp_path, bucket, monkeypatch, with_selection):
    """Ensure that all ranks in 2-process CPU DDP stream cleanly from an s3:// bucket with shared cache and
    optional selection."""
    # litdata's obstore prefetch client rejects http:// endpoints (moto) unless AWS_ALLOW_HTTP is enabled
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=False)
    stream_sync.sync(str(stream), bucket)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    dm = NuScenesDataModule(
        dataset=_dataset_config(version="v1.0-mini"),
        streaming_data_root=bucket,
        streaming_cache_dir=str(tmp_path / "cache"),
        selection={"train": {"groups": ["1"]}} if with_selection else None,
        sampling=SamplingConfig(strategy="target_count", num_samples=4) if with_selection else None,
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

    expected_train_dataset = "IndexedStreamingDataset" if with_selection else "NuScenesStreamingDataset"
    for rank in range(2):
        record = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert record["train_dataset"] == expected_train_dataset
        assert record["val_loader"] == "StreamingDataLoader"
        assert record["val_dataset"] == "NuScenesStreamingDataset"
        assert len(record["train_tokens"]) > 0
        assert len(record["val_tokens"]) > 0
        if with_selection:
            assert set(record["train_tokens"]) <= {f"train-{i}" for i in range(4)}
