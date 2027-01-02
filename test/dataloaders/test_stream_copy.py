import json
import shutil
from collections import namedtuple

import pytest
import pytorch_lightning as pl
import torch
from loguru import logger

from point_frustums.dataloaders import stream_copy
from point_frustums.dataloaders.nuscenes import NuScenesDataModule
from point_frustums.dataloaders.sampling import SamplingConfig, write_target_counts
from point_frustums.utils import catalog, stream_sync

from ..utils.test_catalog import make_stream
from .test_datamodule_streaming_ddp import _dataset_config, _make_nuscenes_stream, _RecordingModule


@pytest.fixture
def warnings():
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(sink)


def _upload(tmp_path, bucket):
    """A stream of two groups in the bucket, which pins no dataset settings."""
    stream = make_stream(tmp_path / "stream", big=False)
    (stream / "build_config.yaml").unlink()
    stream_sync.sync(str(stream), bucket)


def _datamodule(root, cache, **kwargs):
    settings = {"sampling": SamplingConfig(strategy="target_count", num_samples=8), **kwargs}
    datamodule = NuScenesDataModule(
        dataset=_dataset_config(version="v1.0-mini"),
        streaming_data_root=str(root),
        streaming_cache_dir=str(cache),
        batch_size=2,
        num_workers=0,
        drop_last=False,
        **settings,
    )
    datamodule.data_root = None
    return datamodule


def _held(copy, split="train"):
    return sorted(path.name for path in (copy / split).glob("*.bin"))


def test_only_the_selected_chunks_are_copied_and_trainings_share_them(tmp_path, bucket):
    """Ensure that a training copies the chunks of its selection, and that its view leaves out those of another one."""
    _upload(tmp_path, bucket)
    first = _datamodule(bucket, tmp_path / "cache", selection={"train": {"groups": ["1"]}, "val": {"groups": ["1"]}})
    first.prepare_data()
    (copy,) = [path for path in (tmp_path / "cache" / "streams").iterdir() if path.is_dir()]
    names = set(catalog.read_selection(bucket, "train", {"groups": ["1"]}))
    assert set(_held(copy)) == names and len(names) == 2

    second = _datamodule(bucket, tmp_path / "cache", selection={"train": {"groups": ["2"]}, "val": {"groups": ["1"]}})
    second.prepare_data()
    assert len(_held(copy)) == 4, "the copy holds what both read"
    for datamodule, group in ((first, "1"), (second, "2")):
        datamodule.setup("fit")
        view = datamodule.split_view("train")
        assert view.input_dir.startswith(str(tmp_path / "cache")) and view.index_path is None
        assert {entry["group"] for entry in view.entries.values()} == {group}
        # The run records what it read under the stream's own name
        assert set(datamodule.selected_chunks()) == {bucket}


def test_what_the_cache_may_not_hold_stays_in_the_bucket(tmp_path, bucket, warnings, monkeypatch):
    """Ensure that nothing is copied beyond the cache budget, the free space or without weighted sampling."""
    _upload(tmp_path, bucket)
    for settings in ({"streaming_cache_size": 1}, {"sampling": None}):
        datamodule = _datamodule(bucket, tmp_path / "cache", **settings)
        datamodule.prepare_data()
        assert not (tmp_path / "cache" / "streams").exists()
        assert datamodule.split_view("train").input_dir == f"{bucket}/train"
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(stream_copy.shutil, "disk_usage", lambda _: Usage(1, 1, 0))
    datamodule = _datamodule(bucket, tmp_path / "cache")
    datamodule.prepare_data()
    datamodule.setup("fit")
    assert any("Not copying" in message and "free" in message for message in warnings)
    assert datamodule.split_view("train").input_dir == f"{bucket}/train"


def test_a_copy_that_lacks_a_chunk_is_not_read(tmp_path, bucket):
    """Ensure that a copy is read only if it holds every chunk of the split with the hash of the bucket's catalog."""
    _upload(tmp_path, bucket)
    entries = catalog.read_selection(bucket, "train")
    some = dict(list(entries.items())[:2])
    cache = str(tmp_path / "cache")
    assert stream_copy.copied(bucket, cache, "train", some) is None
    stream_copy.copy_chunks(bucket, cache, {"train": some})
    assert stream_copy.copied(bucket, cache, "train", some) == stream_copy.copy_dir(bucket, cache)
    assert stream_copy.copied(bucket, cache, "train", entries) is None
    name = next(iter(some))
    assert stream_copy.copied(bucket, cache, "train", {name: {**some[name], "sha256": "other"}}) is None


def test_every_rank_reads_the_copy(tmp_path, bucket):
    """Ensure that in 2-process CPU DDP, where one rank makes the copy, both train from it."""
    stream = _make_nuscenes_stream(tmp_path / "stream", include_test=False)
    for split, n in (("train", 8), ("val", 4)):
        write_target_counts(
            str(stream / split), torch.ones((n, 3), dtype=torch.int64), [f"{split}-{i}" for i in range(n)]
        )
    catalog.init(str(stream), group="1")
    stream_sync.sync(str(stream), bucket)
    shutil.rmtree(stream)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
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
    trainer.fit(_InputDirModule(str(out_dir)), datamodule=_datamodule(bucket, tmp_path / "cache"))
    for rank in range(2):
        dirs = json.loads((out_dir / f"inputs{rank}.json").read_text(encoding="utf-8"))
        assert all(path.startswith(str(tmp_path / "cache")) for path in dirs), dirs
        record = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert len(record["train_tokens"]) > 0 and len(record["val_tokens"]) > 0


class _InputDirModule(_RecordingModule):
    """Records also where each rank reads its splits from."""

    def on_fit_end(self):
        super().on_fit_end()
        dirs = [self.trainer.datamodule.split_view(split).input_dir for split in ("train", "val")]
        with open(f"{self.out_dir}/inputs{self.global_rank}.json", "w", encoding="utf-8") as f:
            json.dump(dirs, f)
