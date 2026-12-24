"""The comparison of a training's dataset settings with those of the stream it reads (build_config.yaml)."""

import dataclasses
import os

import pytest
import pytorch_lightning as pl
import yaml
from loguru import logger
from pytorch_lightning.demos.boring_classes import BoringModel

from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor
from point_frustums.dataloaders import nuscenes
from point_frustums.dataloaders.nuscenes import NuScenesDataModule
from point_frustums.dataloaders.stream_config import BUILD_CONFIG_FILE, stored_sample_config
from point_frustums.utils import storage


def _sensor(modality: str, active: bool, sweeps: int | None = None) -> Sensor:
    return Sensor(
        active=active,
        modality=modality,
        channels_out=["x", "y", "z"],
        angle_of_view_degrees={"polar": 40, "azimuthal": 360},
        orientation_degrees={"polar": 0, "azimuthal": 0},
        sweeps=sweeps,
    )


ANNOTATIONS = Annotations(
    coos="LIDAR_TOP",
    visibility=0,
    class_aliases=["car", "pedestrian"],
    alias_to_class={"car": "vehicle.car", "pedestrian": "human.pedestrian"},
    alias_to_category={"car": "vehicle", "pedestrian": "pedestrian"},
    category_to_attributes={"vehicle": ["parked", "moving"], "pedestrian": ["moving", "standing"]},
)
CONFIG = DatasetConfig(
    name="NuScenes",
    version="v1.0-trainval",
    sensors={"LIDAR_TOP": _sensor("lidar", True, sweeps=10), "CAM_FRONT": _sensor("camera", False)},
    annotations=ANNOTATIONS,
    load_velocity=True,
    load_can=True,
)


def _annotations(**changes) -> DatasetConfig:
    return dataclasses.replace(CONFIG, annotations=dataclasses.replace(ANNOTATIONS, **changes))


def _sensors(**sensors) -> DatasetConfig:
    return dataclasses.replace(CONFIG, sensors={**CONFIG.sensors, **sensors})


def _reversed(mapping: dict) -> dict:
    return dict(reversed(mapping.items()))


def _pin(stream: str, dataset: DatasetConfig | dict) -> None:
    dataset = dataset if isinstance(dataset, dict) else stored_sample_config(dataset)
    content = yaml.safe_dump({"dataset": dataset, "chunk_bytes": "64MB"}, sort_keys=False)
    storage.write_bytes(content.encode(), storage.join(stream, BUILD_CONFIG_FILE))


def _datamodule(dataset: DatasetConfig, stream: str | None) -> NuScenesDataModule:
    return NuScenesDataModule(dataset=dataset, streaming_data_root=stream)


class _RankRecorder(NuScenesDataModule):
    """Leaves a file per rank that refuses the stream; the other rank gets time to do so before the first exit ends it."""

    def setup(self, stage: str) -> None:
        try:
            super().setup(stage)
        except RuntimeError:
            with open(os.path.join(self.ranks, str(self.trainer.global_rank)), "w", encoding="utf-8"):
                pass
            self.trainer.strategy.barrier()
            raise


@pytest.fixture(autouse=True)
def _no_raw_dataset(monkeypatch):
    """The stream is checked without a root of the raw dataset, whose absence would be warned about."""
    monkeypatch.setattr(nuscenes, "data_root_getter", lambda *args, **kwargs: None)


@pytest.fixture
def warnings():
    messages = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink)


@pytest.mark.parametrize(
    ("pinned", "config", "expected"),
    [
        (
            CONFIG,
            _annotations(class_aliases=["pedestrian", "car"]),
            "annotations.class_aliases: ['car', 'pedestrian'] (stream) != ['pedestrian', 'car'] (config)",
        ),
        (
            CONFIG,
            _sensors(LIDAR_TOP=_sensor("lidar", True, sweeps=5)),
            "sensors.LIDAR_TOP.sweeps: 10 (stream) != 5 (config)",
        ),
        # A sensor that the stream lacks, and one that it has but the batch has no place for
        (
            CONFIG,
            _sensors(CAM_FRONT=_sensor("camera", True)),
            "sensors.CAM_FRONT.active: None (stream) != True (config)",
        ),
        (
            _sensors(CAM_FRONT=_sensor("camera", True)),
            CONFIG,
            "sensors.CAM_FRONT.active: True (stream) != None (config)",
        ),
        # The attributes are numbered in the order of the categories
        (
            CONFIG,
            _annotations(category_to_attributes=_reversed(ANNOTATIONS.category_to_attributes)),
            "annotations.category_to_attributes",
        ),
        # The first prefix that fits decides the class
        (
            _annotations(alias_to_class={"car": "vehicle", "pedestrian": "vehicle.bicycle"}),
            _annotations(alias_to_class={"pedestrian": "vehicle.bicycle", "car": "vehicle"}),
            "annotations.alias_to_class",
        ),
    ],
    ids=["class-order", "sweeps", "sensor-not-stored", "sensor-not-active", "attribute-order", "class-prefix-order"],
)
def test_training_refuses_a_stream_with_other_settings(tmp_path, pinned, config, expected):
    """Ensure that a stream stored with other settings is refused with the field, both values, the stream and a fix."""
    _pin(str(tmp_path), pinned)
    with pytest.raises(RuntimeError) as error:
        _datamodule(config, str(tmp_path)).setup("fit")
    message = str(error.value)
    assert expected in message and str(tmp_path) in message
    assert "Change data.dataset in the config" in message and "build_streaming --output" in message
    assert "sensors.LIDAR_TOP.active" not in message and "load_can" not in message


@pytest.mark.parametrize(
    "config",
    [
        CONFIG,
        dataclasses.replace(CONFIG, version="v1.0-mini"),
        _annotations(visibility=0.0, class_aliases=("car", "pedestrian")),
        _annotations(
            alias_to_class=_reversed(ANNOTATIONS.alias_to_class),
            alias_to_category=_reversed(ANNOTATIONS.alias_to_category),
        ),
    ],
    ids=["equal", "version", "number-and-sequence-types", "order-without-effect"],
)
def test_training_accepts_settings_with_the_same_samples(tmp_path, warnings, config):
    """Ensure that settings that select the same stored samples are accepted, among them another metadata version."""
    _pin(str(tmp_path), CONFIG)
    _datamodule(config, str(tmp_path)).setup("fit")
    assert warnings == []


def test_stream_without_pinned_settings_warns(tmp_path, warnings):
    """Ensure that a stream without build_config.yaml is read with one warning, on rank 0 only, and stays unpinned."""
    datamodule = _datamodule(CONFIG, str(tmp_path))
    datamodule.setup("fit")
    assert len(warnings) == 1 and str(tmp_path / BUILD_CONFIG_FILE) in warnings[0]
    assert list(tmp_path.iterdir()) == []


def test_only_rank_zero_warns(tmp_path, warnings, monkeypatch):
    """Ensure that the other ranks of a distributed run do not repeat the warning."""
    monkeypatch.setattr(pl.utilities.rank_zero_only, "rank", 1)
    _datamodule(CONFIG, str(tmp_path)).setup("fit")
    assert warnings == []


def test_field_that_an_older_stream_does_not_pin_warns(tmp_path, warnings):
    """Ensure that a field missing in build_config.yaml is warned about, and that the others are still compared."""
    pinned = stored_sample_config(CONFIG)
    del pinned["load_can"], pinned["sensors"]["LIDAR_TOP"]["sweeps"], pinned["annotations"]["visibility"]
    _pin(str(tmp_path), pinned)
    _datamodule(CONFIG, str(tmp_path)).setup("fit")
    assert len(warnings) == 1
    assert "does not hold annotations.visibility, load_can, sensors.LIDAR_TOP.sweeps:" in warnings[0]
    with pytest.raises(RuntimeError, match="annotations.coos") as error:
        _datamodule(_annotations(coos="EGO"), str(tmp_path)).setup("fit")
    assert "load_can" not in str(error.value)


def test_null_settings_count_as_not_pinned(tmp_path, warnings):
    """Ensure that a null in place of the settings of the annotations or a sensor reads like missing ones."""
    pinned = stored_sample_config(CONFIG) | {"annotations": None, "sensors": {"LIDAR_TOP": None}}
    _pin(str(tmp_path), pinned)
    _datamodule(CONFIG, str(tmp_path)).setup("fit")
    assert len(warnings) == 1
    assert "annotations.coos" in warnings[0] and "sensors.LIDAR_TOP.sweeps" in warnings[0]


def test_remote_stream_is_checked_and_not_written(bucket, warnings):
    """Ensure that the settings of a stream in a bucket are compared as well, and that a training never pins any."""
    storage.write_bytes(b"{}", storage.join(bucket, "train", "index.json"))
    _datamodule(CONFIG, bucket).setup("fit")
    assert len(warnings) == 1 and list(storage.list_files(bucket)) == ["train/index.json"]
    _pin(bucket, CONFIG)
    _datamodule(CONFIG, bucket).setup("fit")
    with pytest.raises(RuntimeError, match="annotations.coos"):
        _datamodule(_annotations(coos="EGO"), bucket).setup("fit")


def test_without_a_stream_nothing_is_checked(warnings):
    """Ensure that a datamodule that reads the raw dataset is unaffected."""
    _datamodule(CONFIG, None).setup("fit")
    assert warnings == []


@pytest.mark.parametrize("entry_point", ["fit", "validate", "test", "predict"])
def test_every_trainer_entry_point_checks_the_stream(tmp_path, entry_point):
    """Ensure that fit, validate, test and predict all refuse a mismatching stream before they read it."""
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    _pin(str(tmp_path), CONFIG)
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_model_summary=False
    )
    datamodule = _datamodule(_annotations(coos="EGO"), str(tmp_path))
    with pytest.raises(RuntimeError, match="annotations.coos"):
        getattr(trainer, entry_point)(BoringModel(), datamodule=datamodule)


def test_prepare_data_adds_no_split_with_other_settings(tmp_path, warnings, monkeypatch):
    """Ensure that a missing split is only built into a stream that was built with the same settings and version."""
    built = []
    monkeypatch.setattr(NuScenesDataModule, "optimize_split", lambda self, output_dir, split: built.append(split))
    _datamodule(CONFIG, str(tmp_path)).prepare_data()  # a new stream
    assert built == ["train", "val", "test"] and warnings == []
    built.clear()
    (tmp_path / "train").mkdir()
    _datamodule(CONFIG, str(tmp_path)).prepare_data()  # nothing pinned
    assert built == ["val", "test"]
    assert "['val', 'test']" in warnings.pop() and warnings == []
    _pin(str(tmp_path), CONFIG)
    _datamodule(CONFIG, str(tmp_path)).prepare_data()
    assert built == ["val", "test"] * 2 and warnings == []
    _datamodule(dataclasses.replace(CONFIG, version="v1.0-mini"), str(tmp_path)).prepare_data()
    assert built == ["val", "test"] * 2
    assert len(warnings) == 1 and "['val']" in warnings[0] and "version" in warnings[0]


def test_every_rank_refuses_the_stream(tmp_path):
    """Ensure that all ranks of a distributed run raise, so that none is left waiting for the others."""
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    _pin(str(tmp_path), CONFIG)
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    datamodule = _RankRecorder(dataset=_annotations(coos="EGO"), streaming_data_root=str(tmp_path))
    datamodule.ranks = str(ranks)
    trainer = pl.Trainer(
        accelerator="cpu", devices=2, strategy="ddp_spawn", logger=False, enable_checkpointing=False,
        enable_model_summary=False,
    )  # fmt: skip
    with pytest.raises(Exception, match="annotations.coos"):
        trainer.fit(BoringModel(), datamodule=datamodule)
    assert sorted(path.name for path in ranks.iterdir()) == ["0", "1"]
