"""
The dataset settings that a stream (an optimized litdata dataset) was stored with. A build pins them in the stream's
build_config.yaml; later builds (point_frustums.dataloaders.build_streaming) and trainings (NuScenesDataModule) compare
their own settings with it, since the stored samples cannot be changed on load.
"""

import json
from itertools import pairwise
from typing import Any, Optional

import yaml
from loguru import logger
from pytorch_lightning.utilities import rank_zero_only

from point_frustums.config_dataclasses.dataset import DatasetConfig
from point_frustums.utils import storage

BUILD_CONFIG_FILE = "build_config.yaml"

# The fields of DatasetConfig (nested ones dotted, "sensors.<field>" for every sensor) that change the stored samples or
# their target counts. Only active sensors are stored, so their fields are pinned only for those.
STORED_SAMPLE_FIELDS = (
    "name",
    "version",
    "sensors.active",
    "sensors.modality",
    "sensors.sweeps",
    "annotations.coos",
    "annotations.visibility",
    "annotations.class_aliases",
    "annotations.alias_to_class",
    "annotations.alias_to_category",
    "annotations.category_to_attributes",
    "load_velocity",
    "load_can",
)
# The fields that do not: the spherical channels are recomputed on load
IGNORED_DATASET_FIELDS = (
    "sensors.channels_out",
    "sensors.angle_of_view_degrees",
    "sensors.orientation_degrees",
    "sensors.resolution",
)


def stored_sample_config(dataset_config: DatasetConfig) -> dict:
    """The values of the STORED_SAMPLE_FIELDS, the sensor fields for the active sensors only."""
    config = {}
    for field in STORED_SAMPLE_FIELDS:
        group, _, name = field.partition(".")
        if group == "sensors":
            for sensor_id, sensor in dataset_config.sensors.items():
                if sensor.active:
                    config.setdefault("sensors", {}).setdefault(sensor_id, {})[name] = getattr(sensor, name)
        elif name:
            config.setdefault(group, {})[name] = getattr(getattr(dataset_config, group), name)
        else:
            config[group] = getattr(dataset_config, group)
    # Plain types (e.g. no OmegaConf containers) for a readable YAML file
    return json.loads(json.dumps(config))


def read_build_config(output_dir: str) -> Optional[dict]:
    """The pinned settings of a stream (its build_config.yaml, local or remote), None if it has none."""
    path = storage.join(output_dir, BUILD_CONFIG_FILE)
    return yaml.safe_load(storage.read_bytes(path)) if storage.exists(path) else None


def _flatten(config: dict) -> dict:
    """{"sensors": {"LIDAR_TOP": {"sweeps": 10}}, ...} -> {"sensors.LIDAR_TOP.sweeps": 10, ...}"""
    flat = {}
    for key, value in config.items():
        if key == "sensors":
            for sensor_id, sensor in (value or {}).items():
                flat.update({f"sensors.{sensor_id}.{name}": v for name, v in (sensor or {}).items()})
        elif key == "annotations":
            flat.update({f"annotations.{name}": v for name, v in (value or {}).items()})
        else:
            flat[key] = value
    return flat


def _with_order(field: str, value: Any) -> Any:
    """
    A dict as its list of items where the order changes the labels (dicts compare equal in any order): the attributes
    are numbered in the order of category_to_attributes, and a category gets the first class of alias_to_class whose
    prefix it starts with, which depends on the order only if one prefix starts with another.
    """
    if not isinstance(value, dict):
        return value
    # In sorted order, a value that is a prefix of any other is a prefix of the one after it
    ordered = field == "annotations.category_to_attributes" or (
        field == "annotations.alias_to_class" and any(b.startswith(a) for a, b in pairwise(sorted(value.values())))
    )
    return list(value.items()) if ordered else value


def stored_sample_differences(
    pinned: dict, current: dict, labels: tuple[str, str] = ("stream", "config")
) -> dict[str, str]:
    """
    The fields in which the pinned settings of a stream and the current ones (both as from stored_sample_config) differ,
    each with a text of both values, named by the labels: {"sensors.LIDAR_TOP.sweeps": "10 (stream) != 5 (config)"}. The
    text says None for a field that one of them lacks, e.g. of a sensor that is not active.
    """
    pinned, current = _flatten(pinned), _flatten(current)
    return {
        field: f"{pinned.get(field)!r} ({labels[0]}) != {current.get(field)!r} ({labels[1]})"
        for field in sorted(set(pinned) | set(current))
        if _with_order(field, pinned.get(field)) != _with_order(field, current.get(field))
    }


def format_differences(differences: dict[str, str]) -> str:
    return "".join(f"\n  {field}: {values}" for field, values in differences.items())


def build_differences(stream: str, dataset_config: DatasetConfig) -> dict[str, str]:
    """The stored_sample_differences that forbid to add samples to a stream; none for one without build_config.yaml."""
    pinned = read_build_config(stream)
    if pinned is None:
        return {}
    return stored_sample_differences(pinned.get("dataset") or {}, stored_sample_config(dataset_config))


def _is_pinned(pinned: dict, field: str) -> bool:
    """Whether the stream tells the value of a field. A sensor that it does not list is told: it is not stored."""
    group, *path = field.split(".")
    if not path:
        return group in pinned
    if pinned.get(group) is None:
        return False
    if group == "sensors":
        sensor_id, name = path
        return sensor_id not in pinned[group] or name in (pinned[group][sensor_id] or {})
    return path[0] in pinned[group]


def check_stream_config(stream: str, dataset_config: DatasetConfig) -> None:
    """
    Refuse to read a stream whose samples were stored with other settings than the config has. What the stream does not
    pin (it has no build_config.yaml, or one from before a field was added) cannot be checked and is only warned about.
    A sensor that is stored but not active in the config is refused as well: the collate function has no place for it.
    """
    pinned = (read_build_config(stream) or {}).get("dataset") or {}
    differences = stored_sample_differences(pinned, stored_sample_config(dataset_config))
    # The version only selects the metadata tables of the raw dataset, which reading a stream does not use: configs name
    # v1.0-mini to train on a stream of v1.0-trainval without its metadata.
    differences.pop("version", None)
    unpinned = [field for field in differences if not _is_pinned(pinned, field)]
    if unpinned:
        path = storage.join(stream, BUILD_CONFIG_FILE)
        missing = (
            f"{path} does not hold {', '.join(unpinned)}" if pinned else f"There are no dataset settings in {path}"
        )
        rank_zero_only(logger.warning)(
            f"{missing}: cannot check that the samples of the stream were stored with the settings of this config"
        )
    if mismatches := {field: values for field, values in differences.items() if field not in unpinned}:
        raise RuntimeError(
            f"The samples of the stream {stream} were stored with other dataset settings than this config has:"
            f"{format_differences(mismatches)}\nChange data.dataset in the config to the values of the stream, or build "
            "another stream with the settings of the config (python -m point_frustums.dataloaders.build_streaming "
            "--output <new stream> --config <config>)."
        )
