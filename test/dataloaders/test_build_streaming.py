import dataclasses
import io
import json
import os
from pathlib import Path
import signal
import tarfile
import types
import typing

import pytest
import torch
import yaml
from loguru import logger
from litdata import StreamingDataset

from point_frustums import ROOT_DIR
from point_frustums.config_dataclasses.dataset import Annotations, DatasetConfig, Sensor
from point_frustums.dataloaders import build_streaming, describe, stream_config
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.dataloaders.nuscenes import NuScenesStreamingDataset, compact_lidar, expand_lidar
from point_frustums.utils import catalog, storage, stream_sync
from point_frustums.dataloaders.sampling import (
    count_targets_streaming,
    num_streaming_items,
    read_target_counts,
    write_target_counts,
)

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "point_frustums.yaml")


def _mini_root():
    # Read the configured data root without data_root_getter, which prompts for missing roots and rewrites the file
    path = os.path.join(ROOT_DIR, "..", ".data-root.yaml")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        root = (yaml.safe_load(f) or {}).get("NuScenes", {}).get("v1.0-mini")
    return root if root is not None and os.path.isdir(os.path.join(root, "v1.0-mini")) else None


def test_parse_parts():
    assert build_streaming.parse_parts("1-3,5") == [1, 2, 3, 5]
    assert build_streaming.parse_parts("10") == [10]
    with pytest.raises(ValueError):
        build_streaming.parse_parts("0-2")


def test_compact_lidar_round_trip():
    xyz = torch.randn(1000, 3) * 40
    intensity = torch.randint(0, 256, (1000, 1)).float()
    timestamp = torch.rand(1000, 1) * 0.5
    sph = cart_to_sph_torch(xyz)
    pc = torch.cat((xyz, intensity, timestamp, sph), dim=1)
    stored = compact_lidar(pc)
    assert stored["xyz"].dtype == torch.float32 and stored["intensity_timestamp"].dtype == torch.float16
    restored = expand_lidar(stored)
    # Geometry and intensity are exact, the timestamp is rounded to float16 (spacing <= 2^-12 s below 0.5 s)
    torch.testing.assert_close(restored[:, :4], pc[:, :4], rtol=0, atol=0)
    torch.testing.assert_close(restored[:, 4], pc[:, 4], rtol=0, atol=2**-12)
    torch.testing.assert_close(restored[:, 5:], pc[:, 5:], rtol=0, atol=0)
    # Point clouds stored in full (caches built before the compact format) pass through
    assert expand_lidar(pc) is pc


def test_download_and_extract_streams_tgz(tmp_path):
    source = tmp_path / "source" / "samples" / "LIDAR_TOP"
    source.mkdir(parents=True)
    (source / "a.pcd.bin").write_bytes(b"a" * 100)
    (source / "b.pcd.bin").write_bytes(b"b" * 50)
    archive = tmp_path / "part.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "source" / "samples", arcname="samples")

    dest = tmp_path / "root"
    files = build_streaming.download_and_extract(archive.as_uri(), str(dest))
    assert sorted(Path(os.path.relpath(f, dest)).as_posix() for f in files) == [
        "samples/LIDAR_TOP/a.pcd.bin",
        "samples/LIDAR_TOP/b.pcd.bin",
    ]
    assert (dest / "samples" / "LIDAR_TOP" / "a.pcd.bin").read_bytes() == b"a" * 100

    build_streaming.remove_files(files, str(dest))
    assert not (dest / "samples").exists()
    assert dest.exists()


def test_download_and_extract_keeps_preexisting_files(tmp_path):
    # Files that are on disk already (e.g. v1.0-mini, a subset of trainval) must not be returned for removal
    source = tmp_path / "source" / "samples" / "LIDAR_TOP"
    source.mkdir(parents=True)
    (source / "a.pcd.bin").write_bytes(b"a" * 100)
    (source / "b.pcd.bin").write_bytes(b"b" * 50)
    archive = tmp_path / "part.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "source" / "samples", arcname="samples")

    dest = tmp_path / "root"
    (dest / "samples" / "LIDAR_TOP").mkdir(parents=True)
    (dest / "samples" / "LIDAR_TOP" / "a.pcd.bin").write_bytes(b"a" * 100)
    files = build_streaming.download_and_extract(archive.as_uri(), str(dest))
    assert [Path(os.path.relpath(f, dest)).as_posix() for f in files] == ["samples/LIDAR_TOP/b.pcd.bin"]

    build_streaming.remove_files(files, str(dest))
    assert (dest / "samples" / "LIDAR_TOP" / "a.pcd.bin").exists()
    assert not (dest / "samples" / "LIDAR_TOP" / "b.pcd.bin").exists()


def _part_archive(tmp_path, files: dict[str, bytes]):
    source = tmp_path / "source"
    for name, content in files.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    archive = tmp_path / "part.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / "samples", arcname="samples")
    return archive


def test_download_and_extract_resumes_interrupted_part(tmp_path, monkeypatch):
    archive = _part_archive(tmp_path, {f"samples/LIDAR_TOP/{c}.pcd.bin": c.encode() * 100 for c in "abc"})
    dest = tmp_path / "root"
    (dest / "samples" / "LIDAR_TOP").mkdir(parents=True)
    (dest / "samples" / "LIDAR_TOP" / "mini.pcd.bin").write_bytes(b"m")  # On disk before, e.g. v1.0-mini
    file_list = str(dest / ".build-part-01.files")

    # Interrupt the extraction of the second file after it was created (truncated)
    extract, calls = tarfile.TarFile.extract, []

    def interrupted_extract(self, member, path="", **kwargs):
        if member.isfile():
            calls.append(member.name)
            if len(calls) == 2:
                (dest / member.name).write_bytes(b"truncated")
                raise KeyboardInterrupt
        return extract(self, member, path, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "extract", interrupted_extract)
    with pytest.raises(KeyboardInterrupt):
        build_streaming.download_and_extract(archive.as_uri(), str(dest), file_list=file_list)
    assert len(build_streaming.read_file_list(file_list)) == 2
    monkeypatch.setattr(tarfile.TarFile, "extract", extract)

    # The resumed extraction overwrites the (possibly truncated) files of the interrupted one and returns them as well
    files = build_streaming.download_and_extract(archive.as_uri(), str(dest), file_list=file_list)
    assert sorted(Path(os.path.relpath(f, dest)).as_posix() for f in files) == [
        f"samples/LIDAR_TOP/{c}.pcd.bin" for c in "abc"
    ]
    assert sorted(build_streaming.read_file_list(file_list)) == sorted(files)
    for c in "abc":
        assert (dest / "samples" / "LIDAR_TOP" / f"{c}.pcd.bin").read_bytes() == c.encode() * 100

    build_streaming.remove_files(build_streaming.read_file_list(file_list), str(dest))
    assert os.listdir(dest / "samples" / "LIDAR_TOP") == ["mini.pcd.bin"]


def test_part_url_prefers_source_dir(tmp_path):
    archive = build_streaming.part_archive("v1.0-trainval", 4)
    assert (
        build_streaming.part_url("v1.0-trainval", 4, "https://host/v1.0", str(tmp_path))
        == f"https://host/v1.0/{archive}"
    )
    (tmp_path / archive).write_bytes(b"")
    assert (
        build_streaming.part_url("v1.0-trainval", 4, "https://host/v1.0", str(tmp_path))
        == (tmp_path / archive).as_uri()
    )


def _write_split(split_dir, chunk_sizes: list[int], counts: bool = True):
    split_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        {"filename": f"chunk-0-{i}.bin", "chunk_size": n, "chunk_bytes": 10 * n, "dim": None}
        for i, n in enumerate(chunk_sizes)
    ]
    for chunk in chunks:
        (split_dir / chunk["filename"]).write_bytes(b"")
    (split_dir / "index.json").write_text(json.dumps({"chunks": chunks, "config": {}}))
    if counts:
        n = sum(chunk_sizes)
        write_target_counts(str(split_dir), torch.ones((n, 3), dtype=torch.int64), [f"token-{i}" for i in range(n)])


def _without_info(entry: dict) -> dict:
    return {key: value for key, value in entry.items() if key in build_streaming.SPLITS}


def test_format_parts():
    assert build_streaming.format_parts([5, 1, 2, 3]) == "1-3,5"
    assert build_streaming.format_parts([4]) == "4"
    assert build_streaming.parse_parts(build_streaming.format_parts([1, 2, 4, 6, 7])) == [1, 2, 4, 6, 7]


def _fake_datamodule(n_classes: int = 3):
    return types.SimpleNamespace(
        nuscenes_split=lambda split: None,
        dataset=types.SimpleNamespace(
            name="NuScenes", version="v1.0-trainval", annotations=types.SimpleNamespace(n_classes=n_classes)
        ),
    )


BUILD = {"commit": "c", "build_config_sha256": "h", "sources": [], "built_at": "t", "host": "local"}


@pytest.mark.parametrize(
    ("stored", "backfill"),
    [
        # Parts 1-5 of the local trainval stream were built with only parts_done
        ({"parts_done": [1, 2, 3, 4, 5]}, "1-5"),
        # Not contiguous, and before a part with an entry
        ({"schema": 1, "parts_done": [1, 2, 3, 5], "parts": {"5": {"train": {"items": 3, "chunks": 1, "bytes": 30}}}}, "1-3"),
    ],
)  # fmt: skip
def test_build_state_backfill_and_part_entries(tmp_path, stored, backfill):
    _write_split(tmp_path / "train", [2, 4, 3])
    _write_split(tmp_path / "val", [5])
    (tmp_path / build_streaming.STATE_FILE).write_text(json.dumps(stored))
    totals = {"train": {"items": 9, "chunks": 3, "bytes": 90}, "val": {"items": 5, "chunks": 1, "bytes": 50}}

    state = build_streaming.StreamingBuild(_fake_datamodule(), str(tmp_path))
    assert state.totals == build_streaming.stream_totals(str(tmp_path)) == totals
    assert list(state.parts)[0] == backfill and state.parts[backfill]["built_at"] is None
    accounted = [_without_info(entry) for entry in state.parts.values()]
    assert build_streaming._unaccounted(totals, accounted) == {
        split: {"items": 0, "chunks": 0, "bytes": 0} for split in totals
    }
    state.write_state()
    assert build_streaming.StreamingBuild(_fake_datamodule(), str(tmp_path)).state() == state.state()

    # The next part: everything that the entries do not account for
    state.start_part(6)
    assert json.loads((tmp_path / build_streaming.STATE_FILE).read_text())["in_progress"]["part"] == 6
    _write_split(tmp_path / "train", [2, 4, 3, 7])
    state.mark_done(6, source="mirror")
    written = json.loads((tmp_path / build_streaming.STATE_FILE).read_text())
    assert written["schema"] == build_streaming.STATE_SCHEMA and written["in_progress"] is None
    assert written["parts_done"] == sorted(stored["parts_done"] + [6]) and list(written["parts"])[-1] == "6"
    assert _without_info(written["parts"]["6"]) == {
        "train": {"items": 7, "chunks": 1, "bytes": 70},
        "val": {"items": 0, "chunks": 0, "bytes": 0},
    }
    assert written["parts"]["6"]["source"] == "mirror" and "commit" in written["parts"]["6"]


def test_build_state_of_remote_output(tmp_path, bucket):
    # A stream built with --output s3:// before the bookkeeping. (Optimizing into the local S3 server is not tested:
    # litdata uploads through obstore, which refuses its plain http in the spawned workers.)
    local = tmp_path / "local"
    _write_split(local / "train", [2, 4])
    _write_split(local / "val", [5])
    (local / build_streaming.STATE_FILE).write_text(json.dumps({"parts_done": [1, 2]}))
    for rel in storage.list_files(str(local)):
        storage.write_file(str(local / rel), storage.join(bucket, rel))

    state = build_streaming.StreamingBuild(_fake_datamodule(), bucket)
    assert state.totals == build_streaming.stream_totals(str(local))
    assert list(state.parts) == ["1-2"] and _without_info(state.parts["1-2"]) == state.totals
    state.start_part(3)
    assert json.loads(storage.read_bytes(storage.join(bucket, build_streaming.STATE_FILE)))["in_progress"]["part"] == 3
    state.mark_done(3)
    reloaded = build_streaming.StreamingBuild(_fake_datamodule(), bucket)
    assert reloaded.state() == state.state() and list(reloaded.parts) == ["1-2", "3"]
    # The catalog of a bucket output hashes the objects
    reloaded.update_catalog("train", 3, BUILD)
    entries = catalog.loads(storage.read_bytes(storage.join(bucket, "train", catalog.CATALOG_FILE)))["chunks"]
    assert entries["chunk-0-0.bin"]["sha256"] == storage.sha256_file(str(local / "train" / "chunk-0-0.bin"))


def test_catalog_tags_the_chunks_of_each_part(tmp_path):
    """Ensure that the catalog gets an entry per new chunk with the part and the build that added it and the terms."""
    _write_split(tmp_path / "train", [2, 4])
    (tmp_path / build_streaming.STATE_FILE).write_text(json.dumps({"parts_done": [1]}))
    state = build_streaming.StreamingBuild(_fake_datamodule(), str(tmp_path))
    assert state.uncataloged_splits() == ["train"]
    state.update_catalog("train", 1, BUILD)
    state.update_catalog("val", 1, BUILD)  # no index, no catalog
    assert state.uncataloged_splits() == [] and not (tmp_path / "val" / catalog.CATALOG_FILE).exists()
    _write_split(tmp_path / "train", [2, 4, 3])
    state = build_streaming.StreamingBuild(_fake_datamodule(), str(tmp_path))
    second = {**BUILD, "built_at": "u", "sources": [{"name": "v1.0-trainval02_blobs_lidar.tgz", "sha256": None}]}
    state.update_catalog("train", 2, second)
    cat = catalog.loads((tmp_path / "train" / catalog.CATALOG_FILE).read_bytes())
    entries = cat["chunks"]
    first_id, second_id = catalog.build_id(BUILD), catalog.build_id(second)
    assert {name: (e["group"], e["seq"], e["items"], e["build"]) for name, e in entries.items()} == {
        "chunk-0-0.bin": ("1", 0, 2, first_id), "chunk-0-1.bin": ("1", 1, 4, first_id),
        "chunk-0-2.bin": ("2", 2, 3, second_id),
    }  # fmt: skip
    assert cat["builds"] == {first_id: BUILD, second_id: second}
    assert cat["dataset"] == {"id": "nuscenes/v1.0-trainval", "terms": build_streaming.NUSCENES_TERMS}
    assert len(list((tmp_path / "train" / catalog.HISTORY_DIR).iterdir())) == 1
    assert entries["chunk-0-2.bin"]["tokens"] == ["token-6", "token-7", "token-8"]
    # A chunk that a cancelled sync cataloged but did not index yet is not an orphan
    entries["chunk-0-9.bin"] = entries["chunk-0-2.bin"]
    (tmp_path / "train" / catalog.CATALOG_FILE).write_bytes(catalog.dumps({**cat, "chunks": entries}))
    (tmp_path / "train" / "chunk-0-9.bin").write_bytes(b"")
    (tmp_path / "train" / "chunk-0-8.bin").write_bytes(b"")
    assert build_streaming.remove_orphaned_chunks(str(tmp_path / "train")) == ["chunk-0-8.bin"]


def test_restore_split_after_interrupted_part(tmp_path):
    split_dir = tmp_path / "train"
    _write_split(split_dir, [2])
    build_streaming.snapshot_split(str(split_dir))
    # Interrupted after optimizing a part (index.json with its chunk) but before writing the target counts
    _write_split(split_dir, [2, 3], counts=False)
    (split_dir / "chunk-1-0.bin").write_bytes(b"")  # Written by another worker before the index was merged
    assert read_target_counts(str(split_dir)) is None

    assert build_streaming.restore_split(str(split_dir))
    assert read_target_counts(str(split_dir))["sample_tokens"] == ["token-0", "token-1"]
    assert build_streaming.remove_orphaned_chunks(str(split_dir)) == ["chunk-0-1.bin", "chunk-1-0.bin"]
    assert sorted(f for f in os.listdir(split_dir) if f.startswith("chunk-")) == ["chunk-0-0.bin"]


def test_restore_split_without_index(tmp_path):
    # Interrupted while litdata merged the index.json of the part: restored from the restore point
    split_dir = tmp_path / "train"
    _write_split(split_dir, [2])
    build_streaming.snapshot_split(str(split_dir))
    (split_dir / "chunk-0-1.bin").write_bytes(b"")
    os.remove(split_dir / "index.json")
    assert build_streaming.restore_split(str(split_dir))
    assert read_target_counts(str(split_dir))["sample_tokens"] == ["token-0", "token-1"]
    assert build_streaming.remove_orphaned_chunks(str(split_dir)) == ["chunk-0-1.bin"]


def test_remove_orphaned_chunks_keeps_unindexed_split(tmp_path):
    split_dir = tmp_path / "train"
    _write_split(split_dir, [2, 3])
    os.remove(split_dir / "index.json")
    # Parts are done (the default): a lost index.json must not delete the whole split
    with pytest.raises(RuntimeError, match="no index.json"):
        build_streaming.remove_orphaned_chunks(str(split_dir))
    assert len([f for f in os.listdir(split_dir) if f.startswith("chunk-")]) == 2
    # An interrupted first optimize (no part done): the chunks are removed
    assert build_streaming.remove_orphaned_chunks(str(split_dir), allow_unindexed=True) == [
        "chunk-0-0.bin",
        "chunk-0-1.bin",
    ]


def test_restore_split_requires_matching_restore_point(tmp_path):
    split_dir = tmp_path / "train"
    _write_split(split_dir, [2], counts=False)
    assert not build_streaming.restore_split(str(split_dir))  # No restore point
    _write_split(split_dir, [2])
    build_streaming.snapshot_split(str(split_dir))
    (split_dir / "index.json.prev").write_text(json.dumps({"chunks": [], "config": {}}))
    assert not build_streaming.restore_split(str(split_dir))  # Interrupted while copying the restore point


def test_termination_at_safe_point():
    termination = build_streaming.Termination()
    previous = signal.signal(signal.SIGTERM, termination.handle)
    try:
        with pytest.raises(SystemExit) as exit_info:
            signal.raise_signal(signal.SIGTERM)
        assert exit_info.value.code == build_streaming.EXIT_TERMINATED

        finished = []
        with pytest.raises(SystemExit) as exit_info:
            with termination:
                signal.raise_signal(signal.SIGTERM)
                finished.append(True)  # The deferred block runs to its end
        assert finished and exit_info.value.code == build_streaming.EXIT_TERMINATED
    finally:
        signal.signal(signal.SIGTERM, previous)


def _dataset_field_names(cls, prefix: str = "") -> set[str]:
    names = set()
    hints = typing.get_type_hints(cls)
    for field in dataclasses.fields(cls):
        hint = hints[field.name]
        if typing.get_origin(hint) is dict and dataclasses.is_dataclass(typing.get_args(hint)[1]):
            names |= _dataset_field_names(typing.get_args(hint)[1], f"{prefix}{field.name}.")
        elif dataclasses.is_dataclass(hint):
            names |= _dataset_field_names(hint, f"{prefix}{field.name}.")
        else:
            names.add(prefix + field.name)
    return names


def test_stored_sample_fields_classify_every_dataset_field():
    # A new DatasetConfig field must be classified: does it change the stored samples (pinned) or not
    stored, ignored = set(stream_config.STORED_SAMPLE_FIELDS), set(stream_config.IGNORED_DATASET_FIELDS)
    assert not stored & ignored
    assert stored | ignored == _dataset_field_names(DatasetConfig)


def _dataset_config(**changes) -> DatasetConfig:
    lidar = Sensor(
        active=True,
        modality="lidar",
        channels_out=["x", "y", "z"],
        angle_of_view_degrees={"polar": 40, "azimuthal": 360},
        orientation_degrees={"polar": 0, "azimuthal": 0},
        sweeps=10,
    )
    camera = dataclasses.replace(lidar, active=False, modality="camera", sweeps=None)
    annotations = Annotations(
        coos="LIDAR_TOP",
        visibility=0,
        class_aliases=["car"],
        alias_to_class={"car": "vehicle.car"},
        alias_to_category={"car": "vehicle"},
        category_to_attributes={"vehicle": ["moving", "parked"]},
    )
    config = DatasetConfig(
        name="NuScenes",
        version="v1.0-trainval",
        sensors={"LIDAR_TOP": lidar, "CAM_FRONT": camera},
        annotations=annotations,
        load_can=True,
    )
    for key, value in changes.items():
        if key in ("sensors", "annotations"):
            value = value(getattr(config, key))
        config = dataclasses.replace(config, **{key: value})
    return config


def test_build_config_is_pinned(tmp_path):
    output = str(tmp_path / "stream")
    build_streaming.check_build_config(output, _dataset_config(), "64MB")
    with open(tmp_path / "stream" / stream_config.BUILD_CONFIG_FILE, encoding="utf-8") as f:
        pinned = yaml.safe_load(f)
    assert pinned["dataset"]["sensors"] == {"LIDAR_TOP": {"active": True, "modality": "lidar", "sweeps": 10}}
    assert pinned["dataset"]["annotations"]["coos"] == "LIDAR_TOP" and pinned["dataset"]["load_can"] is True
    assert pinned["chunk_bytes"] == "64MB" and "commit" in pinned

    # Another chunk size is refused: a stream keeps one
    with pytest.raises(RuntimeError, match="a stream keeps one chunk size"):
        build_streaming.check_build_config(output, _dataset_config(), "16MB")
    # Settings that do not change the stored samples are accepted
    channels = _dataset_config(
        sensors=lambda sensors: {
            **sensors,
            "LIDAR_TOP": dataclasses.replace(sensors["LIDAR_TOP"], channels_out=["x"], resolution={"polar": 1}),
        }
    )
    build_streaming.check_build_config(output, channels, "64MB")

    # Settings that do are refused and listed
    changed = _dataset_config(
        annotations=lambda a: dataclasses.replace(a, visibility=2),
        sensors=lambda sensors: {**sensors, "CAM_FRONT": dataclasses.replace(sensors["CAM_FRONT"], active=True)},
        load_can=False,
    )
    with pytest.raises(RuntimeError) as error:
        build_streaming.check_build_config(output, changed, "64MB")
    message = str(error.value)
    for field in ("annotations.visibility", "sensors.CAM_FRONT.active", "sensors.CAM_FRONT.modality", "load_can"):
        assert field in message
    assert "load_can: True (pinned by the first build) != False (this build)" in message
    assert "sensors.LIDAR_TOP" not in message and "coos" not in message

    # Nor is anything added to a stream whose pinned settings are gone
    (tmp_path / "stream" / stream_config.BUILD_CONFIG_FILE).write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="The dataset settings differ"):
        build_streaming.check_build_config(output, _dataset_config(), "64MB")


def test_a_stream_defines_its_dataset(tmp_path, monkeypatch):
    """
    Ensure that the dataset settings a stream pins give a DatasetConfig with the same stored settings (the loader-side
    fields empty), and that building more of an existing stream needs no training config, while a new stream does.
    """
    config = _dataset_config()
    stored = stream_config.stored_sample_config(config)
    again = build_streaming.dataset_config_from_stored(stored)
    assert stream_config.stored_sample_config(again) == stored
    assert again.sensors["LIDAR_TOP"].channels_out == [] and set(again.sensors) == {"LIDAR_TOP"}

    output = tmp_path / "stream"
    calls = []
    monkeypatch.setattr(build_streaming, "build", lambda datamodule, **kwargs: calls.append((datamodule, kwargs)))
    monkeypatch.setattr(build_streaming, "stream_datamodule", lambda path: ("from the stream", path))
    with pytest.raises(SystemExit):
        build_streaming.main(["--output", str(output), "--parts", "2"])
    build_streaming.check_build_config(str(output), config, "64MB")
    build_streaming.main(["--output", str(output), "--parts", "2"])
    assert calls[0][0] == ("from the stream", str(output)) and calls[0][1]["parts"] == [2]


def test_build_config_is_pinned_for_existing_stream(tmp_path):
    # Streams built before build_config.yaml existed are accepted and pinned to the current settings
    (tmp_path / build_streaming.STATE_FILE).write_text(json.dumps({"parts_done": [1, 2, 3]}))
    build_streaming.check_build_config(str(tmp_path), _dataset_config(), "64MB")
    assert (tmp_path / stream_config.BUILD_CONFIG_FILE).exists()
    with pytest.raises(RuntimeError):
        build_streaming.check_build_config(str(tmp_path), _dataset_config(version="v1.0-mini"), "64MB")


def _mini_build(tmp_path, monkeypatch):
    """
    A datamodule of v1.0-mini whose data root only holds the metadata, and fetch_part, which "downloads" (symlinks) the
    lidar files of one of two parts.
    :return: datamodule, fetch_part, data_root
    """
    from pytorch_lightning.cli import LightningCLI  # pylint: disable=import-outside-toplevel

    mini_root = _mini_root()
    # A data root that only holds the metadata; the lidar files are "downloaded" (symlinked) part by part
    data_root = tmp_path / "nuscenes"
    data_root.mkdir()
    for entry in ("v1.0-mini", "maps", "can_bus"):
        if os.path.exists(os.path.join(mini_root, entry)):
            os.symlink(os.path.join(mini_root, entry), data_root / entry)

    # Use the temporary data root without persisting it in the .data-root.yaml (as data_root_getter would)
    monkeypatch.setattr("point_frustums.dataloaders.nuscenes.data_root_getter", lambda *args, **kwargs: str(data_root))
    cli = LightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        run=False,
        args=[
            "--config", CONFIG,
            "--data.streaming_data_root=null",
            # The test symlinks the mini split, independent of the version of the default config
            "--data.dataset.version=v1.0-mini",
            "--trainer.logger=false",
            "--trainer.accelerator=cpu",
        ],
    )  # fmt: skip
    datamodule = cli.datamodule
    db = datamodule.nuscenes_database

    # Partition the scenes into two parts and collect the lidar files of each
    scenes = sorted(scene["token"] for scene in db.scene)
    part_of_scene = {token: 1 + i % 2 for i, token in enumerate(scenes)}
    part_files = {1: [], 2: []}
    for record in db.sample_data:
        if record["channel"] == "LIDAR_TOP":
            part = part_of_scene[db.get("sample", record["sample_token"])["scene_token"]]
            part_files[part].append(record["filename"])

    def fetch_part(part: int) -> list[str]:
        files = []
        for filename in part_files[part]:
            os.makedirs(data_root / os.path.dirname(filename), exist_ok=True)
            if not os.path.lexists(data_root / filename):  # Left by an interrupted part
                os.symlink(os.path.join(mini_root, filename), data_root / filename)
            files.append(str(data_root / filename))
        return files

    return datamodule, fetch_part, data_root


@pytest.mark.skipif(_mini_root() is None, reason="NuScenes v1.0-mini is not available")
def test_incremental_build_on_mini(tmp_path, monkeypatch):
    datamodule, fetch_part, data_root = _mini_build(tmp_path, monkeypatch)

    def chunks(split_dir: str) -> tuple[set[str], set[str]]:
        with open(os.path.join(split_dir, "index.json"), encoding="utf-8") as f:
            referenced = {chunk["filename"] for chunk in json.load(f)["chunks"]}
        return referenced, {name for name in os.listdir(split_dir) if name.startswith("chunk-")}

    output = str(tmp_path / "optimized")
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(progress))
    # SIGTERM while the part is optimized: the part is finished and the build exits after it
    optimize_split = datamodule.optimize_split

    def optimize_split_terminated(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return optimize_split(*args, **kwargs)

    monkeypatch.setattr(datamodule, "optimize_split", optimize_split_terminated)
    with pytest.raises(SystemExit) as exit_info:
        build_streaming.build(
            datamodule, output, parts=[1, 2], num_workers=2, chunk_bytes="16MB", fetch_part=fetch_part
        )
    assert exit_info.value.code == build_streaming.EXIT_TERMINATED
    # A cancel waited for the part (expmgr shows that it does not stop at once)
    assert json.loads(progress.read_text())["safe_to_cancel"] is False
    monkeypatch.setattr(datamodule, "optimize_split", optimize_split)
    with open(os.path.join(output, build_streaming.STATE_FILE), encoding="utf-8") as f:
        state = json.load(f)
    assert state["parts_done"] == [1] and state["in_progress"] is None and list(state["parts"]) == ["1"]
    assert state["totals"] == build_streaming.stream_totals(output) == _without_info(state["parts"]["1"])
    assert state["parts"]["1"]["built_at"] is not None and "source" not in state["parts"]["1"]
    # The raw files of the part are removed again
    assert not (data_root / "samples").exists()
    assert not (data_root / ".build-part-01.files").exists()
    with open(os.path.join(output, stream_config.BUILD_CONFIG_FILE), encoding="utf-8") as f:
        assert (
            yaml.safe_load(f)["dataset"]["sensors"]["LIDAR_TOP"]["sweeps"]
            == datamodule.dataset.sensors["LIDAR_TOP"].sweeps
        )
    n_part_1 = {
        split: num_streaming_items(os.path.join(output, split)) if os.path.exists(os.path.join(output, split)) else 0
        for split in ("train", "val")
    }

    assert n_part_1["train"] > 0

    # Interrupted after optimizing the train split of part 2 but before writing its target counts
    def crash(*args, **kwargs):
        raise RuntimeError("crash")

    monkeypatch.setattr(build_streaming, "write_target_counts", crash)
    with pytest.raises(RuntimeError, match="crash"):
        build_streaming.build(datamodule, output, parts=[2], num_workers=2, chunk_bytes="16MB", fetch_part=fetch_part)
    monkeypatch.setattr(build_streaming, "write_target_counts", write_target_counts)
    # The part is not recorded and no longer in progress
    with open(os.path.join(output, build_streaming.STATE_FILE), encoding="utf-8") as f:
        assert json.load(f) == state
    train_dir = os.path.join(output, "train")
    referenced, _ = chunks(train_dir)
    assert read_target_counts(train_dir) is None
    with open(os.path.join(train_dir, "index.json.prev"), encoding="utf-8") as f:
        referenced_before = {chunk["filename"] for chunk in json.load(f)["chunks"]}
    assert referenced_before < referenced
    # On start, the index from before the part is restored and the chunks of the part are removed
    build_streaming.StreamingBuild(datamodule, output)
    assert chunks(train_dir) == (referenced_before, referenced_before)
    assert read_target_counts(train_dir)["sample_tokens"] is not None

    # A restarted build skips the parts that are done and removes the raw files of the interrupted part
    fetched = []
    build_streaming.build(
        datamodule, output, parts=[1, 2], num_workers=2, chunk_bytes="16MB", fetch_part=lambda p: fetched.append(p) or fetch_part(p)
    )  # fmt: skip
    assert fetched == [2]
    assert json.loads(progress.read_text()) == {
        "done": 0, "total": 0, "unit": "bytes", "phase": "done", "safe_to_cancel": True
    }  # fmt: skip
    with open(os.path.join(output, build_streaming.STATE_FILE), encoding="utf-8") as f:
        state = json.load(f)
    assert state["parts_done"] == [1, 2] and state["in_progress"] is None and list(state["parts"]) == ["1", "2"]
    # The expmgr descriptor is refreshed after the part and mirrors the per-part bookkeeping
    with open(os.path.join(output, stream_sync.DESCRIPTOR_FILE), encoding="utf-8") as f:
        descriptor = json.load(f)
    (local,) = descriptor["streams"][0]["locations"]
    assert descriptor["id"] == "nuscenes/v1.0-mini" and descriptor["generated"]["mode"] == "quick"
    assert local["parts"] == ["1", "2"] and local["part_entries"] == state["parts"]
    assert {split: local["splits"][split]["items"] for split in local["splits"]} == {
        split: totals["items"] for split, totals in state["totals"].items() if totals["items"]
    }
    assert state["totals"] == build_streaming.stream_totals(output)
    assert build_streaming._unaccounted(state["totals"], state["parts"].values()) == {
        split: {"items": 0, "chunks": 0, "bytes": 0} for split in state["totals"]
    }
    assert not (data_root / "samples").exists()
    for split in ("train", "val"):
        referenced, present = chunks(os.path.join(output, split))
        assert referenced == present
        # Every chunk is cataloged with its part; the catalog regenerates the index in build order and the counts
        with open(os.path.join(output, split, catalog.CATALOG_FILE), "rb") as f:
            entries = catalog.loads(f.read())
        assert set(entries["chunks"]) == referenced and {e["group"] for e in entries["chunks"].values()} <= {"1", "2"}
        # Each part is a build, named by the chunks it wrote
        assert {e["build"] for e in entries["chunks"].values()} == set(entries["builds"])
        assert {b["sources"][0]["name"] for b in entries["builds"].values()} == {
            build_streaming.part_archive("v1.0-mini", int(e["group"])) for e in entries["chunks"].values()
        }
        index, counts = catalog.regenerate(entries)
        with open(os.path.join(output, split, "index.json"), encoding="utf-8") as f:
            assert json.loads(index)["chunks"] == json.load(f)["chunks"]
        stored = read_target_counts(os.path.join(output, split))
        regenerated = torch.load(io.BytesIO(counts), weights_only=True)
        assert regenerated["sample_tokens"] == stored["sample_tokens"]
        assert torch.equal(regenerated["counts"], stored["counts"])

    # Restore the raw files (removed by the build) to compare the stored with the original point clouds
    fetch_part(1)
    fetch_part(2)
    for split in ("train", "val"):
        split_dir = os.path.join(output, split)
        dataset = datamodule.nuscenes_split(split)
        stored = read_target_counts(split_dir)
        # Every sample of the split is stored exactly once
        assert sorted(stored["sample_tokens"]) == sorted(dataset.sample_tokens)
        assert n_part_1[split] < len(dataset.sample_tokens)

        # The stored counts and tokens correspond to the items in the order of the litdata indices
        items = StreamingDataset(input_dir=split_dir)
        assert len(items) == len(dataset.sample_tokens)
        counts = count_targets_streaming(split_dir, n_classes=datamodule.dataset.annotations.n_classes)
        for i in range(len(items)):
            item = items[i]
            assert item["metadata"]["sample_token"] == stored["sample_tokens"][i]
            expected = torch.bincount(item["targets"]["class"].long(), minlength=counts.shape[1])
            assert torch.equal(counts[i], expected)

        # The point clouds are stored in the compact format and restored on loading
        assert set(items[0]["lidar"]["LIDAR_TOP"].keys()) == {"xyz", "intensity_timestamp"}
        restored = NuScenesStreamingDataset(input_dir=split_dir)
        for i in (0, len(items) - 1):
            original = dataset[dataset.sample_tokens.index(stored["sample_tokens"][i])]["lidar"]["LIDAR_TOP"]
            loaded = restored[i]["lidar"]["LIDAR_TOP"]
            assert loaded.shape == original.shape and loaded.dtype == torch.float32
            torch.testing.assert_close(loaded[:, :4], original[:, :4], rtol=0, atol=0)
            torch.testing.assert_close(loaded[:, 4], original[:, 4], rtol=0, atol=5e-4)
            torch.testing.assert_close(loaded[:, 5:], original[:, 5:], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(_mini_root() is None, reason="NuScenes v1.0-mini is not available")
def test_build_on_mini_with_mirror(tmp_path, monkeypatch, bucket):
    datamodule, fetch_part, _ = _mini_build(tmp_path, monkeypatch)
    kwargs = {"num_workers": 2, "chunk_bytes": "16MB", "fetch_part": fetch_part}

    def tree(url: str) -> dict[str, bytes]:
        """The chunks and catalogs of a copy."""
        return {
            rel: storage.read_bytes(storage.join(url, rel))
            for rel in storage.list_files(url)
            if rel.endswith((".bin", catalog.CATALOG_FILE))
        }

    # A mirror: copied after each part; SIGTERM while copying exits, the next run copies the rest first
    mirror, output = bucket, str(tmp_path / "local")
    sync = stream_sync.sync

    def sync_terminated(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return sync(*args, **kwargs)

    monkeypatch.setattr(stream_sync, "sync", sync_terminated)
    with pytest.raises(SystemExit) as exit_info:
        build_streaming.build(datamodule, output, parts=[1], mirror=mirror, **kwargs)
    assert exit_info.value.code == build_streaming.EXIT_TERMINATED
    monkeypatch.setattr(stream_sync, "sync", sync)
    assert not storage.exists(storage.join(mirror, "train", build_streaming.INDEX_FILE))
    build_streaming.build(datamodule, output, parts=[1], mirror=mirror, **kwargs)
    assert tree(mirror) == tree(output)
    assert not storage.exists(storage.join(mirror, build_streaming.STATE_FILE))

    # A describe that fails does not fail the build
    def fail(*args, **kwargs):
        raise RuntimeError("describe failed")

    describe_ok = describe.describe
    monkeypatch.setattr(describe, "describe", fail)
    build_streaming.build(datamodule, output, parts=[1, 2], mirror=mirror, **kwargs)
    assert tree(mirror) == tree(output)
    assert not os.path.exists(os.path.join(output, stream_sync.DESCRIPTOR_FILE))
    monkeypatch.setattr(describe, "describe", describe_ok)
    # What the hook writes after a part with a mirror
    build_streaming.refresh_descriptor(output, mirror, datamodule)
    with open(os.path.join(output, stream_sync.DESCRIPTOR_FILE), encoding="utf-8") as f:
        descriptor = json.load(f)
    local, remote = descriptor["streams"][0]["locations"]
    assert remote["uri"] == mirror and remote["status"] == "ok" and local["parts"] == remote["parts"] == ["1", "2"]
    assert all(not split["conflicts"] and not split["only_here"] for split in remote["compare"].values())
    # The descriptor describes the local copy only and is never copied to the mirror
    stream_sync.sync(output, mirror)
    assert not storage.exists(storage.join(mirror, stream_sync.DESCRIPTOR_FILE))

    with pytest.raises(ValueError):
        build_streaming.build(datamodule, mirror, parts=[1], mirror=mirror, **kwargs)


@pytest.mark.skipif(_mini_root() is None, reason="NuScenes v1.0-mini is not available")
def test_build_without_parts_takes_the_path_of_a_part(tmp_path, monkeypatch, bucket):
    """Ensure that a build of the files on disk writes build_state.json, its catalog build, the descriptor and the mirror,
    and leaves both copies with identical catalogs (mini test C)."""
    datamodule, fetch_part, _ = _mini_build(tmp_path, monkeypatch)
    fetch_part(1)
    fetch_part(2)
    output = str(tmp_path / "local")
    build_streaming.build(datamodule, output, num_workers=2, chunk_bytes="16MB", mirror=bucket)
    with open(os.path.join(output, build_streaming.STATE_FILE), encoding="utf-8") as f:
        state = json.load(f)
    assert state["parts_done"] == [] and state["in_progress"] is None
    assert state["totals"] == build_streaming.stream_totals(output) and state["totals"]["train"]["items"] > 0
    for split in ("train", "val"):
        local = storage.read_bytes(os.path.join(output, split, catalog.CATALOG_FILE))
        assert storage.read_bytes(storage.join(bucket, split, catalog.CATALOG_FILE)) == local
        cat = catalog.loads(local)
        (build,) = cat["builds"].values()
        assert build["sources"] == [] and {e["group"] for e in cat["chunks"].values()} == {None}
        assert cat["dataset"] == {"id": "nuscenes/v1.0-mini", "terms": build_streaming.NUSCENES_TERMS}
    assert not storage.exists(storage.join(bucket, build_streaming.STATE_FILE))
    with open(os.path.join(output, stream_sync.DESCRIPTOR_FILE), encoding="utf-8") as f:
        local_location, remote_location = json.load(f)["streams"][0]["locations"]
    assert local_location["splits"]["train"]["fingerprint"] == remote_location["splits"]["train"]["fingerprint"]
    # A second build adds nothing and keeps the catalogs
    build_streaming.build(datamodule, output, num_workers=2, chunk_bytes="16MB", mirror=bucket)
    assert catalog.loads(storage.read_bytes(os.path.join(output, "val", catalog.CATALOG_FILE))) == cat


@pytest.mark.skipif(_mini_root() is None, reason="NuScenes v1.0-mini is not available")
def test_train_from_bucket_on_mini(tmp_path, monkeypatch, bucket):
    datamodule, fetch_part, _ = _mini_build(tmp_path, monkeypatch)
    output = str(tmp_path / "local")
    build_streaming.build(datamodule, output, parts=[1], num_workers=2, chunk_bytes="16MB", fetch_part=fetch_part)
    stream_sync.sync(output, bucket)
    assert datamodule.sampling is not None
    # In the main process: litdata reads through obstore, which refuses the plain http of the local S3 server in workers
    datamodule.num_workers, datamodule.persistent_workers, datamodule.pin_memory = 0, False, False
    # Without the random augmentations: litdata's S3 client draws from Python's random generator (refresh jitter)
    datamodule.augmentations = {"train": datamodule.augmentations["val"]}
    warnings = []
    sink = logger.add(lambda message: warnings.append(str(message)), level="WARNING")

    def first_batch(root: str, cache_size: str) -> dict:
        datamodule.streaming_data_root, datamodule.streaming_cache_size = root, cache_size
        datamodule.streaming_cache_dir = str(tmp_path / "cache")
        torch.manual_seed(0)  # the sampler
        return next(iter(datamodule.train_dataloader_streaming()))

    try:
        local = first_batch(output, "10GB")
        remote = first_batch(bucket, "10GB")
        assert not [w for w in warnings if "Weighted sampling from the remote" in w]
        # The bucket is cached in streaming_cache_dir (litdata removes the read chunks again)
        assert any(name == "index.json" for _, _, files in os.walk(tmp_path / "cache") for name in files)
        # A cache smaller than the train split thrashes with weighted sampling
        datamodule.streaming_cache_size = "1MB"
        datamodule.train_dataloader_streaming()
        assert len([w for w in warnings if "Weighted sampling from the remote" in w]) == 1
    finally:
        logger.remove(sink)

    assert [m["sample_token"] for m in remote["metadata"]] == [m["sample_token"] for m in local["metadata"]]

    # A selection of one chunk reads exactly its items, from the local copy and from the bucket, and the run records it
    entries = catalog.loads(storage.read_bytes(os.path.join(output, "train", catalog.CATALOG_FILE)))["chunks"]
    name = sorted(entries)[1]
    datamodule.selection = {"train": {"chunks": [name]}}
    for root in (output, bucket):
        datamodule.streaming_data_root = root
        loader = datamodule.train_dataloader_streaming()
        assert len(loader.dataset) == entries[name]["items"] == len(loader.sampler.weights)
        tokens = {m["sample_token"] for m in next(iter(loader))["metadata"]}
        assert tokens <= set(entries[name]["tokens"])
        assert datamodule.selected_chunks() == {root: {"train": [[name, entries[name]["sha256"]]]}}
    for a, b in zip(local["lidar"]["LIDAR_TOP"], remote["lidar"]["LIDAR_TOP"]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(local["targets"], remote["targets"]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
