"""
Incrementally build the optimized (litdata) NuScenes dataset, part by part, into a local directory or into
S3-compatible object storage such as Cloudflare R2.

The raw sensor data of NuScenes trainval is published in 10 parts. Each part is downloaded and extracted in a single
stream (the archive itself is never stored), all train/val samples whose files are then available are optimized and
appended to the dataset, and the raw files of the part are deleted again. Hence, the local disk only has to hold the
metadata and one part of raw data at a time (~15-20GB for the lidar of one part). With a remote output directory,
litdata uploads every chunk as soon as it is written and removes it locally.

Next to the index.json of each split, target_counts.pt holds the number of targets per class of every item (in the
order of the litdata indices) for weighted sampling and the sample tokens of the items, and catalog.json an entry per
chunk with the part it was built from as its group (point_frustums.utils.catalog; written after the target counts, it
also catches up on chunks that an interrupted run of the part stored). Every part, and a build without parts, is one
build of the catalog: commit, the sha256 of build_config.yaml, the archive it read, when and on which host
(BUILD_HOST_LABEL, default "local": the catalog is copied, and hostnames often carry a person's name). The catalog
also names the dataset and its terms (NUSCENES_TERMS). build_state.json in the output directory lists the
parts that are done. All are rewritten after each part, so an interrupted build resumes with the first part that is not
done; samples that are already stored are skipped. A stream built before catalogs is refused until it is converted
with `python -m point_frustums.utils.catalog init`.

build_state.json (schema 1) also holds per part the items, chunks and bytes it added per split, when, from which
commit and source it was built, and the totals, which always equal the sums over the index.json of the splits:
    {"schema": 1, "parts_done": [1, 2], "in_progress": {"part": 3, "since": "...", "host": "..."} | null,
     "parts": {"1": {"train": {"items": .., "chunks": .., "bytes": ..}, "val": {..}, "built_at": "...",
                     "commit": "...", "source": "mirror" | "folder"}, ...},
     "totals": {"train": {..}, "val": {..}}}
The keys of "parts" are in build order. Parts that are done but were built before this bookkeeping (a file with only
"parts_done") get one combined entry (e.g. "1-5", built_at null) with what the other entries do not account for.
"in_progress" is informational only (the build sets it before fetching a part and clears it when the part is done).

An interrupted build is safe to resume:
- The extracted raw files of a part are listed in <data_root>/.build-part-NN.files as they are written, so that they
  are overwritten and deleted after an interruption as well.
- Before a split is appended to, its index.json and target_counts.pt are copied to *.prev. If they disagree on start
  (interrupted between optimizing and writing the target counts), the *.prev are restored; chunks that the index does
  not reference are deleted (local output only).
- SIGTERM exits at once while a part is downloaded, but only after the part is done while it is optimized (exit 3).
- build_config.yaml in the output directory pins the dataset settings that change the stored samples
  (STORED_SAMPLE_FIELDS); an append with different settings is refused.

With --mirror s3://..., a local build copies the chunks the bucket lacks after each part (point_frustums.utils.
stream_sync), and first copies what an earlier run failed to copy. The bucket may hold chunks that the local stream
does not; a chunk of the same name with other content is a conflict and stops the build.

Started as an expmgr job (EXPMGR_PROGRESS set), the build reports its progress there: the archive bytes read, the
phase ("part 4: download|optimize|cleanup|mirror") and whether a cancel stops it at once (safe_to_cancel).

After each part of a local build, the expmgr descriptor <output>/dataset.json is refreshed (point_frustums.dataloaders.
describe, quick mode; with --mirror including the mirror). It is never copied to the mirror, and a failure to write it
only logs a warning.

Usage (the dataset, sensor and annotation settings are read from the regular training configs). Credentials and the
endpoint come from an AWS profile (see point_frustums.utils.storage and scripts/aws_keychain_creds.py), e.g. one for
Cloudflare R2 with an API token that may read and write the bucket:

    AWS_PROFILE=<profile> python -m point_frustums.dataloaders.build_streaming --output litdata/nuscenes-trainval \\
        --mirror s3://<bucket>/nuscenes-trainval --parts 1-10 \\
        --config configs/point_frustums.yaml --data.dataset.version=v1.0-trainval

    # Training then reads the dataset from the bucket:
    --data.streaming_data_root=s3://<bucket>/nuscenes-trainval

Without --parts, the samples whose files are already on disk are optimized (e.g. v1.0-mini), as one unit that takes
the same path as a part: build_state.json, catalog, --mirror and the descriptor refresh.
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Optional

import torch
import yaml
from loguru import logger

from point_frustums.config_dataclasses.dataset import DatasetConfig
from point_frustums.dataloaders.sampling import (
    TARGET_COUNTS_FILE,
    _fingerprint,
    read_target_counts,
    write_target_counts,
)
from point_frustums.dataloaders.nuscenes import NUSCENES_TERMS
from point_frustums.utils import catalog, storage, stream_sync

# CloudFront mirror of the public nuScenes bucket (s3://motional-nuscenes, ap-northeast-1), much faster outside Asia
NUSCENES_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
N_TRAINVAL_PARTS = 10
SPLITS = ("train", "val")
STATE_FILE = "build_state.json"
STATE_SCHEMA = 1
BUILD_CONFIG_FILE = "build_config.yaml"
INDEX_FILE = "index.json"
PREV_SUFFIX = ".prev"
# The exit code after SIGTERM (as for a cancelled expmgr job)
EXIT_TERMINATED = 3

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


def part_archive(version: str, part: int, modality: str = "lidar") -> str:
    return f"{version}{part:02d}_blobs_{modality}.tgz"


def part_url(version: str, part: int, source_url: str = NUSCENES_URL, source_dir: Optional[str] = None) -> str:
    """The URL of the archive of a part: a file in source_dir if it is there, else from source_url."""
    archive = part_archive(version, part)
    if source_dir is not None and os.path.isfile(os.path.join(source_dir, archive)):
        return Path(os.path.abspath(os.path.join(source_dir, archive))).as_uri()
    return f"{source_url}/{archive}"


def parse_parts(spec: str) -> list[int]:
    """Parse e.g. "1-3,5" into [1, 2, 3, 5]."""
    parts = []
    for item in spec.split(","):
        start, _, end = item.partition("-")
        parts.extend(range(int(start), int(end or start) + 1))
    if invalid := [p for p in parts if not 1 <= p <= N_TRAINVAL_PARTS]:
        raise ValueError(f"Invalid parts {invalid}, NuScenes trainval has the parts 1-{N_TRAINVAL_PARTS}")
    return sorted(set(parts))


def format_parts(parts: Iterable[int]) -> str:
    """Format e.g. [1, 2, 3, 5] as "1-3,5", the inverse of parse_parts."""
    ranges: list[list[int]] = []
    for part in sorted(parts):
        if ranges and part == ranges[-1][1] + 1:
            ranges[-1][1] = part
        else:
            ranges.append([part, part])
    return ",".join(str(first) if first == last else f"{first}-{last}" for first, last in ranges)


def read_file_list(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line for line in f.read().splitlines() if line]


class _CountingReader:
    """A response that reports the bytes read from it and its Content-Length: the compressed bytes of an archive."""

    def __init__(self, response, on_progress: Callable[[int, Optional[int]], None]):
        self.response = response
        self.on_progress = on_progress
        length = response.headers.get("Content-Length")
        self.total = int(length) if length is not None else None
        self.n_bytes = 0

    def read(self, size: int = -1) -> bytes:
        data = self.response.read(size)
        self.n_bytes += len(data)
        self.on_progress(self.n_bytes, self.total)
        return data


def _counted(response, on_progress: Optional[Callable[[int, Optional[int]], None]]):
    return response if on_progress is None else _CountingReader(response, on_progress)


def download_and_extract(
    url: str,
    dest_dir: str,
    retries: int = 3,
    file_list: Optional[str] = None,
    on_progress: Optional[Callable[[int, Optional[int]], None]] = None,
) -> list[str]:
    """
    Download a .tgz archive and extract it on the fly into dest_dir (the archive is not stored). Files that already
    exist in dest_dir and were not extracted by this call are skipped and not returned, so that removing the returned
    files later does not delete data that was there before (e.g. v1.0-mini, whose scenes are part of v1.0-trainval).
    :param file_list: Append the path of every file to this file before it is extracted; the files listed there by an
        interrupted call count as extracted by this call (they are overwritten, as they may be truncated, and returned)
    :param on_progress: Called with the bytes of the archive read so far (from 0 again in a retry) and its
        Content-Length (None if unknown)
    :return: The paths of the extracted files
    """
    # Across attempts: files of an interrupted attempt are overwritten and still returned
    extracted: set[str] = set(read_file_list(file_list)) if file_list is not None else set()
    for attempt in range(1, retries + 1):
        n_bytes, t_start, t_log = 0, time.time(), time.time()
        try:
            with (
                urllib.request.urlopen(url) as response,
                tarfile.open(fileobj=_counted(response, on_progress), mode="r|gz") as archive,
            ):
                for member in archive:
                    path = os.path.join(dest_dir, member.name)
                    if member.isfile():
                        if path not in extracted and os.path.exists(path):
                            continue
                        if file_list is not None and path not in extracted:
                            # Before extracting: an interruption may leave the file truncated
                            with open(file_list, "a", encoding="utf-8") as f:
                                f.write(path + "\n")
                        extracted.add(path)
                        n_bytes += member.size
                    archive.extract(member, dest_dir, filter="data")
                    if time.time() - t_log > 60:
                        t_log = time.time()
                        rate = n_bytes / (t_log - t_start) / 2**20
                        logger.info(f"{os.path.basename(url)}: extracted {n_bytes / 2**30:.1f}GB ({rate:.1f}MB/s)")
            return sorted(extracted)
        except OSError as err:  # Includes connection errors and truncated streams
            logger.warning(f"Downloading {url} failed (attempt {attempt}/{retries}): {err}")
            if attempt == retries:
                raise
    raise AssertionError("unreachable")


def download_and_unzip(url: str, dest_dir: str) -> None:
    """Download a .zip archive (requires random access, hence a temporary file) and extract it into dest_dir."""
    with tempfile.TemporaryDirectory(dir=dest_dir) as tmp:
        archive = os.path.join(tmp, os.path.basename(url))
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if os.path.isabs(name) or ".." in name.split("/"):
                    raise ValueError(f"Unsafe path {name} in {url}")
            zf.extractall(dest_dir)


def ensure_metadata(data_root: str, version: str, load_can: bool, source_url: str = NUSCENES_URL) -> None:
    """Download the metadata (and CAN bus data) if not yet present in data_root."""
    os.makedirs(data_root, exist_ok=True)
    if not os.path.isdir(os.path.join(data_root, version)):
        logger.info(f"Downloading the {version} metadata into {data_root}")
        download_and_extract(f"{source_url}/{version}_meta.tgz", data_root)
    if load_can and not os.path.isdir(os.path.join(data_root, "can_bus")):
        logger.info(f"Downloading the CAN bus expansion into {data_root}")
        download_and_unzip(f"{source_url}/can_bus.zip", data_root)


def remove_files(files: Sequence[str], root: str) -> None:
    """Remove the files and all directories below root that are empty afterwards."""
    directories = set()
    for file in files:
        if os.path.lexists(file):
            os.remove(file)
        directories.add(os.path.dirname(file))
    root = os.path.abspath(root)
    for directory in sorted(directories, key=len, reverse=True):
        directory = os.path.abspath(directory)
        while directory.startswith(root + os.sep) and os.path.isdir(directory) and not os.listdir(directory):
            os.rmdir(directory)
            directory = os.path.dirname(directory)


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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


def _flatten(config: dict) -> dict:
    """{"sensors": {"LIDAR_TOP": {"sweeps": 10}}, ...} -> {"sensors.LIDAR_TOP.sweeps": 10, ...}"""
    flat = {}
    for key, value in config.items():
        if key == "sensors":
            for sensor_id, sensor in value.items():
                flat.update({f"sensors.{sensor_id}.{name}": v for name, v in sensor.items()})
        elif key == "annotations":
            flat.update({f"annotations.{name}": v for name, v in value.items()})
        else:
            flat[key] = value
    return flat


def check_build_config(output_dir: str, dataset_config: DatasetConfig, chunk_bytes: Optional[int | str]) -> None:
    """
    Compare the stored-sample settings with the build_config.yaml of output_dir and refuse to append on any difference.
    If there is none yet, write it from the current settings: these are pinned from the first build on (streams built
    before build_config.yaml existed are assumed to match the current settings).
    """
    path = storage.join(output_dir, BUILD_CONFIG_FILE)
    current = {"dataset": stored_sample_config(dataset_config), "chunk_bytes": chunk_bytes}
    if storage.exists(path):
        pinned = yaml.safe_load(storage.read_bytes(path))
        pinned_fields, current_fields = _flatten(pinned.get("dataset", {})), _flatten(current["dataset"])
        differences = [
            f"{field}: {pinned_fields.get(field)!r} (pinned) != {current_fields.get(field)!r}"
            for field in sorted(set(pinned_fields) | set(current_fields))
            if pinned_fields.get(field) != current_fields.get(field)
        ]
        if differences:
            raise RuntimeError(
                f"The dataset settings differ from {path}, the stored samples would not match:\n  "
                + "\n  ".join(differences)
            )
        if str(pinned.get("chunk_bytes")) != str(chunk_bytes):
            logger.warning(f"chunk_bytes {chunk_bytes} differs from {pinned.get('chunk_bytes')} of {path}")
        return
    if storage.exists(storage.join(output_dir, STATE_FILE)):
        logger.warning(f"{output_dir} has no {BUILD_CONFIG_FILE} yet, pinning the current settings")
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, BUILD_CONFIG_FILE)
        with open(local, "w", encoding="utf-8") as f:
            yaml.safe_dump({**current, "commit": git_commit()}, f, sort_keys=False)
        storage.write_file(local, path)


def _copy(src: str, dst: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, os.path.basename(dst))
        with open(local, "wb") as f:
            f.write(storage.read_bytes(src))
        storage.write_file(local, dst)


def snapshot_split(split_dir: str) -> None:
    """Copy index.json and target_counts.pt to *.prev, the restore point before the split is appended to."""
    for name in (INDEX_FILE, TARGET_COUNTS_FILE):
        _copy(storage.join(split_dir, name), storage.join(split_dir, name + PREV_SUFFIX))


def restore_split(split_dir: str) -> bool:
    """
    Restore index.json and target_counts.pt from the *.prev if these exist and agree with each other. litdata appends
    only chunks with new indices, so the previous index is still valid.
    :return: Whether the split was restored
    """
    index_prev, counts_prev = (storage.join(split_dir, name + PREV_SUFFIX) for name in (INDEX_FILE, TARGET_COUNTS_FILE))
    if not (storage.exists(index_prev) and storage.exists(counts_prev)):
        return False
    index = storage.read_bytes(index_prev)
    if torch.load(io.BytesIO(storage.read_bytes(counts_prev)), weights_only=True)["fingerprint"] != _fingerprint(index):
        return False
    _copy(counts_prev, storage.join(split_dir, TARGET_COUNTS_FILE))
    _copy(index_prev, storage.join(split_dir, INDEX_FILE))
    return True


def remove_orphaned_chunks(split_dir: str, allow_unindexed: bool = False) -> list[str]:
    """
    Remove the chunks that the index.json of a local split does not reference (left by an interrupted optimize).
    :param allow_unindexed: Remove the chunks of a split without index.json, only safe if no part was done before (an
        interrupted first optimize); else a lost index.json would delete the whole split
    """
    if storage.is_remote(split_dir) or not os.path.isdir(split_dir):
        return []
    index_path = os.path.join(split_dir, INDEX_FILE)
    referenced = set()
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            referenced = {chunk["filename"] for chunk in json.load(f)["chunks"]}
    # A sync that was cancelled before it regenerated the index has cataloged its chunks already
    catalog_path = os.path.join(split_dir, catalog.CATALOG_FILE)
    if os.path.exists(catalog_path):
        with open(catalog_path, "rb") as f:
            referenced |= set(catalog.loads(f.read())["chunks"])
    orphaned = sorted(name for name in os.listdir(split_dir) if name.startswith("chunk-") and name not in referenced)
    if orphaned and not referenced and not allow_unindexed:
        raise RuntimeError(
            f"{split_dir} holds {len(orphaned)} chunks but no {INDEX_FILE} (and no restore point), although parts are "
            "recorded as done; not removing them. Restore the index or remove the split to start over."
        )
    for name in orphaned:
        os.remove(os.path.join(split_dir, name))
    return orphaned


def stream_totals(output_dir: str) -> dict[str, dict[str, int]]:
    """The items, chunks and bytes per split, summed over the index.json of each split that has one."""
    totals = {}
    for split in SPLITS:
        path = storage.join(output_dir, split, INDEX_FILE)
        if storage.exists(path):
            chunks = json.loads(storage.read_bytes(path))["chunks"]
            totals[split] = {
                "items": sum(chunk["chunk_size"] for chunk in chunks),
                "chunks": len(chunks),
                "bytes": sum(chunk["chunk_bytes"] for chunk in chunks),
            }
    return totals


def _unaccounted(totals: dict[str, dict[str, int]], entries: Iterable[dict]) -> dict[str, dict[str, int]]:
    """The totals minus the per-split counts of the part entries: what these do not account for."""
    rest = {split: dict(counts) for split, counts in totals.items()}
    for entry in entries:
        for split, counts in rest.items():
            for key in counts:
                counts[key] -= entry.get(split, {}).get(key, 0)
    return rest


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def mirror_stream(output_dir: str, mirror: str) -> None:
    """
    Copy the local stream to the mirror. SIGTERM stops the copy between files and exits (EXIT_TERMINATED); a later
    build copies the rest.
    """
    stop = threading.Event()
    previous_handler = signal.signal(signal.SIGTERM, lambda signum, frame: stop.set())
    try:
        logger.info(f"Copying {output_dir} to {mirror}")
        stats = stream_sync.sync(output_dir, mirror, stop=stop)
        logger.info(f"Copied {stats['files']} files ({stats['bytes'] / 1e9:.2f}GB) to {mirror}")
    except stream_sync.Cancelled as err:
        logger.warning(f"Terminated while copying to {mirror}: {err}")
        raise SystemExit(EXIT_TERMINATED) from err
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def refresh_descriptor(output_dir: str, mirror: Optional[str], datamodule) -> None:
    """
    Rewrite the expmgr dataset descriptor (<stream>/dataset.json, point_frustums.dataloaders.describe, quick mode) of a
    local stream. The mirror is read only by a build that copies to it, which has the credentials anyway; otherwise
    the last remote values are kept. The descriptor is informational: a failure is logged and the build goes on.
    """
    path = os.path.join(output_dir, stream_sync.DESCRIPTOR_FILE)
    try:
        # describe imports this module
        # pylint: disable-next=import-outside-toplevel
        from point_frustums.dataloaders.describe import _read_json, describe, write_descriptor

        previous = _read_json(path)
        remotes = [
            location
            for stream in previous.get("streams", [])
            for location in stream["locations"]
            if location["kind"] != "local"
        ]
        remote_id = next((loc["id"] for loc in remotes if loc["uri"] == mirror), "remote")
        descriptor = describe(
            output_dir,
            remote=mirror,
            remote_id=remote_id,
            profile=os.environ.get("AWS_PROFILE"),
            previous=previous,
            datamodule=datamodule,
        )
        if mirror is None:  # Not read now: carry the remote locations over unchanged
            descriptor["streams"][0]["locations"].extend(remotes)
        write_descriptor(descriptor, path)
    except Exception as err:  # pylint: disable=broad-exception-caught
        logger.warning(f"Could not refresh {path}: {type(err).__name__}: {err}")


class JobProgress:
    """
    The progress of a build started as an expmgr job, written to the file named by EXPMGR_PROGRESS (if set) in the
    format of expmgr.job.progress (not imported: point_frustums does not depend on expmgr). The unit is the archive
    bytes read over all parts of this run, so that expmgr's rate (time since the start / done) includes the optimize
    time and its ETA holds across parts. The total assumes that the parts still to fetch are as large as the current one
    (the nuScenes parts are similar), so it is exact during the last part.
    """

    def __init__(self, n_parts: int, min_interval_s: float = 2.0):
        self.path = os.environ.get("EXPMGR_PROGRESS")
        self.parts_left = n_parts
        self.min_interval_s = min_interval_s
        self.finished_bytes = 0  # Of the parts fetched before the current one
        self.current_bytes, self.current_total = 0, None
        self.phase, self.safe_to_cancel = None, True
        self.t_written = 0.0

    def start(self, label: str) -> None:
        self.current_bytes, self.current_total = 0, None
        self.update(f"{label}: download", safe_to_cancel=True)

    def fetched(self, n_bytes: int, total: Optional[int]) -> None:
        self.current_bytes, self.current_total = n_bytes, total
        if time.time() - self.t_written >= self.min_interval_s:
            self.write()

    def part_done(self) -> None:
        self.finished_bytes += self.current_total or self.current_bytes
        self.current_bytes, self.current_total = 0, None
        self.parts_left -= 1

    def update(self, phase: str, safe_to_cancel: bool) -> None:
        self.phase, self.safe_to_cancel = phase, safe_to_cancel
        self.write()

    def value(self) -> dict:
        total = None
        if self.current_total is not None:
            total = self.finished_bytes + self.current_total * max(self.parts_left, 1)
        elif self.parts_left <= 0:
            total = self.finished_bytes
        return {
            "done": self.finished_bytes + self.current_bytes,
            "total": total,
            "unit": "bytes",
            "phase": self.phase,
            "safe_to_cancel": self.safe_to_cancel,
        }

    def write(self) -> None:
        if not self.path:
            return
        self.t_written = time.time()
        # Atomic, the server never reads half a file; a failure must not stop the build
        try:
            tmp = f"{self.path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.value(), f)
            os.replace(tmp, self.path)
        except OSError as err:
            logger.warning(f"Could not write the progress to {self.path}: {err}")


class Termination:
    """
    The SIGTERM handler of a build: exit at once (EXIT_TERMINATED) unless deferred, then exit when the deferred block
    ends. Optimizing and writing the state of a part is deferred, as an interruption there needs a restore.
    """

    def __init__(self):
        self.deferred = False
        self.requested = False

    def handle(self, signum, frame):  # pylint: disable=unused-argument
        if not self.deferred:
            logger.warning("Terminated")
            raise SystemExit(EXIT_TERMINATED)
        if not self.requested:
            logger.warning("Terminating once the current part is done")
        self.requested = True

    def __enter__(self):
        self.deferred = True
        return self

    def __exit__(self, *exc):
        self.deferred = False
        if self.requested and exc[0] is None:
            logger.warning("Terminated after the part was done")
            raise SystemExit(EXIT_TERMINATED)


class StreamingBuild:
    """
    The state of an incremental build of the train and val splits into output_dir (local or s3://).
    :param datamodule: A point_frustums.dataloaders.NuScenesDataModule
    """

    def __init__(
        self,
        datamodule,
        output_dir: str,
        num_workers: Optional[int] = None,
        chunk_bytes: Optional[int | str] = None,
    ):
        self.datamodule = datamodule
        self.output_dir = output_dir
        self.num_workers = num_workers
        self.chunk_bytes = chunk_bytes
        self.datasets = {split: datamodule.nuscenes_split(split) for split in SPLITS}
        n_classes = datamodule.dataset.annotations.n_classes
        self.counts, self.tokens = {}, {}
        state_file = storage.join(output_dir, STATE_FILE)
        self.stored_state = json.loads(storage.read_bytes(state_file)) if storage.exists(state_file) else {}
        self.parts_done = set(self.stored_state.get("parts_done", []))
        for split in SPLITS:
            split_dir = storage.join(output_dir, split)
            has_index = storage.exists(storage.join(split_dir, INDEX_FILE))
            stored = read_target_counts(split_dir) if has_index else None
            # Also without index.json: litdata may have been interrupted while merging it
            if stored is None and restore_split(split_dir):
                logger.warning(f"{split_dir}: the last part was interrupted, restored the index from before it")
                has_index, stored = True, read_target_counts(split_dir)
            if orphaned := remove_orphaned_chunks(split_dir, allow_unindexed=not self.parts_done):
                logger.warning(f"{split_dir}: removed {len(orphaned)} chunks of an interrupted part")
            if stored is None and has_index:
                raise RuntimeError(
                    f"{split_dir} holds an optimized dataset without matching target_counts.pt, it was not created by "
                    "an incremental build or the last part was interrupted while writing; remove it to start over."
                )
            stored = stored or {}
            self.counts[split] = stored.get("counts", torch.zeros((0, n_classes), dtype=torch.int64))
            self.tokens[split] = list(stored.get("sample_tokens", []))
        # After a restore, so that the totals are those of the last part that is done
        self.totals = stream_totals(output_dir)
        self.parts: dict[str, dict] = dict(self.stored_state.get("parts") or {})
        covered = {part for key in self.parts for part in parse_parts(key)}
        if uncovered := self.parts_done - covered:
            # Built before the per-part bookkeeping, and before all parts that have an entry
            backfill = {**_unaccounted(self.totals, self.parts.values()), "built_at": None}
            self.parts = {format_parts(uncovered): backfill, **self.parts}
        # Left by an interrupted build; informational only, the build that runs now holds the stream
        self.in_progress: Optional[dict] = None

    def is_done(self, part: int) -> bool:
        return part in self.parts_done

    def state(self) -> dict:
        return {
            "schema": STATE_SCHEMA,
            "parts_done": sorted(self.parts_done),
            "in_progress": self.in_progress,
            "parts": self.parts,
            "totals": self.totals,
        }

    def write_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = os.path.join(tmp, STATE_FILE)
            with open(local, "w", encoding="utf-8") as f:
                json.dump(self.state(), f, indent=1)
            storage.write_file(local, storage.join(self.output_dir, STATE_FILE))
        self.stored_state = self.state()

    def start_part(self, part: Optional[int]) -> None:
        # A label, not the hostname: the state is copied to the bucket, and hostnames often carry a person's name
        self.in_progress = {"part": part, "since": _now(), "host": os.environ.get("BUILD_HOST_LABEL", "local")}
        self.write_state()

    def mark_done(self, part: Optional[int], source: Optional[str] = None) -> None:
        """Record the part with what it added: all that the other entries do not account for (also samples of the part
        that an interrupted run stored before the part was recorded). A build without parts updates the totals only."""
        self.totals = stream_totals(self.output_dir)
        if part is not None:
            others = [entry for key, entry in self.parts.items() if key != str(part)]
            entry = {**_unaccounted(self.totals, others), "built_at": _now(), "commit": git_commit()}
            if source is not None:
                entry["source"] = source
            self.parts.pop(str(part), None)
            self.parts[str(part)] = entry
            self.parts_done.add(part)
        self.in_progress = None
        self.write_state()

    def build_record(self, part: Optional[int]) -> dict:
        """The provenance of the chunks that a part (or a build without parts, from the files on disk) adds."""
        build_config = storage.read_bytes(storage.join(self.output_dir, BUILD_CONFIG_FILE))
        version = self.datamodule.dataset.version
        return {
            "commit": git_commit(),
            "build_config_sha256": hashlib.sha256(build_config).hexdigest(),
            "sources": [] if part is None else [{"name": part_archive(version, part), "sha256": None}],
            "built_at": _now(),
            "host": os.environ.get("BUILD_HOST_LABEL", "local"),
        }

    def add_available_samples(self, part: Optional[int] = None) -> dict[str, int]:
        """
        Optimize and append all samples whose sensor data files are on disk and that are not yet in the dataset.
        :param part: The part the files on disk come from (the group of the new chunks in the catalog)
        :return: The number of added samples per split
        """
        build = self.build_record(part)
        added = {}
        for split in SPLITS:
            dataset, split_dir = self.datasets[split], storage.join(self.output_dir, split)
            done = set(self.tokens[split])
            indices, incomplete = [], 0
            for i, token in enumerate(dataset.sample_tokens):
                if token in done:
                    continue
                available = [os.path.exists(f) for f in dataset.required_files(i)]
                if all(available):
                    indices.append(i)
                elif any(available):
                    incomplete += 1
            if incomplete:
                logger.warning(f"{incomplete} {split} samples have only part of their sensor data files on disk")
            if indices:
                if self.tokens[split]:
                    snapshot_split(split_dir)
                tokens = self.datamodule.optimize_split(
                    output_dir=split_dir,
                    split=split,
                    indices=indices,
                    append=len(self.tokens[split]) > 0,
                    num_workers=self.num_workers,
                    chunk_bytes=self.chunk_bytes,
                )
                self.tokens[split].extend(tokens)
                self.counts[split] = torch.cat([self.counts[split], self.all_counts(split)[indices]])
                write_target_counts(split_dir, self.counts[split], self.tokens[split])
            self.update_catalog(split, part, build)
            added[split] = len(indices)
        return added

    def update_catalog(self, split: str, part: Optional[int], build: dict) -> None:
        """Add the chunks of the index that the catalog lacks, from the part and the build (after the target counts)."""
        split_dir = storage.join(self.output_dir, split)
        if not storage.exists(storage.join(split_dir, INDEX_FILE)):
            return
        path = storage.join(split_dir, catalog.CATALOG_FILE)
        entries = catalog.loads(storage.read_bytes(path) if storage.exists(path) else None)
        index = storage.read_bytes(storage.join(split_dir, INDEX_FILE))
        counts = {"counts": self.counts[split], "sample_tokens": self.tokens[split]}
        groups = [None if part is None else str(part)] * len(json.loads(index)["chunks"])
        client = storage.s3_client() if storage.is_remote(split_dir) else None

        def sha256(name: str) -> str:
            return storage.sha256(storage.join(split_dir, name), client)

        build_id = catalog.build_id(build)
        dataset = self.datamodule.dataset
        if catalog.add_chunks(entries, index, counts, groups, sha256, build=build_id):
            entries["builds"][build_id] = build
            entries["dataset"] = {"id": f"{dataset.name.lower()}/{dataset.version}", "terms": NUSCENES_TERMS}
            catalog.save_at(entries, self.output_dir, split)

    def uncataloged_splits(self) -> list[str]:
        """The splits with chunks of parts that are done but without catalog: built before catalogs."""
        return [
            split
            for split in SPLITS
            if self.parts_done
            and storage.exists(storage.join(self.output_dir, split, INDEX_FILE))
            and not storage.exists(storage.join(self.output_dir, split, catalog.CATALOG_FILE))
        ]

    def all_counts(self, split: str) -> torch.Tensor:
        """The targets per class of all samples of the split (from the metadata, no sensor data required)."""
        if not hasattr(self, "_all_counts"):
            self._all_counts = {}
        if split not in self._all_counts:
            self._all_counts[split] = self.datasets[split].count_targets()
        return self._all_counts[split]


def build(
    datamodule,
    output_dir: str,
    parts: Optional[Sequence[int]] = None,
    num_workers: Optional[int] = None,
    chunk_bytes: Optional[int | str] = None,
    keep_raw: bool = False,
    source_url: str = NUSCENES_URL,
    source_dir: Optional[str] = None,
    fetch_part: Optional[Callable[[int], list[str]]] = None,
    mirror: Optional[str] = None,
) -> None:
    """
    :param datamodule: A point_frustums.dataloaders.NuScenesDataModule
    :param output_dir: Local directory or remote URL (s3://...) of the optimized dataset
    :param parts: The trainval parts to process; None processes the samples that are already on disk (as one unit)
    :param num_workers: The number of workers to optimize with; each holds a copy of the NuScenes metadata in memory
    :param chunk_bytes: The size of the litdata chunks
    :param keep_raw: Do not delete the raw files of a part after processing it
    :param source_url: Base URL of the nuScenes archives
    :param source_dir: A directory with (manually) downloaded archives, used instead of source_url where present
    :param fetch_part: Override how the raw files of a part are obtained (returns the paths of the files to delete)
    :param mirror: An s3:// URL to copy the chunks of the (local) stream to after each part
    """
    if mirror is not None and (storage.is_remote(output_dir) or not storage.is_remote(mirror)):
        raise ValueError(f"A mirror needs a local output directory and an s3:// URL, not {output_dir} and {mirror}")
    dataset_config = datamodule.dataset
    data_root = datamodule.data_root
    check_build_config(output_dir, dataset_config, chunk_bytes)
    if parts is not None:
        ensure_metadata(data_root, dataset_config.version, dataset_config.load_can, source_url)
    state = StreamingBuild(datamodule, output_dir, num_workers=num_workers, chunk_bytes=chunk_bytes)
    if uncataloged := state.uncataloged_splits():
        raise RuntimeError(
            f"{output_dir} has no catalog for {', '.join(uncataloged)} (built before catalogs); convert it first with "
            f"python -m point_frustums.utils.catalog init --stream {output_dir}"
        )

    if state.state() != state.stored_state:  # The backfill of a file from before schema 1, or a stale in_progress
        state.write_state()
    if mirror is not None and state.totals:
        mirror_stream(output_dir, mirror)  # Catch up on a copy that failed or was interrupted

    units: list[Optional[int]] = list(parts) if parts is not None else [None]
    progress = JobProgress(n_parts=sum(part is None or not state.is_done(part) for part in units))

    def file_list(part: int) -> str:
        return os.path.join(data_root, f".build-part-{part:02d}.files")

    def part_source(part: int) -> Optional[str]:
        if fetch_part is not None:
            return None
        url = part_url(dataset_config.version, part, source_url, source_dir)
        return "folder" if url.startswith("file:") else "mirror"

    def fetch_part_listed(part: int) -> list[str]:
        url = part_url(dataset_config.version, part, source_url, source_dir)
        logger.info(f"Downloading and extracting {url} into {data_root}")
        return download_and_extract(url, data_root, file_list=file_list(part), on_progress=progress.fetched)

    def clean_up(part: int, files: Sequence[str] = ()) -> None:
        if not keep_raw:
            remove_files(sorted(set(files) | set(read_file_list(file_list(part)))), data_root)
        if os.path.exists(file_list(part)):
            os.remove(file_list(part))

    termination = Termination()
    previous_handler = signal.signal(signal.SIGTERM, termination.handle)
    try:
        for part in units:
            # Without parts: the samples whose files are on disk, nothing to fetch or clean up
            label = "files on disk" if part is None else f"part {part}"
            if part is not None and state.is_done(part):
                logger.info(f"Part {part} is already done, skipping")
                clean_up(part)  # Terminated after the part was done but before its raw files were removed
                continue
            t_start = time.time()
            state.start_part(part)
            files = []
            if part is not None:
                progress.start(label)
            if part is not None and fetch_part is None:
                files = fetch_part_listed(part)
            elif part is not None:
                files = fetch_part(part)
                with open(file_list(part), "a", encoding="utf-8") as f:
                    f.writelines(file + "\n" for file in files)
            # A cancel now waits until the part is done (see Termination)
            progress.update(f"{label}: optimize", safe_to_cancel=False)
            with termination:
                added = state.add_available_samples(part)
                state.mark_done(part, source=None if part is None else part_source(part))
                if part is not None:
                    progress.update(f"{label}: cleanup", safe_to_cancel=False)
                    clean_up(part, files)
            progress.part_done()
            logger.info(
                f"{label}: added {added} samples to {output_dir} in {(time.time() - t_start) / 60:.1f}min, in "
                f"total { {split: len(state.tokens[split]) for split in SPLITS} }"
            )
            if mirror is not None:
                progress.update(f"{label}: mirror", safe_to_cancel=True)
                mirror_stream(output_dir, mirror)
            if not storage.is_remote(output_dir):  # After the copy, so that the mirror is read with the part
                refresh_descriptor(output_dir, mirror, datamodule)
        progress.update("done", safe_to_cancel=True)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        if state.in_progress is not None:  # Stopped while fetching or optimizing a part
            state.in_progress = None
            try:
                state.write_state()
            except Exception as err:  # pylint: disable=broad-exception-caught
                logger.warning(f"Could not clear in_progress in {STATE_FILE}: {err}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="All other arguments are passed to the LightningCLI (e.g. --config configs/point_frustums.yaml) to "
        "configure the datamodule.",
    )
    parser.add_argument("--output", required=True, help="Local directory or s3://bucket/prefix of the dataset")
    parser.add_argument("--parts", default=None, help="Trainval parts to process, e.g. 1-10 or 1,4; default: on disk")
    parser.add_argument("--num-workers", type=int, default=4, help="Optimization workers (each holds the metadata)")
    parser.add_argument("--chunk-bytes", default="64MB", help="Size of the litdata chunks")
    parser.add_argument("--keep-raw", action="store_true", help="Keep the raw files of the parts")
    parser.add_argument("--source-url", default=NUSCENES_URL, help="Base URL of the nuScenes archives")
    parser.add_argument("--source-dir", default=None, help="Directory with downloaded archives, used where present")
    parser.add_argument("--mirror", default=None, help="s3://bucket/prefix to copy the local output to after each part")
    args, cli_args = parser.parse_known_args(argv)

    from pytorch_lightning.cli import LightningCLI  # pylint: disable=import-outside-toplevel

    cli = LightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        run=False,
        args=[*cli_args, "--trainer.logger=false", "--trainer.accelerator=cpu"],
    )
    build(
        cli.datamodule,
        output_dir=args.output if storage.is_remote(args.output) else os.path.abspath(args.output),
        parts=parse_parts(args.parts) if args.parts else None,
        num_workers=args.num_workers,
        chunk_bytes=args.chunk_bytes,
        keep_raw=args.keep_raw,
        source_url=args.source_url,
        source_dir=args.source_dir,
        mirror=args.mirror,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
