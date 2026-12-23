"""
Describe a litdata stream of a dataset in an expmgr dataset descriptor (schema expmgr.dataset/1, defined by
tools/expmgr/schema/dataset-1.json): where it is built (a local directory and optionally a remote copy), and per split
the items, chunks, bytes, fingerprint and objects per class. Full mode adds the totals of the whole splits from the
metadata, the scenes covered by the stream and panels (objects by range, objects without lidar points).

    python -m point_frustums.dataloaders.describe --stream litdata/nuscenes-trainval-lidar \\
        [--remote s3://<bucket>/nuscenes-trainval-lidar --remote-id r2 --profile pf-r2-ro] [--output PATH]

    # Full mode loads the metadata of the stream's dataset version (on trainval: minutes and GBs of RAM); the dataset
    # settings come from the stream's build_config.yaml, no training config is read
    python -m point_frustums.dataloaders.describe --stream ... --full

Quick mode reads only index.json, target_counts.pt, catalog.json, build_state.json and build_config.yaml of each
location; the metadata totals and panels are carried over from the previous descriptor (a panel holds the fingerprint
it was computed for, so a reader can mark it stale once the stream grew). A location that cannot be read keeps its last
values with status "unreachable", a one-line error and the time it was last read. The parts of a location are the
groups of its catalogs (point_frustums.utils.catalog), and the fingerprint of a cataloged split is the chunk-hash
fingerprint of its chunks (equal for every copy holding the same chunks); a split without catalog keeps the sha1 of its
index.json. The remote is compared with the local copy by the sha256 of the chunks per split ("compare": chunks in
both, only in the remote, only local, conflicts); copies may hold any subset, so only a conflict (a chunk of the same
name with other content) is a warning. A location without catalog is described from build_state.json with the note
"no catalog" and not compared.

The chunk view of the Data page: per location "chunks" ({split: {filename: first 12 hex digits of its sha256}}, what
the copy holds; an absent location holds none of the catalog's chunks, so it can be the target of a sync) and per
stream "catalog" ({split: [{name, group, items, bytes, sha256 (12 hex), classes?}, ...]}, the union of the entries of
all locations in the order of a regenerated index; "classes" are the chunk's objects per class of the taxonomy, summed
over its items, where the catalog has item counts) and "terms" (the dataset's terms of use from a catalog). A chunk
is present in a location if listed there, a conflict if its hash differs from another location's.

Credentials for the remote come only from the AWS configuration chain (AWS_PROFILE or --profile, see
point_frustums.utils.storage); the descriptor holds URLs, the profile name and error messages, never a secret.
"""

import argparse
import bisect
import datetime
import glob
import hashlib
import io
import json
import math
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import boto3
import torch
import yaml
from botocore.config import Config
from botocore.exceptions import ClientError

from point_frustums.dataloaders.build_streaming import (
    INDEX_FILE,
    N_TRAINVAL_PARTS,
    SPLITS,
    STATE_FILE,
    git_commit,
    part_archive,
    stream_datamodule,
)
from point_frustums.dataloaders.sampling import TARGET_COUNTS_FILE
from point_frustums.dataloaders.stream_config import BUILD_CONFIG_FILE
from point_frustums.utils import catalog, storage

SCHEMA = "expmgr.dataset/1"
DESCRIPTOR_FILE = "dataset.json"
RANGE_EDGES = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 1e9]
# The sample_data whose ego pose the range of an annotation is measured from (as the official evaluation does)
EGO_POSE_CHANNEL = "LIDAR_TOP"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _one_line(err: BaseException) -> str:
    message = str(err).strip().splitlines()
    return f"{type(err).__name__}: {message[0] if message else ''}"[:300]


class _Reader:
    """Read whole files below a local directory or s3:// prefix; a missing file reads as None."""

    def __init__(self, root: str, profile: Optional[str] = None):
        self.root = root.rstrip("/")
        self.client = None
        if storage.is_remote(root):
            session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
            self.client = session.client("s3", config=Config(retries={"max_attempts": 2}))

    def read(self, rel: str) -> Optional[bytes]:
        path = storage.join(self.root, rel)
        if self.client is None:
            try:
                with open(path, "rb") as f:
                    return f.read()
            except FileNotFoundError:
                return None
        bucket, key = storage.split_url(path)
        try:
            return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except ClientError as err:
            if err.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise


@dataclass
class LocationRead:
    """The descriptor entry of a location plus what the comparison and full mode need."""

    location: dict
    indices: dict[str, bytes] = field(default_factory=dict)
    counts: dict[str, dict] = field(default_factory=dict)
    hashes: dict[str, dict[str, str]] = field(default_factory=dict)  # per split: chunk filename -> sha256
    entries: dict[str, dict[str, dict]] = field(default_factory=dict)  # per split: the catalog entries
    terms: Optional[dict] = None


def read_location(
    location_id: str, uri: str, profile: Optional[str] = None, n_classes: Optional[int] = None
) -> LocationRead:
    """
    Read the state of a stream at uri; never raises for a location that cannot be read (status "unreachable").
    :param n_classes: The number of classes of the taxonomy; objects per class are only given if the counts match
    """
    location = {"id": location_id, "kind": "s3" if storage.is_remote(uri) else "local", "uri": uri}
    if profile is not None:
        location["profile"] = profile
    result = LocationRead(location)
    try:
        reader = _Reader(uri, profile)
        state_bytes = reader.read(STATE_FILE)
        # build_state.json with or without the per-part bookkeeping: only parts_done is required
        state = json.loads(state_bytes) if state_bytes else {}
        splits, groups, uncataloged = {}, set(), False
        for split in SPLITS:
            index = reader.read(f"{split}/{INDEX_FILE}")
            if index is None:
                continue
            result.indices[split] = index
            fingerprint = hashlib.sha1(index).hexdigest()
            chunks = json.loads(index)["chunks"]
            items = [chunk["chunk_size"] for chunk in chunks]
            entry = {
                "fingerprint": f"sha1:{fingerprint}",
                "items": sum(items),
                "bytes": sum(chunk["chunk_bytes"] for chunk in chunks),
                "chunks": {
                    "n": len(chunks),
                    "items_min": min(items, default=0),
                    "items_max": max(items, default=0),
                    "bytes_mean": round(sum(chunk["chunk_bytes"] for chunk in chunks) / max(1, len(chunks))),
                },
            }
            catalog_bytes = reader.read(f"{split}/{catalog.CATALOG_FILE}")
            if catalog_bytes is None:
                uncataloged = True
            else:
                cat = catalog.loads(catalog_bytes)
                entries = cat["chunks"]
                result.entries[split] = entries
                result.hashes[split] = {name: entry["sha256"] for name, entry in entries.items()}
                result.terms = result.terms or (cat["dataset"] or {}).get("terms")
                groups |= {entry["group"] for entry in entries.values() if entry["group"] is not None}
                entry["fingerprint"] = catalog.fingerprint(result.hashes[split].items())
            counts_bytes = reader.read(f"{split}/{TARGET_COUNTS_FILE}")
            if counts_bytes is not None:
                content = torch.load(io.BytesIO(counts_bytes), weights_only=True)
                # Counts of another index (a writer between two files) are not the counts of this split
                if content["fingerprint"] == fingerprint:
                    result.counts[split] = content
                    if n_classes is not None and content["counts"].shape[1] == n_classes:
                        entry["objects"] = content["counts"].sum(dim=0).tolist()
            splits[split] = entry
    except Exception as err:  # pylint: disable=broad-exception-caught
        # Any failure (credentials, network, a corrupt file) only affects this location
        location.update(status="unreachable", error=_one_line(err))
        return LocationRead(location)
    if not splits and not state:
        location.update(status="absent", error=None, as_of=_now())
        return result
    if uncataloged:
        result.hashes, result.entries = {}, {}
        parts = [str(p) for p in sorted(state.get("parts_done", []))]
        location["note"] = "no catalog"
    else:
        parts = sorted(groups, key=lambda group: (catalog.group_order(group), group))
    location.update(status="ok", error=None, as_of=_now(), parts=parts)
    if result.hashes:
        location["chunks"] = {
            split: {n: sha[:12] for n, sha in sorted(h.items())} for split, h in result.hashes.items()
        }
    if state.get("parts"):
        location["part_entries"] = state["parts"]
    if state.get("in_progress"):
        location["in_progress"] = state["in_progress"]
    location["splits"] = splits
    return result


def compare(local: LocationRead, remote: LocationRead) -> tuple[dict, list[str]]:
    """
    Compare the chunks of two copies per split by sha256 (only the splits both hold).
    :return: Per split the number of chunks in both, only in the remote, only local and the conflicting filenames; the
        warnings
    """
    splits, warnings = {}, []
    for split in sorted(set(local.hashes) & set(remote.hashes)):
        here, there = remote.hashes[split], local.hashes[split]
        conflicts = sorted(name for name in here.keys() & there.keys() if here[name] != there[name])
        splits[split] = {
            "same": len(here.keys() & there.keys()) - len(conflicts),
            "only_here": len(here.keys() - there.keys()),
            "only_local": len(there.keys() - here.keys()),
            "conflicts": conflicts,
        }
        if conflicts:
            warnings.append(
                f"{remote.location['id']} and local differ on {len(conflicts)} {split} chunks, e.g. {conflicts[0]}"
            )
    return splits, warnings


def chunk_catalog(reads: Sequence[LocationRead]) -> dict[str, list[dict]]:
    """Per split the union of the catalog entries of the locations, in the order of a regenerated index."""
    union: dict[str, dict[str, dict]] = {}
    for read in reads:
        for split, entries in read.entries.items():
            union.setdefault(split, {}).update(entries)
    return {
        split: [_catalog_entry(name, e) for name, e in catalog.ordered(entries)]
        for split, entries in sorted(union.items())
    }


def _catalog_entry(name: str, e: dict) -> dict:
    entry = {"name": name, "group": e["group"], "items": e["items"], "bytes": e["bytes"], "sha256": e["sha256"][:12]}
    if e.get("counts"):
        # The objects per class of the chunk: the column sums of its items' counts
        entry["classes"] = [sum(column) for column in zip(*e["counts"])]
    return entry


def full_stats(datamodule, local: LocationRead, stream_id: str) -> tuple[dict, dict[str, int], list[dict]]:
    """
    Compute from the metadata the totals of the whole splits, the scenes covered by the local stream and the panels of
    the local stream (objects by range, objects without lidar points and within the official class range).
    :param datamodule: A point_frustums.dataloaders.NuScenesDataModule
    :return: The splits, the scenes per split of the local stream and the panels
    """
    # Imported here: it pulls torchmetrics, which quick mode does not need
    from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES  # pylint: disable=import-outside-toplevel

    classes = list(datamodule.dataset.annotations.class_aliases)
    max_range = torch.tensor([NUSCENES_CLASS_RANGES.get(alias, math.inf) for alias in classes])
    splits, scenes, panels = {}, {}, []
    for split in SPLITS:
        dataset = datamodule.nuscenes_split(split)
        db = dataset.db
        splits[split] = {
            "scenes": len(dataset.scenes),
            "frames": len(dataset),
            "objects": dataset.count_targets().sum(dim=0).tolist(),
        }
        tokens = local.counts.get(split, {}).get("sample_tokens")
        if not tokens:
            continue
        scenes[split] = len({db.get("sample", token)["scene_token"] for token in tokens})
        histogram = torch.zeros((len(classes), len(RANGE_EDGES) - 1), dtype=torch.int64)
        no_points, in_range = torch.zeros(len(classes), dtype=torch.int64), torch.zeros(len(classes), dtype=torch.int64)
        for token in tokens:
            sample = db.get("sample", token)
            ego_pose_token = db.get("sample_data", sample["data"][EGO_POSE_CHANNEL])["ego_pose_token"]
            ego = db.get("ego_pose", ego_pose_token)["translation"]
            for annotation_token in sample["anns"]:
                annotation = db.get("sample_annotation", annotation_token)
                label = dataset.relevant_label(annotation)
                if label is None:
                    continue
                c = label.value
                distance = math.hypot(annotation["translation"][0] - ego[0], annotation["translation"][1] - ego[1])
                histogram[c, min(bisect.bisect_right(RANGE_EDGES, distance), len(RANGE_EDGES) - 1) - 1] += 1
                no_points[c] += annotation["num_lidar_pts"] == 0
                in_range[c] += distance <= max_range[c]
        scope, fingerprint = f"{stream_id}@local/{split}", local.location["splits"][split]["fingerprint"]
        panels.append(
            {
                "id": f"range-{split}",
                "kind": "histogram",
                "title": f"Objects by range ({split})",
                "unit": "m",
                "edges": RANGE_EDGES,
                "scope": scope,
                "fingerprint": fingerprint,
                "series": {alias: histogram[c].tolist() for c, alias in enumerate(classes)},
            }
        )
        panels.append(
            {
                "id": f"objects-{split}",
                "kind": "table",
                "title": f"Objects without lidar points and within the official class range ({split})",
                "scope": scope,
                "fingerprint": fingerprint,
                "columns": ["class", "objects", "without lidar points", "within range"],
                "rows": [
                    [alias, int(histogram[c].sum()), int(no_points[c]), int(in_range[c])]
                    for c, alias in enumerate(classes)
                ],
            }
        )
    return splits, scenes, panels


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _du(path: str) -> int:
    return sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(path) for name in names)


def describe(
    stream: str,
    remote: Optional[str] = None,
    remote_id: str = "remote",
    profile: Optional[str] = None,
    previous: Optional[dict] = None,
    datamodule=None,
    full: bool = False,
    dataset_id: Optional[str] = None,
) -> dict:
    """
    Build the descriptor of the litdata stream in the local directory stream (and its remote copy).
    :param previous: The last descriptor, whose values are kept where they cannot be read or computed now
    :param datamodule: A point_frustums.dataloaders.NuScenesDataModule; required for full mode, else only used for
        what the build_config.yaml of the stream does not tell (classes, name and version)
    :param dataset_id: Overrides the id "<name>/<version>"
    """
    if full and datamodule is None:
        raise ValueError("Full mode needs the datamodule (pass the training config)")
    stream = os.path.abspath(stream)
    previous = previous or {}
    build_config = yaml.safe_load(_Reader(stream).read(BUILD_CONFIG_FILE) or b"{}") or {}
    dataset = build_config.get("dataset") or {}
    classes = (dataset.get("annotations") or {}).get("class_aliases")
    if datamodule is not None:
        configured = list(datamodule.dataset.annotations.class_aliases)
        if classes is not None and classes != configured and full:
            raise ValueError(f"The classes of the config {configured} differ from those of the stream {classes}")
        classes = classes or configured
        dataset = dataset or {"name": datamodule.dataset.name, "version": datamodule.dataset.version}
    name, version = dataset.get("name"), dataset.get("version")
    if dataset_id is None and (name is None or version is None):
        raise ValueError(f"{stream} has no {BUILD_CONFIG_FILE}, pass the training config or the dataset id")
    dataset_id = dataset_id or f"{name.lower()}/{version}"
    sensors = {s_id: s for s_id, s in (dataset.get("sensors") or {}).items() if s.get("active", True)}
    stream_id = "+".join(sorted({s["modality"] for s in sensors.values() if "modality" in s})) or "stream"

    reads = [read_location("local", stream, n_classes=len(classes) if classes else None)]
    if remote is not None:
        reads.append(read_location(remote_id, remote, profile, n_classes=len(classes) if classes else None))
    previous_locations = {
        loc["id"]: loc for s in previous.get("streams", []) if s.get("id") == stream_id for loc in s["locations"]
    }
    warnings = []
    for read in reads:
        if read.location["status"] == "unreachable" and read.location["id"] in previous_locations:
            # Keep the last known values (and their as_of) of a location that cannot be read now
            last = previous_locations[read.location["id"]]
            read.location = {**last, **{k: read.location[k] for k in ("uri", "status", "error")}}
            read.location.setdefault("as_of", None)
        elif read.location["status"] == "unreachable":
            read.location["as_of"] = None
    local = reads[0]
    if remote is not None and local.hashes and reads[1].hashes:
        reads[1].location["compare"], warnings = compare(local, reads[1])

    same_classes = (previous.get("taxonomy") or {}).get("classes") == classes
    splits, panels, scenes = previous.get("splits") if same_classes else None, previous.get("panels", []), {}
    if full:
        splits, scenes, panels = full_stats(datamodule, local, stream_id)
    else:
        # The scenes of a split stay valid as long as its fingerprint is unchanged
        for split, entry in previous_locations.get("local", {}).get("splits", {}).items():
            current = local.location.get("splits", {}).get(split, {})
            if "scenes" in entry and entry.get("fingerprint") == current.get("fingerprint"):
                scenes[split] = entry["scenes"]
    for split, n in scenes.items():
        if split in local.location.get("splits", {}):
            local.location["splits"][split]["scenes"] = n

    descriptor: dict[str, Any] = {
        "schema": SCHEMA,
        "id": dataset_id,
        "family": dataset_id.split("/")[0],
        "version": version or dataset_id.split("/")[-1],
        "title": f"{name or dataset_id.split('/')[0]} {version or ''}".strip(),
        "generated": {
            "at": _now(),
            "by": "point_frustums.dataloaders.describe",
            "commit": git_commit(),
            "mode": "full" if full else "quick",
        },
    }
    if classes:
        taxonomy_hash = hashlib.sha1(",".join(classes).encode()).hexdigest()[:8]
        descriptor["taxonomy"] = {"id": f"point-frustums-{len(classes)}-{taxonomy_hash}", "classes": classes}
    if splits:
        descriptor["splits"] = splits
    if version == "v1.0-trainval":
        descriptor["parts"] = [
            {"id": str(p), "label": part_archive(version, p)} for p in range(1, N_TRAINVAL_PARTS + 1)
        ]
    lidar = [s for s in sensors.values() if s.get("modality") == "lidar"]
    descriptor["streams"] = [
        {
            "id": stream_id,
            "format": "litdata",
            "config": {
                "sensors": sorted(sensors),
                **({"sweeps": lidar[0]["sweeps"]} if lidar and "sweeps" in lidar[0] else {}),
                **({"chunk_bytes": build_config["chunk_bytes"]} if "chunk_bytes" in build_config else {}),
            },
            "locations": [read.location for read in reads],
        }
    ]
    chunks = chunk_catalog(reads)
    # The chunks of a location that cannot be read now keep the entries of the last descriptor
    last_stream = next((s for s in previous.get("streams", []) if s.get("id") == stream_id), {})
    last = last_stream.get("catalog", {})
    for read in reads:
        for split, names in read.location.get("chunks", {}).items() if read.location["status"] == "unreachable" else ():
            known = {e["name"] for e in chunks.get(split, [])}
            chunks.setdefault(split, []).extend(
                e for e in last.get(split, []) if e["name"] in names and e["name"] not in known
            )
    if chunks:
        descriptor["streams"][0]["catalog"] = chunks
        for read in reads:
            if read.location["status"] == "absent":
                read.location["chunks"] = {split: {} for split in chunks}
    if terms := next((read.terms for read in reads if read.terms), last_stream.get("terms")):
        descriptor["streams"][0]["terms"] = terms
    existing = stream
    while not os.path.exists(existing):
        existing = os.path.dirname(existing)
    descriptor["storage"] = {"volume_free_bytes": shutil.disk_usage(existing).free}
    if full:
        descriptor["storage"]["raw_root"] = {"path": datamodule.data_root, "bytes": _du(datamodule.data_root)}
    descriptor["panels"] = panels
    descriptor["warnings"] = warnings
    return descriptor


def describe_again(path: str) -> dict:
    """
    Describe a stream again from its descriptor: the stream is the descriptor's directory, its remote copy, the
    profile to read it with and the dataset id are the ones the descriptor names (quick mode).
    """
    previous = _read_json(path)
    locations = [loc for s in previous.get("streams", [])[:1] for loc in s.get("locations", [])]
    remote = next((loc for loc in locations if loc.get("kind") == "s3"), None)
    return describe(
        os.path.dirname(path),
        remote=remote and remote["uri"],
        remote_id=remote["id"] if remote else "remote",
        profile=(remote or {}).get("profile") or os.environ.get("AWS_PROFILE"),
        previous=previous,
        dataset_id=previous.get("id"),
    )


def write_descriptor(descriptor: dict, path: str) -> None:
    """Write atomically, so that a reader never sees a partial descriptor."""
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        json.dump(descriptor, f, indent=1)
    os.replace(f"{path}.tmp", path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="--full reads the dataset settings from the stream's build_config.yaml. For a stream without one, all "
        "other arguments are passed to the LightningCLI (e.g. --config configs/point_frustums.yaml) to configure the "
        "datamodule.",
    )
    parser.add_argument("--stream", required=True, help="Local directory of the litdata stream")
    parser.add_argument("--remote", default=None, help="s3://bucket/prefix of the remote copy of the stream")
    parser.add_argument("--remote-id", default="remote", help="Name of the remote location, e.g. r2")
    parser.add_argument("--profile", default=None, help="AWS profile to read the remote with (default: AWS_PROFILE)")
    parser.add_argument("--full", action="store_true", help="Also compute the metadata totals and panels (slow)")
    parser.add_argument(
        "--id", default=None, help="Dataset id, default: the descriptor's, else <name>/<version> of the stream"
    )
    parser.add_argument("--output", default=None, help=f"Descriptor path, default: <stream>/{DESCRIPTOR_FILE}")
    parser.add_argument(
        "--also",
        default=None,
        help=f"Also describe again every other stream below this directory that has a {DESCRIPTOR_FILE}, from it",
    )
    args, cli_args = parser.parse_known_args(argv)
    if args.remote is not None and not storage.is_remote(args.remote):
        parser.error("--remote must be an s3:// URL")
    datamodule = None
    if args.full and not cli_args:
        # The stream defines what it holds (its build_config.yaml): no training config needed
        datamodule = stream_datamodule(args.stream)
    elif cli_args:
        # A stream without build_config.yaml (built before it existed): the settings from the given config
        from pytorch_lightning.cli import LightningCLI  # pylint: disable=import-outside-toplevel

        cli = LightningCLI(
            parser_kwargs={"parser_mode": "omegaconf"},
            run=False,
            args=[*cli_args, "--trainer.logger=false", "--trainer.accelerator=cpu"],
        )
        datamodule = cli.datamodule
    output = os.path.abspath(args.output or os.path.join(args.stream, DESCRIPTOR_FILE))
    previous = _read_json(output)
    descriptor = describe(
        args.stream,
        remote=args.remote,
        remote_id=args.remote_id,
        profile=args.profile or os.environ.get("AWS_PROFILE"),
        previous=previous,
        datamodule=datamodule,
        full=args.full,
        # A described stream keeps its id (expmgr knows the dataset by it) unless --id gives another
        dataset_id=args.id or previous.get("id"),
    )
    write_descriptor(descriptor, output)
    print(output)
    for path in sorted(glob.glob(os.path.join(os.path.abspath(args.also), "*", DESCRIPTOR_FILE))) if args.also else ():
        if path == output:
            continue
        try:
            write_descriptor(describe_again(path), path)
            print(path)
        except Exception as err:  # pylint: disable=broad-exception-caught
            # One stream that cannot be described must not keep the others from it
            print(f"{path}: not described again: {_one_line(err)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
