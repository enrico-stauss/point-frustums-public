"""
The dataset jobs of expmgr (`[[jobs]]` in expmgr.toml): the checks that expmgr runs before it starts a job, and the
commands of the verify and remove jobs. A check gets the path of a JSON file with the validated parameters as its last
argument and prints one JSON object, also when it refuses (exit code 0; anything else is a failed check):
    {"ok": bool, "errors": [...], "warnings": [...], "argv": [...], "reads": [...], "writes": [...],
     "disk": [{"path": ..., "bytes": ...}], "estimate_s": ...}
expmgr runs argv instead of the job's template, holds the job while another one writes what it reads or a training
reads what it writes (so a job that declares a copy in "writes" waits while a training reads it), and refuses it if
the disk space does not suffice.

    python -m point_frustums.dataloaders.build_jobs check-build [--local-streams DIR] PARAMS.json
    python -m point_frustums.dataloaders.build_jobs check-verify PARAMS.json
    python -m point_frustums.dataloaders.build_jobs verify --output DIR [--fix]
    python -m point_frustums.dataloaders.build_jobs check-sync PARAMS.json
    python -m point_frustums.dataloaders.build_jobs check-remove [--local-streams DIR] PARAMS.json
    python -m point_frustums.dataloaders.build_jobs remove --location LOC [--splits ..] [--groups ..] [--chunks ..]
        [--allow-last-copy] [--local-streams DIR]

check-build (nuscenes.build; params: version, parts, target, local, bucket, num_workers, source_dir, chunk_bytes,
keep_raw) builds into the
local stream, into the bucket, or both (a local build with --mirror to the bucket); v1.0-mini ignores the parts and
optimizes the files on disk. It refuses the parts whose chunks the catalog of the output holds (a group "1-5" covers
the parts 1 to 5) and a stream pinned to another version or chunk size (build_config.yaml), and warns about parts that another copy
of the stream holds (a copy there is cheaper than a build, and a build next to it gives chunks of the same names with
other content). An existing stream is built from its own pinned settings (no --config in the argv); only a new
stream takes the dataset settings of the training config (CONFIG), which its first build pins. The disk space it asks for: the raw files of the largest part in the data root (of all parts with
keep_raw: they stay), and the stored size of the parts in a local output (the mean over the groups of its catalog, else
a default).

verify (params: output, fix) checks that the index.json, target_counts.pt, build_state.json and build_config.yaml of a
stream agree and lists the chunks that the index does not reference or that are missing; with --fix it deletes the
unreferenced chunks of a local stream. It exits 1 if a problem remains and reports it in EXPMGR_RESULT as well.

check-sync (data.sync; params: src, dst, splits, groups, chunks: words separated by spaces, empty for all) runs the
sync dry (point_frustums.utils.stream_sync), so that a refusal (a conflict, no catalog) shows before the start, and
asks for the space of the chunks to copy into a local destination. A chunk is named by its filename (in every selected
split) or as <split>/<filename>.

check-remove (data.remove; params: location, splits, groups, chunks, allow_last_copy) and remove delete chunks from one
copy (stream_sync.remove). The other copies are the locations of the descriptors (dataset.json, below --local-streams
and in a local location) that name the location, read with their profile; a chunk that none of them holds with the
same sha256 is only deleted with allow_last_copy, and the check lists those chunks. remove checks this again before it
deletes anything and exits 2 on a refusal.
"""

import argparse
import json
import logging
import os
import sys
import urllib.request
from collections.abc import Iterable, Sequence
from typing import Any, Optional

import yaml

from point_frustums import ROOT_DIR
from point_frustums.dataloaders.build_streaming import (
    INDEX_FILE,
    N_TRAINVAL_PARTS,
    NUSCENES_URL,
    SPLITS,
    STATE_FILE,
    format_parts,
    parse_parts,
    part_url,
    remove_orphaned_chunks,
    stream_totals,
)
from point_frustums.dataloaders.sampling import TARGET_COUNTS_FILE, read_target_counts
from point_frustums.dataloaders.stream_config import BUILD_CONFIG_FILE
from point_frustums.utils import catalog, storage, stream_sync

DATASET, VERSION = "NuScenes", "v1.0-trainval"
VERSIONS = ("v1.0-trainval", "v1.0-mini")
TARGETS = ("local", "bucket", "both")
# The chunk sizes the build job offers (litdata's chunk_bytes); a stream keeps the size of its first build
CHUNK_SIZES = ("32MB", "64MB", "128MB", "256MB")
DEFAULT_CHUNK_BYTES = "64MB"
DEFAULT_LOCAL, DEFAULT_BUCKET = "litdata/nuscenes-trainval-lidar", "s3://nuscenes-trainval/nuscenes-trainval-lidar"
CONFIG = "configs/point_frustums.yaml"
# Measured on part 3 (litdata/build-part3.log): 20.1GB extracted from a 14.9GB archive at 21.4MiB/s, then ~7min to
# optimize with 2 workers; a stored part is ~13.5GB
RAW_PER_ARCHIVE_BYTE = 1.35
DEFAULT_ARCHIVE_BYTES = 15_000_000_000
DEFAULT_PART_BYTES = 13_500_000_000
EXTRACT_BYTES_PER_S = 21.4 * 2**20
OPTIMIZE_S_PER_PART_AND_WORKER = 2 * 7 * 60
# The build competes with a training on the GPU for the CPU
NICE = ["nice", "-n", "10"]


def _read_params(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _abs(location: str) -> str:
    return location.rstrip("/") if storage.is_remote(location) else os.path.abspath(os.path.expanduser(location))


def _read_state(output: str) -> dict:
    path = storage.join(output, STATE_FILE)
    return json.loads(storage.read_bytes(path)) if storage.exists(path) else {}


def configured_data_root(dataset: str = DATASET, version: str = VERSION) -> Optional[str]:
    """The data root of .data-root.yaml, read without data_root_getter (which prompts for a missing one)."""
    path = os.path.join(ROOT_DIR, "..", ".data-root.yaml")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return ((yaml.safe_load(f) or {}).get(dataset) or {}).get(version)


def archive_bytes(url: str, timeout_s: float = 5.0) -> Optional[int]:
    """The size of an archive (a file:// URL or the Content-Length of a HEAD request), None if unknown."""
    try:
        if url.startswith("file:"):
            return os.path.getsize(urllib.request.url2pathname(url.removeprefix("file://")))
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout_s) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length is not None else None
    except (OSError, ValueError):
        return None


def _words(value: Any) -> list[str]:
    """A list parameter of a job: a list, or words separated by spaces or commas (empty: none)."""
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return str(value or "").replace(",", " ").split()


def read_catalogs(stream: str) -> dict[str, dict]:
    """The catalogs of the splits of a stream that have one."""
    paths = {split: storage.join(stream, split, catalog.CATALOG_FILE) for split in SPLITS}
    return {split: catalog.loads(storage.read_bytes(path)) for split, path in paths.items() if storage.exists(path)}


def covered_parts(groups: Iterable[Optional[str]]) -> set[int]:
    """The trainval parts that groups cover ("1-5" covers 1 to 5; a group that names no parts none)."""
    parts = set()
    for group in set(groups) - {None}:
        try:
            parts.update(parse_parts(group))
        except ValueError:
            continue
    return parts


def catalog_groups(catalogs: dict[str, dict]) -> list[Optional[str]]:
    return [e["group"] for cat in catalogs.values() for e in cat["chunks"].values()]


def stored_bytes_per_part(catalogs: dict[str, dict]) -> int:
    """The mean stored size of the parts in the catalogs (a group may cover several parts, e.g. "1-5")."""
    n_parts = len(covered_parts(catalog_groups(catalogs)))
    n_bytes = sum(
        e["bytes"] for cat in catalogs.values() for e in cat["chunks"].values() if covered_parts([e["group"]])
    )
    return round(n_bytes / n_parts) if n_parts and n_bytes else DEFAULT_PART_BYTES


def known_locations(uri: str, local_streams: Optional[str]) -> list[dict]:
    """The other locations of the streams whose descriptor (below local_streams, or in uri itself) names uri."""
    paths = [] if storage.is_remote(uri) else [os.path.join(uri, stream_sync.DESCRIPTOR_FILE)]
    if local_streams is not None and os.path.isdir(local_streams):
        paths += [os.path.join(local_streams, name, stream_sync.DESCRIPTOR_FILE) for name in os.listdir(local_streams)]
    others: dict[str, dict] = {}
    for path in sorted({os.path.abspath(p) for p in paths}):
        try:
            with open(path, encoding="utf-8") as f:
                descriptor = json.load(f)
        except (OSError, ValueError):
            continue
        for stream in descriptor.get("streams", []):
            locations = [{**loc, "uri": _abs(loc.get("uri", ""))} for loc in stream.get("locations", [])]
            if any(loc["uri"] == uri for loc in locations):
                others.update({loc["uri"]: loc for loc in locations if loc["uri"] != uri})
    return list(others.values())


def check_build(params: dict, local_streams: Optional[str] = None) -> dict[str, Any]:
    errors, warnings = [], []
    version = params.get("version") or VERSION
    if version not in VERSIONS:
        errors.append(f"version: one of {', '.join(VERSIONS)}, not {version}")
    mini = version == "v1.0-mini"
    try:
        parts = sorted({int(part) for part in _words(params.get("parts"))})
    except ValueError:
        parts = []
    if not mini and (not parts or not all(1 <= part <= N_TRAINVAL_PARTS for part in parts)):
        errors.append(f"parts: one or more of 1-{N_TRAINVAL_PARTS}, not {params.get('parts')}")
    parts = [] if mini else parts
    target = params.get("target") or "local"
    local, bucket = _abs(params.get("local") or DEFAULT_LOCAL), _abs(params.get("bucket") or DEFAULT_BUCKET)
    if target not in TARGETS:
        errors.append(f"target: one of {', '.join(TARGETS)}, not {target}")
    if storage.is_remote(local) or (target != "local" and not storage.is_remote(bucket)):
        errors.append(f"local has to be a directory and bucket an s3:// URL, not {local} and {bucket}")
    output, mirror = (bucket, None) if target == "bucket" else (local, bucket if target == "both" else None)
    source_dir = os.path.abspath(params["source_dir"]) if params.get("source_dir") else None
    num_workers = int(params.get("num_workers") or 2)
    chunk_bytes, keep_raw = params.get("chunk_bytes") or DEFAULT_CHUNK_BYTES, bool(params.get("keep_raw"))
    if chunk_bytes not in CHUNK_SIZES:
        errors.append(f"chunk_bytes: one of {', '.join(CHUNK_SIZES)}, not {chunk_bytes}")
    if source_dir is not None and not os.path.isdir(source_dir):
        errors.append(f"source_dir {source_dir} does not exist")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    try:
        catalogs = read_catalogs(output)
        pinned_path = storage.join(output, BUILD_CONFIG_FILE)
        pinned = yaml.safe_load(storage.read_bytes(pinned_path)) if storage.exists(pinned_path) else {}
        state = _read_state(output)
    except Exception as err:  # pylint: disable=broad-exception-caught
        # Without the parts that are done the build may not run (e.g. no credentials for the bucket)
        return {"ok": False, "errors": [f"cannot read the catalogs of {output}: {err}; check its credentials"]}
    done = covered_parts(catalog_groups(catalogs))
    if already := sorted(done.intersection(parts)):
        errors.append(f"parts {format_parts(already)} of {output} are built already; choose parts it lacks")
    if (pinned_version := ((pinned or {}).get("dataset") or {}).get("version")) not in (None, version):
        errors.append(f"{output} holds a {pinned_version} stream; build {version} into another local or bucket")
    # One chunk size per stream: chunks of another size next to them would make a stream of mixed chunks
    if (pinned_chunks := (pinned or {}).get("chunk_bytes")) is not None and str(pinned_chunks) != chunk_bytes:
        errors.append(f"{output} is built with chunk_bytes {pinned_chunks}; build with it or into another stream")
    if in_progress := state.get("in_progress"):
        warnings.append(
            f"part {in_progress.get('part')} is in progress since {in_progress.get('since')} (or was interrupted)"
        )
    for other in known_locations(output, local_streams):
        if other["uri"] != mirror and (held := sorted(covered_parts(other.get("parts", [])).intersection(parts))):
            warnings.append(
                f"{other['uri']} holds parts {format_parts(held)}: copy them with data.sync instead of building them "
                "again (a build next to a copy gives chunks of the same names with other content)"
            )

    data_root = configured_data_root(version=version)
    if data_root is None:
        # The build would ask for it on stdin, which a job does not have
        errors.append(f"no data root for {DATASET} {version} in .data-root.yaml; add it there")
    # An existing stream is built from its own settings (build_config.yaml); a new one from the dataset settings of the
    # config, pinned at its first build
    config = None if (pinned or {}).get("dataset") else os.path.abspath(CONFIG)
    if config is not None and not os.path.isfile(config):
        errors.append(f"{config} does not exist (the check runs in the repository)")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    sizes = {part: archive_bytes(part_url(version, part, NUSCENES_URL, source_dir)) for part in parts}
    if unknown := [part for part, size in sizes.items() if size is None]:
        warnings.append(
            f"the archive size of parts {format_parts(unknown)} is unknown, assuming {DEFAULT_ARCHIVE_BYTES / 1e9:.0f}GB"
        )
    archives = [size or DEFAULT_ARCHIVE_BYTES for size in sizes.values()]
    # The raw files of one part at a time; chunks into a bucket are only staged locally
    raw = sum(archives) if keep_raw else max(archives, default=0)
    disk = [{"path": data_root, "bytes": round(raw * RAW_PER_ARCHIVE_BYTE)}]
    if not storage.is_remote(output):
        disk.append({"path": output, "bytes": stored_bytes_per_part(catalogs) * len(parts)})
    estimate_s = sum(
        size * RAW_PER_ARCHIVE_BYTE / EXTRACT_BYTES_PER_S + OPTIMIZE_S_PER_PART_AND_WORKER / num_workers
        for size in archives
    )

    argv = [*NICE, sys.executable, "-m", "point_frustums.dataloaders.build_streaming", "--output", output]
    argv += ["--parts", format_parts(parts)] if parts else []
    argv += ["--mirror", mirror] if mirror is not None else []
    argv += ["--num-workers", str(num_workers), "--chunk-bytes", chunk_bytes]
    argv += ["--keep-raw"] if keep_raw else []
    argv += ["--source-dir", source_dir] if source_dir is not None else []
    argv += _profile_args(params)
    argv += ["--config", config, f"--data.dataset.version={version}"] if config is not None else []
    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "argv": argv,
        "reads": [data_root] + ([source_dir] if source_dir is not None else []),
        "writes": [output] + ([mirror] if mirror is not None else []),
        "disk": disk,
        "estimate_s": round(estimate_s),
    }


def _profile_args(params: dict) -> list[str]:
    """The job's bucket profile for the command it runs (the check selected it already, see main)."""
    return ["--profile", params["profile"]] if params.get("profile") else []


def _selection_args(params: dict) -> list[str]:
    args = []
    for key in ("splits", "groups", "chunks"):
        args += [f"--{key}", *words] if (words := _words(params.get(key))) else []
    return args


def check_sync(params: dict) -> dict[str, Any]:
    src, dst = _abs(params.get("src") or ""), _abs(params.get("dst") or "")
    if storage.is_remote(src) == storage.is_remote(dst):
        return {"ok": False, "errors": [f"one of src and dst has to be an s3:// URL, not {src} and {dst}"]}
    try:
        selection = {key: _words(params.get(key)) or None for key in ("splits", "groups", "chunks")}
        stats = stream_sync.sync(src, dst, dry_run=True, **selection)
    except stream_sync.Refused as err:
        return {"ok": False, "errors": [str(err)]}
    argv = [sys.executable, "-m", "point_frustums.utils.stream_sync", src, dst, *_selection_args(params)]
    argv += _profile_args(params)
    result = {"ok": True, "errors": [], "warnings": [], "argv": argv, "reads": [src], "writes": [dst]}
    if not storage.is_remote(dst):
        result["disk"] = [{"path": dst, "bytes": stats["bytes"]}]
    if not stats["files"]:
        result["warnings"].append(f"{dst} holds every selected chunk already; the sync copies nothing")
    return result


def remove_chunks(params: dict, local_streams: Optional[str], dry_run: bool) -> dict[str, Any]:
    """stream_sync.remove with the job's parameters, compared with the other known copies."""
    location = _abs(params["location"])
    others = [(loc["uri"], loc.get("profile")) for loc in known_locations(location, local_streams)]
    selection = {key: _words(params.get(key)) or None for key in ("splits", "groups", "chunks")}
    allow_last_copy = bool(params.get("allow_last_copy"))
    return stream_sync.remove(location, **selection, others=others, allow_last_copy=allow_last_copy, dry_run=dry_run)


def check_remove(params: dict, local_streams: Optional[str] = None) -> dict[str, Any]:
    location = _abs(params.get("location") or "")
    if not storage.is_remote(location) and not os.path.isdir(location):
        return {"ok": False, "errors": [f"{location} does not exist"]}
    try:
        result = remove_chunks({**params, "allow_last_copy": True}, local_streams, dry_run=True)
    except stream_sync.Refused as err:
        return {"ok": False, "errors": [str(err)]}
    warnings = [f"{uri} could not be read: its chunks count as absent" for uri in result["unreadable"]]
    if not result["removed"]:
        return {"ok": False, "errors": [f"{location} holds none of the selected chunks; select chunks it holds"]}
    if (last := result["last_copies"]) and not params.get("allow_last_copy"):
        listed = ", ".join(last[:20]) + (" ..." if len(last) > 20 else "")
        return {
            "ok": False,
            "errors": [
                f"{len(last)} chunks have no other copy than {location}: {listed}; copy them first with data.sync "
                "or set allow_last_copy"
            ],
            "warnings": warnings,
        }
    if last:
        warnings.append(f"{len(last)} chunks are deleted for good (no other copy), e.g. {last[0]}")
    argv = [sys.executable, "-m", "point_frustums.dataloaders.build_jobs", "remove", "--location", location]
    argv += _selection_args(params)
    argv += ["--local-streams", local_streams] if local_streams is not None else []
    argv += ["--allow-last-copy"] if params.get("allow_last_copy") else []
    argv += _profile_args(params)
    return {"ok": True, "errors": [], "warnings": warnings, "argv": argv, "reads": [], "writes": [location]}


def check_verify(params: dict) -> dict[str, Any]:
    output, fix = _abs(params["output"]), bool(params.get("fix"))
    errors = []
    if fix and storage.is_remote(output):
        errors.append("fix deletes chunks of a local stream only")
    elif not storage.is_remote(output) and not os.path.isdir(output):
        errors.append(f"{output} does not exist")
    if errors:
        return {"ok": False, "errors": errors}
    argv = [sys.executable, "-m", "point_frustums.dataloaders.build_jobs", "verify", "--output", output]
    return {
        "ok": True,
        "errors": [],
        "argv": argv + (["--fix"] if fix else []),
        "reads": [output],
        "writes": [output] if fix else [],
    }


def _chunk_files(split_dir: str) -> set[str]:
    if storage.is_remote(split_dir):
        return {rel for rel in storage.list_files(split_dir) if "/" not in rel and rel.startswith("chunk-")}
    return {name for name in os.listdir(split_dir) if name.startswith("chunk-")} if os.path.isdir(split_dir) else set()


def verify(output: str, fix: bool = False) -> dict[str, Any]:
    """
    Check that the files of a stream agree.
    :return: {"problems": [...], "notes": [...], "orphaned": {split: [chunk, ...]}, "removed": {split: [chunk, ...]}},
        notes are what a stream built at once (e.g. v1.0-mini) or before the bookkeeping lacks
    """
    problems, notes, orphaned, removed = [], [], {}, {}
    for split in SPLITS:
        split_dir = storage.join(output, split)
        if not storage.exists(storage.join(split_dir, INDEX_FILE)):
            if _chunk_files(split_dir):
                problems.append(f"{split}: chunks but no {INDEX_FILE}")
            continue
        referenced = {
            chunk["filename"] for chunk in json.loads(storage.read_bytes(storage.join(split_dir, INDEX_FILE)))["chunks"]
        }
        present = _chunk_files(split_dir)
        if missing := sorted(referenced - present):
            problems.append(f"{split}: {len(missing)} chunks of the index are missing (e.g. {missing[0]})")
        if extra := sorted(present - referenced):
            orphaned[split] = extra
            if fix:
                removed[split] = remove_orphaned_chunks(split_dir)
            else:
                problems.append(f"{split}: {len(extra)} chunks are not in the index (an interrupted part)")
        if not storage.exists(storage.join(split_dir, TARGET_COUNTS_FILE)):
            problems.append(f"{split}: no {TARGET_COUNTS_FILE}")
        elif read_target_counts(split_dir) is None:
            problems.append(f"{split}: {TARGET_COUNTS_FILE} does not match {INDEX_FILE}")
    state = _read_state(output)
    if not state:
        notes.append(f"no {STATE_FILE}")
    elif "totals" not in state:
        notes.append(f"{STATE_FILE} has no totals yet (written by the next build)")
    elif state["totals"] != stream_totals(output):
        problems.append(f"the totals of {STATE_FILE} differ from the indices of the splits")
    if state.get("in_progress"):
        problems.append(f"part {state['in_progress'].get('part')} is in progress or was interrupted")
    if not storage.exists(storage.join(output, BUILD_CONFIG_FILE)):
        notes.append(f"no {BUILD_CONFIG_FILE} (written by the next build)")
    return {"problems": problems, "notes": notes, "orphaned": orphaned, "removed": removed}


def _write_result(value: dict) -> None:
    # The format of expmgr.job.result (not imported: point_frustums does not depend on expmgr)
    path = os.environ.get("EXPMGR_RESULT")
    if path:
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(f"{path}.tmp", path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command, job in (("check-build", "nuscenes.build"), ("check-remove", "data.remove")):
        check_parser = commands.add_parser(command, help=f"The check of the {job} job")
        check_parser.add_argument("--local-streams", default=None, help="Directory of the local streams (e.g. litdata)")
        check_parser.add_argument("params", help="JSON file of the job parameters")
    commands.add_parser("check-verify", help="The check of the nuscenes.verify job").add_argument("params")
    commands.add_parser("check-sync", help="The check of the data.sync job").add_argument("params")
    verify_parser = commands.add_parser("verify", help="Check that the files of a stream agree")
    verify_parser.add_argument("--output", required=True, help="Local directory or s3://bucket/prefix of the stream")
    verify_parser.add_argument("--fix", action="store_true", help="Delete the chunks that the index does not reference")
    remove_parser = commands.add_parser("remove", help="Delete chunks from one copy of a stream")
    remove_parser.add_argument("--location", required=True, help="Local directory or s3://bucket/prefix of the copy")
    for key in ("splits", "groups", "chunks"):
        remove_parser.add_argument(f"--{key}", nargs="+", default=[], help=f"Delete only the chunks of these {key}")
    remove_parser.add_argument("--allow-last-copy", action="store_true", help="Also delete chunks without other copy")
    remove_parser.add_argument("--local-streams", default=None, help="Directory of the local streams (e.g. litdata)")
    remove_parser.add_argument(
        "--profile", default=None, help="AWS profile of an s3:// location (default: AWS_PROFILE)"
    )
    args = parser.parse_args(argv)
    local_streams = getattr(args, "local_streams", None) and os.path.abspath(args.local_streams)

    if args.command == "verify":
        result = verify(_abs(args.output), fix=args.fix)
        _write_result(result)
        print(json.dumps(result, indent=1))
        return 1 if result["problems"] else 0
    if args.command == "remove":
        storage.use_profile(args.profile)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
        try:
            result = remove_chunks(vars(args), local_streams, dry_run=False)
        except stream_sync.Refused as err:
            logging.error("Refused: %s", err)
            return stream_sync.EXIT_REFUSED
        _write_result(result)
        print(json.dumps(result, indent=1))
        return 0
    try:
        params = _read_params(args.params)
        storage.use_profile(params.get("profile"))
        if args.command == "check-build":
            result = check_build(params, local_streams=local_streams)
        elif args.command == "check-remove":
            result = check_remove(params, local_streams=local_streams)
        elif args.command == "check-sync":
            result = check_sync(params)
        else:
            result = check_verify(params)
    except Exception as err:  # pylint: disable=broad-exception-caught
        # A refusal with the reason is more useful in the form than a failed check
        result = {"ok": False, "errors": [f"{type(err).__name__}: {err}"]}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
