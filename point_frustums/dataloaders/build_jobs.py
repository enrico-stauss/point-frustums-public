"""
The nuScenes dataset jobs of expmgr (`[[jobs]]` in expmgr.toml): the checks that expmgr runs before it starts a job,
and the verify job. A check gets the path of a JSON file with the validated parameters as its last argument and prints
one JSON object, also when it refuses (exit code 0; anything else is a failed check):
    {"ok": bool, "errors": [...], "warnings": [...], "argv": [...], "reads": [...], "writes": [...],
     "disk": [{"path": ..., "bytes": ...}], "estimate_s": ...}
expmgr runs argv instead of the job's template, holds the job while another one writes what it reads or a training
reads what it writes, and refuses it if the disk space does not suffice.

    python -m point_frustums.dataloaders.build_jobs check-build [--local-streams DIR] PARAMS.json
    python -m point_frustums.dataloaders.build_jobs check-verify PARAMS.json
    python -m point_frustums.dataloaders.build_jobs verify --output DIR [--fix]

check-build (params: parts, output, source_dir, num_workers) refuses parts that are done, and an s3:// output that a
local stream under --local-streams mirrors while that one holds parts the output does not (the local stream would no
longer be a prefix of it; copy it with point_frustums.utils.stream_sync first). The disk space it asks for: the raw
files of the largest part in the data root, and the stored size of the parts in a local output (from the parts of
build_state.json, else a default).

verify (params: output, fix) checks that the index.json, target_counts.pt, build_state.json and build_config.yaml of a
stream agree and lists the chunks that the index does not reference or that are missing; with --fix it deletes the
unreferenced chunks of a local stream. It exits 1 if a problem remains and reports it in EXPMGR_RESULT as well.
"""

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Sequence
from typing import Any, Optional

import yaml

from point_frustums import ROOT_DIR
from point_frustums.dataloaders.build_streaming import (
    BUILD_CONFIG_FILE,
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
from point_frustums.utils import storage, stream_sync

DATASET, VERSION = "NuScenes", "v1.0-trainval"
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


def stored_bytes_per_part(state: dict) -> int:
    """The mean stored size of the parts in build_state.json (an entry may cover several parts, e.g. "1-5")."""
    n_parts, n_bytes = 0, 0
    for key, entry in (state.get("parts") or {}).items():
        size = sum(entry.get(split, {}).get("bytes", 0) for split in SPLITS)
        if size > 0:
            n_parts += len(parse_parts(key))
            n_bytes += size
    return round(n_bytes / n_parts) if n_parts else DEFAULT_PART_BYTES


def local_mirrors(output: str, local_streams: Optional[str]) -> list[str]:
    """The local streams directly below local_streams whose expmgr descriptor lists output as a location."""
    if local_streams is None or not os.path.isdir(local_streams):
        return []
    mirrors = []
    for name in sorted(os.listdir(local_streams)):
        path = os.path.join(local_streams, name, stream_sync.DESCRIPTOR_FILE)
        try:
            with open(path, encoding="utf-8") as f:
                descriptor = json.load(f)
        except (OSError, ValueError):
            continue
        uris = {
            location.get("uri", "").rstrip("/")
            for stream in descriptor.get("streams", [])
            for location in stream.get("locations", [])
        }
        if output in uris:
            mirrors.append(os.path.join(local_streams, name))
    return mirrors


def check_build(params: dict, local_streams: Optional[str] = None) -> dict[str, Any]:
    errors, warnings = [], []
    try:
        parts = sorted({int(part) for part in params.get("parts") or []})
    except ValueError:
        parts = []
    if not parts or not all(1 <= part <= N_TRAINVAL_PARTS for part in parts):
        errors.append(f"parts: one or more of 1-{N_TRAINVAL_PARTS}, not {params.get('parts')}")
    output = _abs(params["output"])
    source_dir = os.path.abspath(params["source_dir"]) if params.get("source_dir") else None
    num_workers = int(params.get("num_workers") or 2)
    if source_dir is not None and not os.path.isdir(source_dir):
        errors.append(f"source_dir {source_dir} does not exist")

    try:
        state = _read_state(output)
    except Exception as err:  # pylint: disable=broad-exception-caught
        # Without the parts that are done the build may not run (e.g. no credentials for the bucket)
        return {"ok": False, "errors": [*errors, f"cannot read {storage.join(output, STATE_FILE)}: {err}"]}
    done = set(state.get("parts_done", []))
    if already := sorted(done.intersection(parts)):
        errors.append(f"parts {format_parts(already)} of {output} are done already")
    if in_progress := state.get("in_progress"):
        warnings.append(
            f"part {in_progress.get('part')} is in progress since {in_progress.get('since')} (or was interrupted)"
        )

    if storage.is_remote(output):
        for mirror in local_mirrors(output, local_streams):
            ahead = set(_read_state(mirror).get("parts_done", [])) - done
            if ahead:
                errors.append(
                    f"{mirror} holds parts {format_parts(ahead)} that {output} does not; copy them first "
                    f"(python -m point_frustums.utils.stream_sync {mirror} {output})"
                )
            else:
                warnings.append(f"{mirror} falls behind {output}; copy it back with stream_sync to build it locally")

    data_root = configured_data_root()
    if data_root is None:
        # The build would ask for it on stdin, which a job does not have
        errors.append(f"no data root for {DATASET} {VERSION} in .data-root.yaml")
    config = os.path.abspath(CONFIG)
    if not os.path.isfile(config):
        errors.append(f"{config} does not exist (the check runs in the repository)")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    todo = [part for part in parts if part not in done]
    sizes = {part: archive_bytes(part_url(VERSION, part, NUSCENES_URL, source_dir)) for part in todo}
    if unknown := [part for part, size in sizes.items() if size is None]:
        warnings.append(
            f"the archive size of parts {format_parts(unknown)} is unknown, assuming {DEFAULT_ARCHIVE_BYTES / 1e9:.0f}GB"
        )
    archives = [size or DEFAULT_ARCHIVE_BYTES for size in sizes.values()]
    raw_bytes = round(max(archives) * RAW_PER_ARCHIVE_BYTE)
    # The raw files of one part at a time; chunks into a bucket are only staged locally
    disk = [{"path": data_root, "bytes": raw_bytes}]
    if not storage.is_remote(output):
        disk.append({"path": output, "bytes": stored_bytes_per_part(state) * len(todo)})
    estimate_s = sum(
        size * RAW_PER_ARCHIVE_BYTE / EXTRACT_BYTES_PER_S + OPTIMIZE_S_PER_PART_AND_WORKER / num_workers
        for size in archives
    )

    argv = [
        *NICE, sys.executable, "-m", "point_frustums.dataloaders.build_streaming",
        "--output", output, "--parts", format_parts(todo), "--num-workers", str(num_workers),
    ]  # fmt: skip
    if source_dir is not None:
        argv += ["--source-dir", source_dir]
    argv += ["--config", config, f"--data.dataset.version={VERSION}"]
    reads = [data_root] + ([source_dir] if source_dir is not None else [])
    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "argv": argv,
        "reads": reads,
        "writes": [output],
        "disk": disk,
        "estimate_s": round(estimate_s),
    }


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
    build_parser = commands.add_parser("check-build", help="The check of the nuscenes.build job")
    build_parser.add_argument("--local-streams", default=None, help="Directory of the local streams (e.g. litdata)")
    build_parser.add_argument("params", help="JSON file of the job parameters")
    commands.add_parser("check-verify", help="The check of the nuscenes.verify job").add_argument("params")
    verify_parser = commands.add_parser("verify", help="Check that the files of a stream agree")
    verify_parser.add_argument("--output", required=True, help="Local directory or s3://bucket/prefix of the stream")
    verify_parser.add_argument("--fix", action="store_true", help="Delete the chunks that the index does not reference")
    args = parser.parse_args(argv)

    if args.command == "verify":
        result = verify(_abs(args.output), fix=args.fix)
        _write_result(result)
        print(json.dumps(result, indent=1))
        return 1 if result["problems"] else 0
    try:
        params = _read_params(args.params)
        if args.command == "check-build":
            result = check_build(params, local_streams=args.local_streams and os.path.abspath(args.local_streams))
        else:
            result = check_verify(params)
    except Exception as err:  # pylint: disable=broad-exception-caught
        # A refusal with the reason is more useful in the form than a failed check
        result = {"ok": False, "errors": [f"{type(err).__name__}: {err}"]}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
