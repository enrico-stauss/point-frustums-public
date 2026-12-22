"""
Copy the chunks of a litdata stream between a local directory and S3-compatible object storage (e.g. Cloudflare R2),
in either direction. A stream holds one litdata dataset per split (train/, val/), each with its chunks, catalog.json
(point_frustums.utils.catalog), index.json and target_counts.pt, and build_config.yaml at the root. A copy is a set of
chunks: the sync copies the chunks of the source catalogs that the destination lacks, compared by filename and sha256,
and never deletes any (map/decisions/2026-12-15-streams-as-chunk-sets.md).

    AWS_PROFILE=<profile> python -m point_frustums.utils.stream_sync SRC DST [--splits val ...] [--groups 6 1-5 ...]
        [--chunks chunk-0-0.bin ...] [--dry-run]

--splits selects the chunks by split; --groups (alias --parts) by the exact group of their catalog entries ("1-5"
selects the chunks of the group "1-5", 3 selects none of them) and --chunks by filename; a chunk named by --groups or by
--chunks is selected (both empty: all).

Refused before anything is copied: a source split without catalog (write it with `python -m point_frustums.utils.
catalog init`), a destination split with index.json but without catalog (the same), a chunk that the destination holds
under the same filename with another sha256 (a conflict), and a build_config.yaml that differs. Chunks of the
destination without catalog entry, left by an interrupted sync, are hashed and kept if they match the source. Every
copied chunk is checked against its catalog entry with the sha256 computed while it is transferred. Catalog entries
of the destination whose chunk is gone are dropped (the chunk is copied again if selected).

A chunk whose connection breaks is copied again, CHUNK_ATTEMPTS times in total; then, and on any other error, the sync
ends once the chunks in flight are done, and records them like a cancel.

Commit order, so that a reader sees complete files only: the chunks (the destination catalogs are checkpointed every
CHECKPOINT_FILES chunks or CHECKPOINT_S seconds, so a rerun after a cancel resumes), build_config.yaml, then per split
catalog.json, target_counts.pt and index.json, the latter two regenerated from the destination catalog with the
chunks in build order; the destination catalog takes the dataset, terms and builds of the source catalog. The source
is read through its catalogs only, so it may be built while it is copied. The build bookkeeping (build_state.json,
*.prev), the catalog history and the expmgr descriptor (dataset.json) of a copy are never copied.

remove() (the expmgr job data.remove, point_frustums.dataloaders.build_jobs) deletes chunks from one copy: it writes the
catalog without them, regenerates index.json and target_counts.pt (a split without chunks keeps only its catalog) and
then deletes the chunk files, so that a reader never sees an index naming a deleted chunk. It refuses to delete the last
copy of a chunk (no other copy holds the chunk with the same sha256) unless allow_last_copy is set.

Exit codes: 0 done, 1 failed, 2 refused, 3 cancelled (SIGTERM/SIGINT; the chunks that are complete are recorded, a
rerun resumes).

Credentials and the endpoint come only from the AWS configuration chain (see point_frustums.utils.storage), never
from arguments, and nothing is logged but URLs.

Licence: the nuScenes terms forbid redistribution and a stream derived from it is a copy; keep the bucket private and
the access tokens scoped to it.
"""

import argparse
import concurrent.futures as cf
import json
import logging
import os
import posixpath
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

from botocore.exceptions import ClientError, ConnectionError as S3ConnectionError, HTTPClientError
from s3transfer.exceptions import RetriesExceededError

from point_frustums.utils import catalog, storage

log = logging.getLogger(__name__)

EXIT_DONE, EXIT_FAILED, EXIT_REFUSED, EXIT_CANCELLED = 0, 1, 2, 3
INDEX_FILE = "index.json"
COUNTS_FILE = "target_counts.pt"
BUILD_CONFIG_FILE = "build_config.yaml"
# The expmgr descriptor of a local copy (point_frustums.dataloaders.describe) describes that copy only
DESCRIPTOR_FILE = "dataset.json"
CHECKPOINT_FILES, CHECKPOINT_S = 50, 30.0
# Chunks transferred at once, each over up to TRANSFER_CONFIG.max_concurrency connections. An upload shares a much
# narrower line: with 64 connections on ~4.5 MB/s, R2 closed one whose 16 MB part took minutes
UPLOAD_WORKERS, DOWNLOAD_WORKERS = 4, 16
# A broken connection is retried per request (by botocore), then per chunk after a pause
REQUEST_ATTEMPTS = 10
CHUNK_ATTEMPTS, CHUNK_RETRY_PAUSE_S = 3, 30.0
CONNECTION_ERRORS = (S3ConnectionError, HTTPClientError, RetriesExceededError)


class Refused(Exception):
    """The source or the destination cannot be synced as they are; nothing was written (exit code 2)."""


class Cancelled(Exception):
    """Stopped at a safe point between files (exit code 3)."""


class _Location:
    """Read and write whole files below a local directory or s3:// prefix."""

    def __init__(self, root: str, client: Any):
        self.root, self.client = root.rstrip("/"), client
        self.remote = storage.is_remote(root)

    def path(self, rel: str) -> str:
        return storage.join(self.root, rel)

    def list(self) -> dict[str, int]:
        if not self.remote and not storage.exists(self.root):
            return {}
        return storage.list_files(self.root, self.client)

    def read(self, rel: str) -> Optional[bytes]:
        if not self.remote:
            try:
                with open(self.path(rel), "rb") as f:
                    return f.read()
            except FileNotFoundError:
                return None
        try:
            return self.client.get_object(**self._object(rel))["Body"].read()
        except ClientError as err:
            if err.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise

    def write(self, rel: str, data: bytes) -> None:
        if self.remote:
            self.client.put_object(Body=data, **self._object(rel))
            return
        path = self.path(rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.tmp", "wb") as f:
            f.write(data)
        os.replace(f"{path}.tmp", path)

    def delete(self, rel: str) -> None:
        if self.remote:
            self.client.delete_object(**self._object(rel))
        elif os.path.exists(self.path(rel)):
            os.remove(self.path(rel))

    def sha256(self, rel: str) -> str:
        return storage.sha256(self.path(rel), self.client)

    def _object(self, rel: str) -> dict[str, str]:
        bucket, key = storage.split_url(self.path(rel))
        return {"Bucket": bucket, "Key": key}


def _transfer(src: _Location, dst: _Location, rel: str, sha256: str) -> None:
    """Copy one chunk; keep it only if its sha256, computed while it is read or written, is the expected one."""
    if dst.remote:
        actual = src.sha256(rel)
        if actual == sha256:
            storage.upload_file(src.path(rel), dst.path(rel), dst.client)
    else:
        actual = storage.download_file(src.path(rel), dst.path(rel), src.client)
        if actual != sha256:
            dst.delete(rel)
    if actual != sha256:
        raise RuntimeError(f"{src.path(rel)} has sha256 {actual}, its catalog entry {sha256}; rebuild it")


def committed(location: _Location, split: str, data: Optional[bytes]) -> Optional[bytes]:
    """
    The catalog.json of a split if it is committed: it names the chunks of the index.json. A checkpoint of a cancelled
    sync names more and never goes into the catalog history (catalog.save).
    """
    if data is None:
        return None
    index = location.read(posixpath.join(split, INDEX_FILE))
    indexed = {chunk["filename"] for chunk in json.loads(index)["chunks"]} if index is not None else set()
    return data if indexed == set(catalog.loads(data)["chunks"]) else None


def _held_catalogs(
    target: _Location, splits: Sequence[str], listing: dict[str, int], replaced: dict[str, Optional[bytes]]
) -> dict[str, dict]:
    """
    The catalogs of the destination, without the entries whose chunk is gone.
    :param replaced: Filled with the committed catalog.json of every split (None if none)
    """
    held = {}
    for split in splits:
        rel = posixpath.join(split, catalog.CATALOG_FILE)
        if rel not in listing and posixpath.join(split, INDEX_FILE) in listing:
            raise Refused(
                f"{target.path(split)} has no {catalog.CATALOG_FILE}; write it first with "
                f"python -m point_frustums.utils.catalog init --stream {target.root}"
            )
        data = target.read(rel)
        replaced[split] = committed(target, split, data)
        held[split] = catalog.loads(data)
        for name in [name for name in held[split]["chunks"] if posixpath.join(split, name) not in listing]:
            log.warning("%s is in the catalog of %s but gone, dropping its entry", name, target.path(split))
            del held[split]["chunks"][name]
    return held


def _take_builds(cat: dict, source: dict) -> None:
    """Keep exactly the build entries that the chunks of cat name, from cat or the source catalog."""
    builds = {**cat["builds"], **source["builds"]}
    cat["builds"] = {e["build"]: builds[e["build"]] for e in cat["chunks"].values() if e["build"] in builds}


def is_selected(split: str, name: str, entry: dict, groups: Sequence[str], chunks: Sequence[str]) -> bool:
    """Whether --groups and --chunks select a chunk; a chunk is named by its filename or as <split>/<filename>."""
    if not groups and not chunks:
        return True
    return str(entry["group"]) in groups or name in chunks or posixpath.join(split, name) in chunks


def write_split(location: "_Location", split: str, cat: dict, replaced: Optional[bytes]) -> int:
    """Commit a split from its catalog: catalog.json, then target_counts.pt and index.json if they change.
    :param replaced: The committed catalog.json the operation started from (for the history, see catalog.save)
    :return: The number of files written"""
    catalog.save(cat, split, replaced, location.write)
    if not cat["chunks"]:
        location.delete(posixpath.join(split, INDEX_FILE))
        location.delete(posixpath.join(split, COUNTS_FILE))
        return 1
    index, counts = catalog.regenerate(cat)
    if location.read(posixpath.join(split, INDEX_FILE)) == index:
        return 1
    if counts is None:
        location.delete(posixpath.join(split, COUNTS_FILE))
    else:
        location.write(posixpath.join(split, COUNTS_FILE), counts)
    location.write(posixpath.join(split, INDEX_FILE), index)
    return 2 if counts is None else 3


def sync(
    src: str,
    dst: str,
    dry_run: bool = False,
    workers: Optional[int] = None,
    splits: Optional[Sequence[str]] = None,
    groups: Optional[Sequence[str]] = None,
    chunks: Optional[Sequence[str]] = None,
    stop: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[dict], None]] = None,
    client: Any = None,
) -> dict[str, int]:
    """
    Copy the chunks of the stream at src that dst lacks (one local, the other s3://), see the module docstring.
    :param workers: Chunks that are transferred at once; None: UPLOAD_WORKERS or DOWNLOAD_WORKERS
    :param splits: Copy only the chunks of these splits (e.g. ["val"]); None: all
    :param groups: Copy only the chunks of these groups (e.g. ["6", "1-5"]) or named by chunks; both None: all
    :param chunks: Copy only the chunks with these filenames (or <split>/<filename>) or of groups
    :param stop: Set to cancel at the next safe point (raises Cancelled)
    :param on_progress: Called with {done, total, unit, phase, safe_to_cancel} after every chunk
    :return: {"files": transferred files, "bytes": transferred bytes, "skipped": selected chunks that dst holds}; a dry
        run gives the chunks it would transfer and their bytes
    """
    if storage.is_remote(src) == storage.is_remote(dst):
        raise ValueError("Exactly one of SRC and DST has to be an s3:// URL")
    stop = stop or threading.Event()
    workers = workers or (UPLOAD_WORKERS if storage.is_remote(dst) else DOWNLOAD_WORKERS)
    client = client or storage.s3_client(
        max_pool_connections=workers * storage.TRANSFER_CONFIG.max_concurrency + 4, max_attempts=REQUEST_ATTEMPTS
    )
    source, target = _Location(src, client), _Location(dst, client)

    source_splits = sorted(posixpath.dirname(rel) for rel in source.list() if posixpath.basename(rel) == INDEX_FILE)
    if not source_splits:
        raise Refused(f"No <split>/{INDEX_FILE} below {src}")
    if missing := sorted(set(splits or ()) - set(source_splits)):
        raise Refused(f"The source has no split {', '.join(missing)} (it has {', '.join(source_splits)})")
    sources = {}
    for split in splits or source_splits:
        data = source.read(posixpath.join(split, catalog.CATALOG_FILE))
        if data is None:
            raise Refused(
                f"{source.path(split)} has no {catalog.CATALOG_FILE}; write it first with "
                f"python -m point_frustums.utils.catalog init --stream {src}"
            )
        sources[split] = catalog.loads(data)
    # Listed after reading the catalogs: every chunk they name is complete, a chunk missing now was deleted
    source_listing = source.list()
    selected: dict[str, dict[str, dict]] = {}
    for split, cat in sources.items():
        selected[split] = {}
        for name, entry in cat["chunks"].items():
            if not is_selected(split, name, entry, groups or (), chunks or ()):
                continue
            if posixpath.join(split, name) not in source_listing:
                log.warning("%s is in the catalog of %s but gone, not copying it", name, source.path(split))
                continue
            selected[split][name] = entry

    build_config = source.read(BUILD_CONFIG_FILE)
    target_config = target.read(BUILD_CONFIG_FILE)
    if build_config is not None and target_config is not None and build_config != target_config:
        raise Refused(f"{target.path(BUILD_CONFIG_FILE)} differs from {source.path(BUILD_CONFIG_FILE)}: other samples")

    listing = target.list()
    replaced: dict[str, Optional[bytes]] = {}
    held = _held_catalogs(target, list(selected), listing, replaced)
    for split, cat in held.items():
        cat["config"] = cat["config"] or sources[split]["config"]
        cat["dataset"] = sources[split]["dataset"] or cat["dataset"]
    unknown = [
        (posixpath.dirname(rel), posixpath.basename(rel))
        for rel in listing
        if posixpath.dirname(rel) in held and rel.endswith(".bin")
        and posixpath.basename(rel) not in held[posixpath.dirname(rel)]["chunks"]
    ]  # fmt: skip
    if strangers := [f"{split}/{name}" for split, name in unknown if name not in sources[split]["chunks"]]:
        raise Refused(f"{dst} holds chunks that no catalog describes, e.g. {strangers[0]}; remove them or catalog them")
    conflicts = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = pool.map(target.sha256, [posixpath.join(split, name) for split, name in unknown])
        for (split, name), sha in zip(unknown, hashes):
            if sha == sources[split]["chunks"][name]["sha256"]:
                held[split]["chunks"][name] = sources[split]["chunks"][name]
            else:
                conflicts.append(f"{split}/{name}")
    conflicts += [
        f"{split}/{name}"
        for split, entries in selected.items()
        for name, entry in entries.items()
        if name in held[split]["chunks"] and held[split]["chunks"][name]["sha256"] != entry["sha256"]
    ]
    if conflicts:
        raise Refused(
            f"{len(conflicts)} chunks of {dst} have the filename but not the sha256 of those of {src}, e.g. "
            f"{conflicts[0]}: the copies were built apart; copy into another destination or remove the chunks"
        )
    todo = [(split, name) for split, chunks in selected.items() for name in chunks if name not in held[split]["chunks"]]
    total = sum(selected[split][name]["bytes"] for split, name in todo)
    stats = {"files": 0, "bytes": 0, "skipped": sum(map(len, selected.values())) - len(todo)}
    log.info("%s -> %s: %d chunks to copy (%.2f GB), %d held", src, dst, len(todo), total / 1e9, stats["skipped"])
    if dry_run:
        return {**stats, "files": len(todo), "bytes": total}

    def progress(phase: str) -> None:
        if on_progress is not None:
            on_progress({"done": stats["bytes"], "total": total, "unit": "B", "phase": phase, "safe_to_cancel": True})

    def checkpoint() -> None:
        # The catalog the sync started from goes into the history once, when it is first replaced
        for split, cat in held.items():
            _take_builds(cat, sources[split])
            if cat["chunks"]:
                catalog.save(cat, split, replaced.pop(split, None), target.write)

    def copy_chunk(split: str, name: str) -> bool:
        for attempt in range(1, CHUNK_ATTEMPTS + 1):
            if stop.is_set():
                return False
            try:
                _transfer(source, target, posixpath.join(split, name), selected[split][name]["sha256"])
                return True
            except Exception as err:  # pylint: disable=broad-exception-caught
                if isinstance(err, CONNECTION_ERRORS):
                    if stop.is_set():
                        return False
                    if attempt < CHUNK_ATTEMPTS:
                        log.warning(
                            "%s/%s: %s, attempt %d of %d", split, name, type(err).__name__, attempt, CHUNK_ATTEMPTS
                        )
                        stop.wait(CHUNK_RETRY_PAUSE_S)
                        continue
                # Set here and not by the main thread, or this worker could start the next chunk before
                stop.set()
                raise
        return False

    errors = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(copy_chunk, split, name): (split, name) for split, name in todo}
        last_checkpoint, since_checkpoint = time.monotonic(), 0
        while pending:
            finished, _ = cf.wait(pending, timeout=1.0, return_when=cf.FIRST_COMPLETED)
            for future in finished:
                split, name = pending.pop(future)
                try:
                    copied = future.result()
                except Exception as err:  # pylint: disable=broad-exception-caught
                    errors.append(err)
                    continue
                if not copied:
                    continue
                held[split]["chunks"][name] = selected[split][name]
                since_checkpoint += 1
                stats["files"] += 1
                stats["bytes"] += selected[split][name]["bytes"]
                progress("chunks")
            if since_checkpoint and (
                since_checkpoint >= CHECKPOINT_FILES or time.monotonic() - last_checkpoint > CHECKPOINT_S
            ):
                checkpoint()
                last_checkpoint, since_checkpoint = time.monotonic(), 0
    if since_checkpoint:
        checkpoint()
    if errors:
        raise errors[0]
    if stop.is_set():
        raise Cancelled(f"Cancelled after {stats['files']} chunks")

    if build_config is not None and target_config is None:
        target.write(BUILD_CONFIG_FILE, build_config)
        stats["files"] += 1
    for split, cat in held.items():
        _take_builds(cat, sources[split])
        if cat["chunks"]:
            stats["files"] += write_split(target, split, cat, replaced.pop(split, None)) - 1
    progress("metadata")
    log.info("Synced %d files (%.2f GB), %d chunks held", stats["files"], stats["bytes"] / 1e9, stats["skipped"])
    return stats


def remove(
    location: str,
    splits: Optional[Sequence[str]] = None,
    groups: Optional[Sequence[str]] = None,
    chunks: Optional[Sequence[str]] = None,
    others: Sequence[tuple[str, Optional[str]]] = (),
    allow_last_copy: bool = False,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """
    Delete the selected chunks from the copy at location, see the module docstring.
    :param others: The other copies of the stream as (location, AWS profile to read it with or None)
    :return: {"removed": {split: [filename, ...]}, "bytes": ..., "last_copies": [<split>/<filename>, ...],
        "unreadable": [location of another copy that could not be read: its chunks count as absent]}
    """
    target = _Location(location, client or storage.s3_client())
    listing = target.list()
    cataloged = sorted(posixpath.dirname(rel) for rel in listing if posixpath.basename(rel) == catalog.CATALOG_FILE)
    indexed = {posixpath.dirname(rel) for rel in listing if posixpath.basename(rel) == INDEX_FILE}
    if uncataloged := sorted(indexed.difference(cataloged).intersection(splits or indexed)):
        raise Refused(
            f"{target.path(uncataloged[0])} has no {catalog.CATALOG_FILE}; write it first with "
            f"python -m point_frustums.utils.catalog init --stream {location}"
        )
    originals = {
        split: target.read(posixpath.join(split, catalog.CATALOG_FILE))
        for split in cataloged
        if not splits or split in splits
    }
    cats = {split: catalog.loads(data) for split, data in originals.items()}
    doomed = {
        split: {name for name, e in cat["chunks"].items() if is_selected(split, name, e, groups or (), chunks or ())}
        for split, cat in cats.items()
    }
    held, unreadable = set(), []
    for uri, profile in others:
        other = _Location(uri, storage.s3_client(profile=profile) if storage.is_remote(uri) else None)
        try:
            for split in doomed:
                entries = catalog.loads(other.read(posixpath.join(split, catalog.CATALOG_FILE)))["chunks"]
                held |= {(split, name, e["sha256"]) for name, e in entries.items()}
        except Exception as err:  # pylint: disable=broad-exception-caught
            log.warning("Cannot read the catalogs of %s, its chunks count as absent: %s", uri, err)
            unreadable.append(uri)
    last = sorted(
        f"{split}/{name}"
        for split, names in doomed.items()
        for name in names
        if (split, name, cats[split]["chunks"][name]["sha256"]) not in held
    )
    result = {
        "removed": {split: sorted(names) for split, names in doomed.items() if names},
        "bytes": sum(cats[split]["chunks"][name]["bytes"] for split, names in doomed.items() for name in names),
        "last_copies": last,
        "unreadable": unreadable,
    }
    if last and not allow_last_copy:
        raise Refused(
            f"{len(last)} chunks of {location} have no other copy, e.g. {last[0]}; copy them first (data.sync, "
            f"python -m point_frustums.utils.stream_sync {location} <other copy>) or allow deleting the last copy"
        )
    if dry_run or not result["removed"]:
        return result
    for split, names in doomed.items():
        if not names:
            continue
        cat = cats[split]
        cat["chunks"] = {name: e for name, e in cat["chunks"].items() if name not in names}
        _take_builds(cat, cat)
        write_split(target, split, cat, committed(target, split, originals[split]))
    for split, names in doomed.items():
        for name in names:
            target.delete(posixpath.join(split, name))
    state = target.read(catalog.STATE_FILE)
    if state is not None:
        # The totals of the bookkeeping equal the sums over the index of every split
        state = json.loads(state)
        for split, cat in cats.items():
            if split in state.get("totals", {}):
                entries = cat["chunks"].values()
                state["totals"][split] = {
                    "items": sum(e["items"] for e in entries),
                    "chunks": len(entries),
                    "bytes": sum(e["bytes"] for e in entries),
                }
        target.write(catalog.STATE_FILE, json.dumps(state, indent=1).encode())
    log.info("Removed %d chunks (%.2f GB) from %s", sum(map(len, doomed.values())), result["bytes"] / 1e9, location)
    return result


def write_job_progress(state: dict) -> None:
    """
    Started as an expmgr job (EXPMGR_PROGRESS set): the progress in the file expmgr reads (format expmgr.job.progress,
    not imported: point_frustums does not depend on expmgr), the bytes copied of all bytes to copy, so the Data page
    shows a bar with the rate and the time left. Atomic, the server never reads half a file; a failure only warns.
    """
    path = os.environ.get("EXPMGR_PROGRESS")
    if not path:
        return
    value = {"done": state["done"], "total": state["total"], "unit": "bytes", "phase": state["phase"]}
    value["safe_to_cancel"] = state.get("safe_to_cancel", True)
    try:
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(f"{path}.tmp", path)
    except OSError as err:
        log.warning("Could not write the progress to %s: %s", path, err)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="Local directory or s3:// URL of the stream")
    parser.add_argument("dst", help="Local directory or s3:// URL (the other kind than SRC)")
    parser.add_argument("--splits", nargs="+", help="Copy only the chunks of these splits (e.g. val)")
    # TEMPORARY: see map/temporary.md (--parts)
    parser.add_argument("--groups", "--parts", nargs="+", help="Copy only the chunks of these groups (e.g. 6 or 1-5)")
    parser.add_argument("--chunks", nargs="+", help="Copy only these chunks (filename or <split>/<filename>)")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be copied")
    parser.add_argument(
        "--workers",
        type=int,
        help=f"Chunks transferred at once (default: {UPLOAD_WORKERS} up, {DOWNLOAD_WORKERS} down)",
    )
    parser.add_argument("--profile", default=None, help="AWS profile of the s3:// copy (default: AWS_PROFILE)")
    args = parser.parse_args(argv)
    storage.use_profile(args.profile)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    stop, last = threading.Event(), [0.0]

    def on_signal(signum, _frame) -> None:
        log.warning("Received %s, stopping after the files in flight", signal.Signals(signum).name)
        stop.set()

    def on_progress(state: dict) -> None:
        if time.monotonic() - last[0] > 5.0 or state["phase"] != "chunks":
            last[0] = time.monotonic()
            log.info("progress %s", json.dumps(state))
            write_job_progress(state)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        sync(
            args.src, args.dst, dry_run=args.dry_run, workers=args.workers, splits=args.splits, groups=args.groups,
            chunks=args.chunks,
            stop=stop, on_progress=on_progress,
        )  # fmt: skip
    except Refused as err:
        log.error("Refused: %s", err)
        return EXIT_REFUSED
    except Cancelled as err:
        log.warning("%s; rerun to resume", err)
        return EXIT_CANCELLED
    except Exception as err:  # pylint: disable=broad-exception-caught
        log.error("Failed: %s: %s", type(err).__name__, err)
        return EXIT_FAILED
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
