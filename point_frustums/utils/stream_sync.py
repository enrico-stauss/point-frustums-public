"""
Copy a litdata stream between a local directory and S3-compatible object storage (e.g. Cloudflare R2), in either
direction. A stream is a directory holding one or more optimized litdata datasets (every directory with an index.json,
e.g. train/ and val/), their sidecars (e.g. target_counts.pt) and root files (e.g. build_state.json).

    AWS_PROFILE=<profile> python -m point_frustums.utils.stream_sync SRC DST [--splits val ...] [--verify size|sha256]
        [--dry-run]

Credentials and the endpoint come only from the AWS configuration chain (see point_frustums.utils.storage), never
from arguments, and nothing is logged but URLs.

The source may be appended to while the sync runs: all index.json, sidecars and root files are read once at the start
and checked against each other (the fingerprint of target_counts.pt, the totals of build_state.json). Chunks are
immutable once an index lists them, so the snapshot is a consistent prefix that is copied from memory, index.json byte
for byte. Only the chunks listed in the snapshot are copied, those that the destination already holds with the size
recorded in its stream_manifest.json are skipped (an interrupted sync resumes there). The destination is refused if
its chunk list is not a prefix of the source's (diverged or ahead). Files are committed in an order such that a reader
sees the old or the new state, or fails loudly on a fingerprint mismatch: chunks, then per dataset the sidecars and
index.json, then stream_manifest.json, then the root files with build_state.json last.

`--splits` copies only the named datasets (with the root files): the whole source is still checked, the totals in
build_state.json are cut to the copied datasets, and other datasets the destination already holds are kept. A bucket
can so hold a part of a stream, e.g. only val to stay within a free tier.

Exit codes: 0 done, 1 failed, 2 refused (inconsistent source or diverged destination), 3 cancelled (SIGTERM/SIGINT;
the files that are complete are kept and recorded, a rerun resumes).

Licence: the nuScenes terms forbid redistribution and a stream derived from it is a copy; keep the bucket private and
the access tokens scoped to it.
"""

import argparse
import concurrent.futures as cf
import datetime
import hashlib
import io
import json
import logging
import os
import posixpath
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from botocore.exceptions import ClientError

from point_frustums.utils import storage

log = logging.getLogger(__name__)

EXIT_DONE, EXIT_FAILED, EXIT_REFUSED, EXIT_CANCELLED = 0, 1, 2, 3
INDEX_FILE = "index.json"
COUNTS_FILE = "target_counts.pt"
STATE_FILE = "build_state.json"
MANIFEST_FILE = "stream_manifest.json"
# The expmgr descriptor of a local copy (point_frustums.dataloaders.describe) describes that copy only
DESCRIPTOR_FILE = "dataset.json"
# Leftovers of interrupted writes (ours and litdata's) are never part of a stream
TEMP_SUFFIXES = (".tmp", ".part", ".lock", ".cnt")
SNAPSHOT_RETRIES, SNAPSHOT_RETRY_DELAY_S = 3, 10.0
CHECKPOINT_FILES, CHECKPOINT_S = 50, 30.0


class Refused(Exception):
    """The source is inconsistent or the destination diverged; nothing was written (exit code 2)."""


class _MidCommit(Refused):
    """The source metadata does not fit together, probably because a writer is between two files of a commit."""


class Cancelled(Exception):
    """Stopped at a safe point between files (exit code 3)."""


def _rel(tree: str, name: str) -> str:
    return posixpath.join(tree, name) if tree else name


def _fingerprint(index: bytes) -> str:
    # The same as point_frustums.dataloaders.sampling: sidecars are tagged with the sha1 of the index they belong to
    return hashlib.sha1(index).hexdigest()


def _chunks(index: bytes) -> list[dict]:
    return json.loads(index)["chunks"]


def check_prefix(source_index: bytes, destination_index: bytes, name: str = "") -> None:
    """Raise Refused unless the chunks of the destination index.json are a prefix of those of the source index.json."""
    src = [(c["filename"], c["chunk_bytes"]) for c in _chunks(source_index)]
    dst = [(c["filename"], c["chunk_bytes"]) for c in _chunks(destination_index)]
    if len(dst) > len(src) and dst[: len(src)] == src:
        raise Refused(f"Destination {name or 'stream'} is ahead of the source ({len(dst)} > {len(src)} chunks)")
    if dst != src[: len(dst)]:
        raise Refused(f"Destination {name or 'stream'} diverged from the source")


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

    def sha256(self, rel: str) -> str:
        if not self.remote:
            return storage.sha256_file(self.path(rel))
        sha = hashlib.sha256()
        for block in self.client.get_object(**self._object(rel))["Body"].iter_chunks(2**20):
            sha.update(block)
        return sha.hexdigest()

    def _object(self, rel: str) -> dict[str, str]:
        bucket, key = storage.split_url(self.path(rel))
        return {"Bucket": bucket, "Key": key}


@dataclass
class Snapshot:
    indices: dict[str, bytes]  # per dataset directory ("" for the root)
    metadata: dict[str, bytes]  # sidecars and root files, build_state.json last
    chunks: dict[str, int]  # the chunks listed in the indices with their size, in index order
    state: dict = field(default_factory=dict)  # the parsed build_state.json


def _is_metadata(rel: str) -> bool:
    name = posixpath.basename(rel)
    return not (
        name in (INDEX_FILE, MANIFEST_FILE, DESCRIPTOR_FILE) or name.endswith(".bin") or name.endswith(TEMP_SUFFIXES)
    )


def take_snapshot(src: _Location) -> Snapshot:
    """Read the metadata of the source once and check it for consistency; raise Refused if it is mid-commit."""
    listing = src.list()
    trees = sorted(posixpath.dirname(rel) for rel in listing if posixpath.basename(rel) == INDEX_FILE)
    if not trees:
        raise Refused(f"No {INDEX_FILE} below {src.root}")
    # The indices first: a writer commits an index before its sidecars and root files, so these are at least as new
    indices = {tree: src.read(_rel(tree, INDEX_FILE)) for tree in trees}
    names = sorted((rel for rel in listing if _is_metadata(rel)), key=lambda rel: posixpath.basename(rel) == STATE_FILE)
    metadata = {rel: src.read(rel) for rel in names}
    if any(data is None for data in (*indices.values(), *metadata.values())):
        raise _MidCommit("A metadata file disappeared while reading the source")
    # Listed after reading the indices, so every chunk they name has been written completely
    sizes = src.list()
    chunks = {}
    for tree, index in indices.items():
        for chunk in _chunks(index):
            rel = _rel(tree, chunk["filename"])
            if rel not in sizes:
                raise _MidCommit(f"{rel} is listed in the index but missing in the source")
            chunks[rel] = sizes[rel]

    for tree, index in indices.items():
        counts = metadata.get(_rel(tree, COUNTS_FILE))
        if counts is not None:
            if torch.load(io.BytesIO(counts), weights_only=True).get("fingerprint") != _fingerprint(index):
                raise _MidCommit(f"{_rel(tree, COUNTS_FILE)} does not belong to {_rel(tree, INDEX_FILE)}")
    state = json.loads(metadata[STATE_FILE]) if STATE_FILE in metadata else {}
    for tree, expected in (state.get("totals") or {}).items():
        if tree not in indices:
            raise _MidCommit(f"{STATE_FILE} has totals for {tree} but the source has no such dataset")
        found = _chunks(indices[tree])
        actual = {
            "items": sum(c["chunk_size"] for c in found),
            "chunks": len(found),
            "bytes": sum(c["chunk_bytes"] for c in found),
        }
        if any(actual[key] != expected[key] for key in actual if key in expected):
            raise _MidCommit(f"The totals of {STATE_FILE} do not match {_rel(tree, INDEX_FILE)}")
    return Snapshot(indices=indices, metadata=metadata, chunks=chunks, state=state)


def take_consistent_snapshot(src: _Location) -> Snapshot:
    for attempt in range(SNAPSHOT_RETRIES + 1):
        try:
            return take_snapshot(src)
        except _MidCommit as err:
            if attempt == SNAPSHOT_RETRIES:
                raise Refused(f"Inconsistent source {src.root}: {err}") from err
            log.warning("Inconsistent source (%s), retrying in %.0fs", err, SNAPSHOT_RETRY_DELAY_S)
            time.sleep(SNAPSHOT_RETRY_DELAY_S)
    raise AssertionError("unreachable")


def only_splits(snapshot: Snapshot, splits: Sequence[str]) -> Snapshot:
    """The part of the snapshot that belongs to the given datasets, plus the root files (build_state.json cut to them)"""
    missing = sorted(set(splits) - set(snapshot.indices))
    if missing:
        raise Refused(f"The source has no dataset {', '.join(missing)} (it has {', '.join(sorted(snapshot.indices))})")
    trees = set(splits)

    def in_tree(rel: str) -> bool:
        return posixpath.dirname(rel) in trees

    roots = {rel: data for rel, data in snapshot.metadata.items() if posixpath.dirname(rel) not in snapshot.indices}
    metadata = {rel: data for rel, data in snapshot.metadata.items() if in_tree(rel)} | roots
    state = snapshot.state
    if state.get("totals") and set(state["totals"]) - trees:
        # A reader of the copy checks the totals against its indices: keep only those of the copied datasets
        state = {**state, "totals": {tree: t for tree, t in state["totals"].items() if tree in trees}}
        metadata[STATE_FILE] = json.dumps(state, indent=1).encode()
        metadata = {rel: metadata[rel] for rel in sorted(metadata, key=lambda rel: rel == STATE_FILE)}
    return Snapshot(
        indices={tree: index for tree, index in snapshot.indices.items() if tree in trees},
        metadata=metadata,
        chunks={rel: size for rel, size in snapshot.chunks.items() if in_tree(rel)},
        state=state,
    )


def _transfer(src: _Location, dst: _Location, rel: str) -> str:
    """Copy one file and return its sha256, computed while it is read or written."""
    if dst.remote:
        sha = src.sha256(rel)
        storage.upload_file(src.path(rel), dst.path(rel), dst.client)
        return sha
    return storage.download_file(src.path(rel), dst.path(rel), src.client)


def sync(
    src: str,
    dst: str,
    verify: str = "size",
    dry_run: bool = False,
    workers: int = 16,
    allow_in_progress: bool = False,
    splits: Optional[Sequence[str]] = None,
    stop: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[dict], None]] = None,
    client: Any = None,
) -> dict[str, int]:
    """
    Copy the stream at src to dst (one local, the other s3://), see the module docstring.
    :param splits: Copy only these datasets (e.g. ["val"]) and the root files; None: all
    :param stop: Set to cancel at the next safe point (raises Cancelled)
    :param on_progress: Called with {done, total, unit, phase, safe_to_cancel} after every file
    :return: {"files": transferred files, "bytes": transferred bytes, "skipped": files that were up to date}
    """
    if storage.is_remote(src) == storage.is_remote(dst):
        raise ValueError("Exactly one of SRC and DST has to be an s3:// URL")
    stop = stop or threading.Event()
    client = client or storage.s3_client(max_pool_connections=workers * storage.TRANSFER_CONFIG.max_concurrency + 4)
    source, target = _Location(src, client), _Location(dst, client)

    snapshot = take_consistent_snapshot(source)
    if snapshot.state.get("in_progress"):
        if target.remote and not allow_in_progress:
            raise Refused(f"A build is in progress in {src} (pass --allow-in-progress to upload its last commit)")
        log.warning("A build is in progress in %s, copying its last commit", src)
    source_trees = set(snapshot.indices)
    if splits:
        snapshot = only_splits(snapshot, splits)

    listing = target.list()
    for tree, index in snapshot.indices.items():
        if _rel(tree, INDEX_FILE) in listing:
            check_prefix(index, target.read(_rel(tree, INDEX_FILE)), name=_rel(tree, INDEX_FILE))
    for rel in listing:
        if posixpath.basename(rel) == INDEX_FILE and posixpath.dirname(rel) not in source_trees:
            raise Refused(f"Destination holds {rel}, which the source does not have")
    manifest = json.loads(target.read(MANIFEST_FILE) or b'{"schema": 1, "files": {}, "fingerprints": {}}')
    files: dict[str, dict] = manifest["files"]

    def up_to_date(rel: str, size: int, sha: Optional[str] = None) -> bool:
        entry = files.get(rel, {})
        return listing.get(rel) == size and entry.get("size") == size and (sha is None or entry.get("sha256") == sha)

    # Complete local files that the manifest misses (e.g. a checkpoint was lost) are hashed instead of downloaded
    rehash = [rel for rel, size in snapshot.chunks.items() if not target.remote and listing.get(rel) == size]
    rehash = [rel for rel in rehash if rel not in files or files[rel].get("size") != snapshot.chunks[rel]]
    todo = [rel for rel, size in snapshot.chunks.items() if not up_to_date(rel, size) and rel not in rehash]
    total = sum(snapshot.chunks[rel] for rel in todo)
    stats = {"files": 0, "bytes": 0, "skipped": len(snapshot.chunks) - len(todo) - len(rehash)}
    log.info(
        "%s -> %s: %d of %d chunks to copy (%.2f GB), %d to hash",
        src, dst, len(todo), len(snapshot.chunks), total / 1e9, len(rehash),
    )  # fmt: skip
    if dry_run:
        return stats

    def progress(phase: str) -> None:
        if on_progress is not None:
            on_progress({"done": stats["bytes"], "total": total, "unit": "B", "phase": phase, "safe_to_cancel": True})

    def write_manifest(fingerprints: dict[str, str], keep: Optional[Sequence[str]] = None) -> None:
        content = {
            "schema": 1,
            "files": files if keep is None else {rel: files[rel] for rel in keep if rel in files},
            "fingerprints": fingerprints,
            "synced_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "source": src,
        }
        target.write(MANIFEST_FILE, json.dumps(content, indent=1).encode())

    def copy_chunk(rel: str) -> Optional[str]:
        if stop.is_set():
            return None
        return target.sha256(rel) if rel in rehash else _transfer(source, target, rel)

    errors = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(copy_chunk, rel): rel for rel in rehash + todo}
        last_checkpoint, since_checkpoint = time.monotonic(), 0
        while pending:
            finished, _ = cf.wait(pending, timeout=1.0, return_when=cf.FIRST_COMPLETED)
            for future in finished:
                rel = pending.pop(future)
                try:
                    sha = future.result()
                except Exception as err:  # pylint: disable=broad-exception-caught
                    errors.append(err)
                    stop.set()
                    continue
                if sha is None:
                    continue
                files[rel] = {"size": snapshot.chunks[rel], "sha256": sha}
                since_checkpoint += 1
                if rel not in rehash:
                    stats["files"] += 1
                    stats["bytes"] += snapshot.chunks[rel]
                progress("chunks")
            if since_checkpoint and (
                since_checkpoint >= CHECKPOINT_FILES or time.monotonic() - last_checkpoint > CHECKPOINT_S
            ):
                write_manifest(manifest["fingerprints"])
                last_checkpoint, since_checkpoint = time.monotonic(), 0
    if since_checkpoint:
        write_manifest(manifest["fingerprints"])
    if errors:
        raise errors[0]
    if stop.is_set():
        raise Cancelled(f"Cancelled after {stats['files']} files")

    def commit(rel: str, data: bytes) -> None:
        sha = hashlib.sha256(data).hexdigest()
        if up_to_date(rel, len(data), sha):
            return
        target.write(rel, data)
        files[rel] = {"size": len(data), "sha256": sha}
        stats["files"] += 1
        stats["bytes"] += len(data)

    roots = {rel: data for rel, data in snapshot.metadata.items() if posixpath.dirname(rel) not in snapshot.indices}
    for tree, index in snapshot.indices.items():
        for rel, data in snapshot.metadata.items():
            if rel not in roots and posixpath.dirname(rel) == tree:
                commit(rel, data)
        commit(_rel(tree, INDEX_FILE), index)
    fingerprints = {tree or ".": f"sha1:{_fingerprint(index)}" for tree, index in snapshot.indices.items()}
    expected = [*snapshot.chunks, *(rel for rel in snapshot.metadata if rel not in roots)]
    expected += [_rel(tree, INDEX_FILE) for tree in snapshot.indices]
    if splits:
        # Datasets the destination holds besides the copied ones stay recorded
        others = source_trees - set(snapshot.indices)
        fingerprints = {k: v for k, v in manifest["fingerprints"].items() if k in others} | fingerprints
        expected += [rel for rel in files if posixpath.dirname(rel) in others]
    write_manifest(fingerprints, keep=expected)
    for rel, data in roots.items():  # build_state.json is the last of them
        commit(rel, data)
    expected += list(roots)
    write_manifest(fingerprints, keep=expected)
    progress("metadata")

    sizes = {rel: files[rel]["size"] for rel in expected}
    if verify == "size":
        listing = target.list()
        bad = [rel for rel, size in sizes.items() if listing.get(rel) != size]
    elif verify == "sha256":
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            hashes = dict(zip(expected, pool.map(target.sha256, expected)))
        bad = [rel for rel in expected if hashes[rel] != files[rel]["sha256"]]
    else:
        raise ValueError(f"Unknown verification '{verify}'")
    progress("verify")
    if bad:
        # Forget the bad files, so that a rerun copies them again
        write_manifest(fingerprints, keep=[rel for rel in expected if rel not in bad])
        raise RuntimeError(f"Verification ({verify}) failed for {len(bad)} files in {dst}, e.g. {bad[0]}")
    log.info("Synced %d files (%.2f GB), %d up to date", stats["files"], stats["bytes"] / 1e9, stats["skipped"])
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="Local directory or s3:// URL of the stream")
    parser.add_argument("dst", help="Local directory or s3:// URL (the other kind than SRC)")
    parser.add_argument("--splits", nargs="+", help="Copy only these datasets (e.g. val) and the root files")
    parser.add_argument("--verify", choices=("size", "sha256"), default="size")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be copied")
    parser.add_argument("--workers", type=int, default=16, help="Files that are transferred concurrently")
    parser.add_argument(
        "--allow-in-progress", action="store_true", help="Upload the last commit of a source that is still built"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    stop, last = threading.Event(), [0.0]

    def on_signal(signum, _frame) -> None:
        log.warning("Received %s, stopping after the files in flight", signal.Signals(signum).name)
        stop.set()

    def on_progress(state: dict) -> None:
        if time.monotonic() - last[0] > 5.0 or state["phase"] != "chunks":
            last[0] = time.monotonic()
            log.info("progress %s", json.dumps(state))

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        sync(
            args.src, args.dst, verify=args.verify, dry_run=args.dry_run, workers=args.workers,
            allow_in_progress=args.allow_in_progress, splits=args.splits, stop=stop, on_progress=on_progress,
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
