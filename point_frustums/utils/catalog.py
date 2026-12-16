"""
The catalog of a split of a litdata stream, <split>/catalog.json: one entry per chunk that the copy holds, with what is
needed to compare copies by content, to regenerate the index.json and target_counts.pt of any subset of the chunks and
to trace every chunk to the build and the sources it came from (map/decisions/2026-12-15-streams-as-chunk-sets.md,
map/decisions/2026-12-16-data-governance-cornerstone.md):

    {"schema": 2, "config": <"config" of the litdata index.json>,
     "dataset": {"id": "nuscenes/v1.0-trainval", "terms": {"license": ..., "restriction": ..., "url": ...}} | null,
     "builds": {"<build id>": {"commit": ..., "build_config_sha256": ..., "sources": [{"name": ..., "sha256": null}],
                               "built_at": ..., "host": ...}},
     "chunks": {"chunk-0-0.bin": {"sha256": "...", "bytes": 60942777, "items": 15, "dim": null, "group": "1-5",
                                  "seq": 0, "build": "<build id>" | null, "tokens": [...], "counts": [[...], ...]}}}

"group" is a neutral label of where a chunk came from (a nuScenes trainval part such as "6", "1-5" where only the range
of parts is known, a shard, a corpus source), null where there is none (e.g. v1.0-mini). "seq" is the position of the
chunk in the index.json it was built into; a regenerated index orders the chunks by (first number of the group, seq),
the build order. "build" names the entry of "builds" that wrote the chunk, null where that is unknown (chunks of a
catalog of schema 1, upgraded on read). "tokens" and "counts" (the item ids and targets per class of the items) are
optional; target_counts.pt is regenerated only if every chunk has them. Catalogs of schema 1 ("part" instead of
"group") are read as schema 2 and written as such on the next write.

A build id is the sha256 of (commit, build_config_sha256, sources, built_at), cut to 12 hex digits. The terms of a
dataset come from its dataset code (e.g. point_frustums.dataloaders.nuscenes.NUSCENES_TERMS), never from a config.

The fingerprint of a set of chunks is "sha256:" + sha256 over the sorted lines "<name> <sha256>": equal for every copy
that holds the same chunks, whatever their index.json looks like. It identifies the data a run reads (a selection).

An entry is written only after its chunk is complete, so a catalog read at any time names complete chunks only. Every
copy holds its catalogs; build_state.json stays the bookkeeping of the copy that is built. When an operation (a part of
a build, a sync, a remove, init) commits its final catalog with other content than before, the catalog it replaced is
kept as <split>/catalog-history/<sha256 of its bytes>.json, so that the selection of an older run still resolves; the
checkpoints of a sync never go there. The history belongs to its copy and is never synced.

A stream built before catalogs is converted once (hashes every chunk; an s3:// stream reuses the sha256 that its
stream_manifest.json records for an object of the same size). On a stream that has catalogs, init only sets the
dataset (id and terms, from build_config.yaml and the dataset code) of those that name none:

    AWS_PROFILE=<profile> python -m point_frustums.utils.catalog init --stream <dir or s3://...> [--part LABEL]

Without --part, the groups come from build_state.json: its "parts" entries (chunks per split, in build order), else
the range of "parts_done" (e.g. "1-5") for all chunks.
"""

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import logging
import posixpath
import random
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Optional

import torch
import yaml

from point_frustums.utils import storage

log = logging.getLogger(__name__)

CATALOG_FILE = "catalog.json"
HISTORY_DIR = "catalog-history"
SCHEMA = 2
INDEX_FILE = "index.json"
COUNTS_FILE = "target_counts.pt"
STATE_FILE = "build_state.json"
BUILD_CONFIG_FILE = "build_config.yaml"
MANIFEST_FILE = "stream_manifest.json"


def empty() -> dict:
    return {"schema": SCHEMA, "config": None, "dataset": None, "builds": {}, "chunks": {}}


def loads(data: Optional[bytes]) -> dict:
    """Parse a catalog.json, upgraded to the current schema; None (no file) is an empty catalog."""
    if not data:
        return empty()
    catalog = json.loads(data)
    if catalog.get("schema", 1) == 1:
        for entry in catalog["chunks"].values():
            part = entry.pop("part", None)
            entry["group"] = None if part is None else str(part)
            entry["build"] = None
        catalog = {**empty(), "config": catalog.get("config"), "chunks": catalog["chunks"]}
    return catalog


def dumps(catalog: dict) -> bytes:
    return json.dumps(catalog, separators=(",", ":"), sort_keys=True).encode()


def save(catalog: dict, split: str, replaced: Optional[bytes], write: Callable[[str, bytes], None]) -> None:
    """
    Commit the final catalog of an operation (a build part, a sync, a remove, init): write <split>/catalog.json and
    keep the catalog the operation replaced in the history if the content changed. Checkpoints within an operation
    write catalog.json directly: an intermediate catalog never goes into the history.
    :param replaced: The catalog.json as it was when the operation started (None if there was none)
    :param write: Writes a file of the stream by its relative path
    """
    data = dumps(catalog)
    if replaced is not None and replaced != data:
        write(posixpath.join(split, HISTORY_DIR, f"{hashlib.sha256(replaced).hexdigest()}.json"), replaced)
    write(posixpath.join(split, CATALOG_FILE), data)


def save_at(catalog: dict, stream: str, split: str) -> None:
    """save() of an operation that reads and writes the catalog at once, in a local path or s3:// URL."""
    path = storage.join(stream, split, CATALOG_FILE)
    replaced = storage.read_bytes(path) if storage.exists(path) else None
    save(catalog, split, replaced, lambda rel, data: storage.write_bytes(data, storage.join(stream, rel)))


def build_id(build: dict) -> str:
    key = [build["commit"], build["build_config_sha256"], build["sources"], build["built_at"]]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def fingerprint(chunks: Iterable[tuple[str, str]]) -> str:
    """The fingerprint of a set of chunks given as (filename, sha256)."""
    lines = "\n".join(f"{name} {sha256}" for name, sha256 in sorted(chunks))
    return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def chunk_list(entries: dict[str, dict]) -> list[list[str]]:
    """[[filename, sha256], ...] of catalog entries, sorted: what a run records of the chunks it reads."""
    return [[name, entries[name]["sha256"]] for name in sorted(entries)]


def add_chunks(
    catalog: dict,
    index: bytes,
    counts: Optional[dict],
    groups: Sequence[Optional[str]],
    sha256: Callable[[str], str],
    build: Optional[str] = None,
    workers: int = 8,
) -> list[str]:
    """
    Add an entry for every chunk of the index that the catalog does not hold yet.
    :param counts: The content of the target_counts.pt that belongs to the index; None: entries without tokens/counts
    :param groups: The group of every chunk of the index, in index order
    :param sha256: The sha256 of a chunk by its filename
    :param build: The id of the build (an entry of catalog["builds"]) that wrote the new chunks
    :return: The filenames of the added chunks
    """
    parsed = json.loads(index)
    catalog["config"] = parsed["config"]
    new = [chunk["filename"] for chunk in parsed["chunks"] if chunk["filename"] not in catalog["chunks"]]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = dict(zip(new, pool.map(sha256, new)))
    offset = 0
    for seq, (chunk, group) in enumerate(zip(parsed["chunks"], groups, strict=True)):
        name, n = chunk["filename"], chunk["chunk_size"]
        if name in hashes:
            entry = {
                "sha256": hashes[name],
                "bytes": chunk["chunk_bytes"],
                "items": n,
                "dim": chunk["dim"],
                "group": group,
                "seq": seq,
                "build": build,
            }
            if counts is not None:
                entry["tokens"] = counts["sample_tokens"][offset : offset + n]
                entry["counts"] = counts["counts"][offset : offset + n].tolist()
            catalog["chunks"][name] = entry
        offset += n
    return new


def group_order(group: Optional[str]) -> int:
    match = re.match(r"\d+", group) if group is not None else None
    return int(match.group()) if match else 0


def ordered(entries: dict[str, dict]) -> list[tuple[str, dict]]:
    """The chunks in build order, as a regenerated index lists them."""
    return sorted(entries.items(), key=lambda item: (group_order(item[1]["group"]), item[1]["seq"]))


def regenerate(catalog: dict) -> tuple[bytes, Optional[bytes]]:
    """The index.json and target_counts.pt (None unless every chunk has tokens and counts) of the catalog's chunks."""
    chunks = ordered(catalog["chunks"])
    # litdata names its cache of a remote dataset after updated_at: it has to change whenever the chunks do
    content = hashlib.sha256("".join(entry["sha256"] for _, entry in chunks).encode()).hexdigest()
    index = {
        "chunks": [
            {"chunk_bytes": e["bytes"], "chunk_size": e["items"], "dim": e["dim"], "filename": name}
            for name, e in chunks
        ],
        "config": catalog["config"],
        "updated_at": content[:16],
    }
    index_bytes = json.dumps(index, sort_keys=True).encode()
    if not all("tokens" in e and "counts" in e for _, e in chunks):
        return index_bytes, None
    counts = {
        "fingerprint": hashlib.sha1(index_bytes).hexdigest(),  # as point_frustums.dataloaders.sampling._fingerprint
        "counts": torch.tensor([c for _, e in chunks for c in e["counts"]], dtype=torch.int64),
        "sample_tokens": [token for _, e in chunks for token in e["tokens"]],
    }
    buffer = io.BytesIO()
    torch.save(counts, buffer)
    return index_bytes, buffer.getvalue()


def select(entries: dict[str, dict], selection: Optional[dict], split: str = "") -> dict[str, dict]:
    """
    The entries a selection names (all without one):
        {"fraction": 0.25, "seed": 0}: a share of the chunks, stratified over the groups and rounded to whole chunks
            (largest remainder; at least one chunk), drawn with the seed
        {"groups": ["1-5"], "chunks": ["chunk-0-0.bin"]}: the chunks of these groups and these chunks (either optional)
    """
    if not selection:
        return dict(entries)
    if "fraction" in selection:
        fraction = float(selection["fraction"])
        if not 0 < fraction <= 1:
            raise ValueError(f"selection of {split}: fraction {fraction} is not in (0, 1]")
        by_group: dict[str, list[str]] = {}
        for name, entry in sorted(entries.items()):
            by_group.setdefault(str(entry["group"]), []).append(name)
        total = max(1, round(fraction * len(entries)))
        shares = {group: fraction * len(names) for group, names in by_group.items()}
        n = {group: int(share) for group, share in shares.items()}
        by_remainder = sorted(shares, key=lambda group: (n[group] - shares[group], group))
        for group in by_remainder[: max(0, total - sum(n.values()))]:
            n[group] += 1
        rng = random.Random(selection.get("seed", 0))
        names = [name for group in sorted(by_group) for name in rng.sample(by_group[group], n[group])]
        return {name: entries[name] for name in names}
    groups, chunks = set(selection.get("groups") or ()), set(selection.get("chunks") or ())
    known = {str(entry["group"]) for entry in entries.values()}
    if unknown := sorted(groups - known) + sorted(chunks - set(entries)):
        raise ValueError(
            f"selection of {split}: {', '.join(unknown)} not in the catalog (groups: {', '.join(sorted(known))}); "
            "sync the chunks to this copy first or fix the selection"
        )
    return {name: e for name, e in entries.items() if name in chunks or str(e["group"]) in groups}


def read_selection(stream: str, split: str, selection: Optional[dict] = None) -> Optional[dict[str, dict]]:
    """The entries of the chunks a selection names in the catalog of a split of a stream; None without catalog."""
    path = storage.join(stream, split, CATALOG_FILE)
    if not storage.exists(path):
        if selection:
            raise ValueError(
                f"{split} of {stream} has no {CATALOG_FILE} to select from; write it with "
                f"python -m point_frustums.utils.catalog init --stream {stream}"
            )
        return None
    return select(loads(storage.read_bytes(path))["chunks"], selection, split)


def labels_from_state(state: dict, split: str, n_chunks: int) -> list[str]:
    """The group of every chunk of a split by the build_state.json of a stream built before catalogs."""
    if entries := state.get("parts"):
        labels = [key for key, entry in entries.items() for _ in range((entry.get(split) or {}).get("chunks", 0))]
        if len(labels) != n_chunks:
            raise ValueError(
                f"The parts of {STATE_FILE} account for {len(labels)} {split} chunks, the index has {n_chunks}; "
                "pass the label with --part"
            )
        return labels
    if not state.get("parts_done"):
        raise ValueError(f"No parts_done in {STATE_FILE}; pass the label with --part")
    # build_streaming imports this module through stream_sync
    from point_frustums.dataloaders.build_streaming import format_parts  # pylint: disable=import-outside-toplevel

    return [format_parts(state["parts_done"])] * n_chunks


def dataset_of(build_config: Optional[bytes]) -> Optional[dict]:
    """The dataset entry of a catalog from the build_config.yaml of its stream: the id and the terms of its family."""
    # The terms live in the dataset code, which pulls the dataset's dependencies: imported only here
    from point_frustums.dataloaders.nuscenes import NUSCENES_TERMS  # pylint: disable=import-outside-toplevel

    dataset = (yaml.safe_load(build_config or b"") or {}).get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("name") or not dataset.get("version"):
        return None
    family = dataset["name"].lower()
    terms = {"nuscenes": NUSCENES_TERMS}.get(family)
    return {"id": f"{family}/{dataset['version']}", "terms": terms} if terms is not None else None


def init(stream: str, group: Optional[str] = None, client: Any = None) -> dict[str, int]:
    """
    Write the catalogs of the splits of a stream that have none (see the module docstring), and set the dataset of the
    catalogs that have none (e.g. upgraded from schema 1) from build_config.yaml; nothing else of them changes.
    :return: The number of chunks cataloged per split
    """
    remote = storage.is_remote(stream)
    client = client or (storage.s3_client() if remote else None)
    listing = storage.list_files(stream, client) if remote or storage.exists(stream) else {}
    splits = sorted(rel.rpartition("/")[0] for rel in listing if rel.endswith(f"/{INDEX_FILE}"))
    if not splits:
        raise ValueError(f"No <split>/{INDEX_FILE} below {stream}")
    state = json.loads(storage.read_bytes(storage.join(stream, STATE_FILE))) if STATE_FILE in listing else {}
    manifest = json.loads(storage.read_bytes(storage.join(stream, MANIFEST_FILE))) if MANIFEST_FILE in listing else {}
    recorded = (manifest.get("files") or {}) if remote else {}
    config = storage.join(stream, BUILD_CONFIG_FILE)
    dataset = dataset_of(storage.read_bytes(config)) if BUILD_CONFIG_FILE in listing else None
    if dataset is None:
        log.warning("No dataset with known terms in %s; the catalogs name no dataset", config)

    def sha256(rel: str) -> str:
        if rel in recorded and recorded[rel].get("size") == listing.get(rel):
            return recorded[rel]["sha256"]
        return storage.sha256(storage.join(stream, rel), client)

    done = {}
    for split in splits:
        if f"{split}/{CATALOG_FILE}" in listing:
            existing = loads(storage.read_bytes(storage.join(stream, split, CATALOG_FILE)))
            if existing["dataset"] is None and dataset is not None:
                existing["dataset"] = dataset
                save_at(existing, stream, split)
                log.info("%s/%s: set the dataset %s and its terms", split, CATALOG_FILE, dataset["id"])
            else:
                log.info("%s/%s exists, skipping", split, CATALOG_FILE)
            continue
        index = storage.read_bytes(storage.join(stream, split, INDEX_FILE))
        counts = torch.load(io.BytesIO(storage.read_bytes(storage.join(stream, split, COUNTS_FILE))), weights_only=True)
        if counts["fingerprint"] != hashlib.sha1(index).hexdigest():
            raise ValueError(f"{split}/{COUNTS_FILE} does not belong to {split}/{INDEX_FILE} of {stream}")
        n_chunks = len(json.loads(index)["chunks"])
        labels = [group] * n_chunks if group is not None else labels_from_state(state, split, n_chunks)
        catalog = {**empty(), "dataset": dataset}
        add_chunks(catalog, index, counts, labels, lambda name, split=split: sha256(f"{split}/{name}"))
        save_at(catalog, stream, split)
        done[split] = n_chunks
        log.info("%s: cataloged %d chunks", split, n_chunks)
    return done


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init", help="Write the catalogs of a stream built before catalogs")
    init_parser.add_argument("--stream", required=True, help="Local directory or s3:// URL of the stream")
    init_parser.add_argument("--part", default=None, help="The group of all chunks, e.g. 6 or 1-5")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    init(args.stream, args.part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
