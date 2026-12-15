"""
The catalog of a split of a litdata stream, <split>/catalog.json: one entry per chunk that the copy holds, with what is
needed to compare copies by content and to regenerate the index.json and target_counts.pt of any subset of the chunks
(map/decisions/2026-12-15-streams-as-chunk-sets.md):

    {"schema": 1, "config": <"config" of the litdata index.json>,
     "chunks": {"chunk-0-0.bin": {"sha256": "...", "bytes": 60942777, "items": 15, "dim": null, "part": "1-5",
                                  "seq": 0, "tokens": [...], "counts": [[...], ...]}, ...}}

"part" is the nuScenes trainval part the chunk was built from: an int, a group label such as "1-5" where only the
group is known, or null for a build without parts (e.g. v1.0-mini). "seq" is the position of the chunk in the
index.json it was built into; a regenerated index orders the chunks by (first part of the label, seq), the build order.
"tokens" and "counts" are the sample token and the targets per class of every item of the chunk.

An entry is written only after its chunk is complete, so a catalog read at any time names complete chunks only. Every
copy holds its catalogs; build_state.json stays the bookkeeping of the copy that is built.

A stream built before catalogs is converted once (hashes every chunk; an s3:// stream reuses the sha256 that its
stream_manifest.json records for an object of the same size):

    AWS_PROFILE=<profile> python -m point_frustums.utils.catalog init --stream <dir or s3://...> [--part LABEL]

Without --part, the labels come from build_state.json: its "parts" entries (chunks per split, in build order), else
the range of "parts_done" (e.g. "1-5") for all chunks.
"""

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import logging
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch

from point_frustums.utils import storage

log = logging.getLogger(__name__)

CATALOG_FILE = "catalog.json"
SCHEMA = 1
INDEX_FILE = "index.json"
COUNTS_FILE = "target_counts.pt"
STATE_FILE = "build_state.json"
MANIFEST_FILE = "stream_manifest.json"

Part = Optional[int | str]


def loads(data: Optional[bytes]) -> dict:
    """Parse a catalog.json; None (no file) is an empty catalog."""
    return json.loads(data) if data else {"schema": SCHEMA, "config": None, "chunks": {}}


def dumps(catalog: dict) -> bytes:
    return json.dumps(catalog, separators=(",", ":"), sort_keys=True).encode()


def parse_label(label: str) -> Part:
    return int(label) if label.isdigit() else label


def add_chunks(
    catalog: dict, index: bytes, counts: dict, parts: Sequence[Part], sha256: Callable[[str], str], workers: int = 8
) -> list[str]:
    """
    Add an entry for every chunk of the index that the catalog does not hold yet.
    :param counts: The content of the target_counts.pt that belongs to the index
    :param parts: The part label of every chunk of the index, in index order
    :param sha256: The sha256 of a chunk by its filename
    :return: The filenames of the added chunks
    """
    parsed = json.loads(index)
    catalog["config"] = parsed["config"]
    new = [chunk["filename"] for chunk in parsed["chunks"] if chunk["filename"] not in catalog["chunks"]]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = dict(zip(new, pool.map(sha256, new)))
    offset = 0
    for seq, (chunk, part) in enumerate(zip(parsed["chunks"], parts, strict=True)):
        name, n = chunk["filename"], chunk["chunk_size"]
        if name in hashes:
            catalog["chunks"][name] = {
                "sha256": hashes[name],
                "bytes": chunk["chunk_bytes"],
                "items": n,
                "dim": chunk["dim"],
                "part": part,
                "seq": seq,
                "tokens": counts["sample_tokens"][offset : offset + n],
                "counts": counts["counts"][offset : offset + n].tolist(),
            }
        offset += n
    return new


def part_order(part: Part) -> int:
    match = re.match(r"\d+", str(part)) if part is not None else None
    return int(match.group()) if match else 0


def regenerate(catalog: dict) -> tuple[bytes, bytes]:
    """The index.json and target_counts.pt of the chunks of the catalog, in build order."""
    chunks = sorted(catalog["chunks"].items(), key=lambda item: (part_order(item[1]["part"]), item[1]["seq"]))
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
    counts = {
        "fingerprint": hashlib.sha1(index_bytes).hexdigest(),  # as point_frustums.dataloaders.sampling._fingerprint
        "counts": torch.tensor([c for _, e in chunks for c in e["counts"]], dtype=torch.int64),
        "sample_tokens": [token for _, e in chunks for token in e["tokens"]],
    }
    buffer = io.BytesIO()
    torch.save(counts, buffer)
    return index_bytes, buffer.getvalue()


def labels_from_state(state: dict, split: str, n_chunks: int) -> list[Part]:
    """The part label of every chunk of a split by the build_state.json of a stream built before catalogs."""
    if entries := state.get("parts"):
        labels = [
            parse_label(key) for key, entry in entries.items() for _ in range((entry.get(split) or {}).get("chunks", 0))
        ]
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

    return [parse_label(format_parts(state["parts_done"]))] * n_chunks


def init(stream: str, part: Part = None, client: Any = None) -> dict[str, int]:
    """
    Write the catalogs of the splits of a stream that have none (see the module docstring).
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

    def sha256(rel: str) -> str:
        if rel in recorded and recorded[rel].get("size") == listing.get(rel):
            return recorded[rel]["sha256"]
        return storage.sha256(storage.join(stream, rel), client)

    done = {}
    for split in splits:
        if f"{split}/{CATALOG_FILE}" in listing:
            log.info("%s/%s exists, skipping", split, CATALOG_FILE)
            continue
        index = storage.read_bytes(storage.join(stream, split, INDEX_FILE))
        counts = torch.load(io.BytesIO(storage.read_bytes(storage.join(stream, split, COUNTS_FILE))), weights_only=True)
        if counts["fingerprint"] != hashlib.sha1(index).hexdigest():
            raise ValueError(f"{split}/{COUNTS_FILE} does not belong to {split}/{INDEX_FILE} of {stream}")
        n_chunks = len(json.loads(index)["chunks"])
        labels = [part] * n_chunks if part is not None else labels_from_state(state, split, n_chunks)
        catalog = loads(None)
        add_chunks(catalog, index, counts, labels, lambda name, split=split: sha256(f"{split}/{name}"))
        storage.write_bytes(dumps(catalog), storage.join(stream, split, CATALOG_FILE))
        done[split] = n_chunks
        log.info("%s: cataloged %d chunks", split, n_chunks)
    return done


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init", help="Write the catalogs of a stream built before catalogs")
    init_parser.add_argument("--stream", required=True, help="Local directory or s3:// URL of the stream")
    init_parser.add_argument("--part", default=None, help="The part label of all chunks, e.g. 6 or 1-5")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    init(args.stream, parse_label(args.part) if args.part else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
