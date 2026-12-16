"""
The datasets a run trains on, recorded by the ExpmgrCallback at train start as store meta `datasets`:

    [{"id": "nuscenes/v1.0-trainval", "stream": "lidar", "uri": "/abs/stream", "splits": {"train": "sha256:<chunks>"},
      "chunks": {"train": [["chunk-0-0.bin", "<sha256>"], ...]}, "weight": 1.0}]

Found without project code: every string of the resolved config's `data` block (the LightningCLI datamodule) that names
a local directory holding litdata splits (`<dir>/<split>/index.json`) is a stream. A split with a chunk catalog
(`<split>/catalog.json`, {"chunks": {filename: {"sha256": ...}}}) records the chunks it reads and their fingerprint,
"sha256:" + the sha256 over the sorted lines "<filename> <sha256>" (equal for every copy holding the same chunks); a
split without one the sha1 of its index.json. Both are the fingerprints of the dataset descriptors (`expmgr.dataset/1`).
A data module that reads only some chunks of a split (a selection) names them by `selected` (the ExpmgrCallback passes
the data module's `selected_chunks()`, if it has one); the other splits are read whole. The id and the stream come from the descriptor
`<dir>/dataset.json` if one names the directory, else they are null and the server resolves them by fingerprint. A
remote stream (`s3://...`) is not read here. Several streams share the weight equally (the project's mix is not
declared yet).
"""

import hashlib
import json
import os
from typing import Any, Iterator

import yaml

DESCRIPTOR_SCHEMA = "expmgr.dataset/1"
DESCRIPTOR_FILE = "dataset.json"
INDEX_FILE = "index.json"
CATALOG_FILE = "catalog.json"


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def chunk_fingerprint(chunks: list[list[str]]) -> str:
    """The fingerprint of chunks given as [filename, sha256] (as point_frustums.utils.catalog.fingerprint)"""
    lines = "\n".join(f"{name} {sha256}" for name, sha256 in sorted(chunks))
    return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def split_fingerprints(root: str, selected: dict[str, list] | None = None) -> tuple[dict[str, str], dict[str, list]]:
    """
    The fingerprints of the litdata splits directly below root and the chunks of the cataloged ones

    :param selected: the chunks read of the splits that are not read whole
    :return: {split: fingerprint}, {split: [[filename, sha256], ...]}
    """
    splits, chunks = {}, {}
    for name in sorted(os.listdir(root)):
        index, cat = os.path.join(root, name, INDEX_FILE), os.path.join(root, name, CATALOG_FILE)
        if not os.path.isfile(index):
            continue
        if selected and name in selected:
            chunks[name] = sorted([list(chunk) for chunk in selected[name]])
        elif os.path.isfile(cat):
            with open(cat, "rb") as fp:
                chunks[name] = sorted([n, e["sha256"]] for n, e in json.load(fp)["chunks"].items())
        if name in chunks:
            splits[name] = chunk_fingerprint(chunks[name])
        else:
            with open(index, "rb") as fp:
                splits[name] = f"sha1:{hashlib.sha1(fp.read()).hexdigest()}"
    return splits, chunks


def identify(root: str) -> tuple[str | None, str | None]:
    """(dataset id, stream id) of the descriptor in root that names root as a location, else (None, None)"""
    try:
        with open(os.path.join(root, DESCRIPTOR_FILE), encoding="utf-8") as fp:
            descriptor = json.load(fp)
    except (OSError, ValueError):
        return None, None
    if not isinstance(descriptor, dict) or descriptor.get("schema") != DESCRIPTOR_SCHEMA:
        return None, None
    for stream in descriptor.get("streams") or []:
        for location in stream.get("locations") or []:
            uri = location.get("uri")
            if isinstance(uri, str) and not uri.startswith("s3://") and os.path.realpath(uri) == os.path.realpath(root):
                return descriptor.get("id"), stream.get("id")
    return None, None


def datasets_record(
    config_text: str | None, cwd: str | None = None, selected: dict[str, dict[str, list]] | None = None
) -> list[dict]:
    """
    The record of the streams the config's data block names (empty if none)

    :param config_text: the resolved config (YAML), e.g. the store meta `config` the launcher writes
    :param cwd: what relative paths are relative to, default the working directory (as for the datamodule)
    :param selected: {stream directory: {split: [[filename, sha256], ...]}} of the splits read through a selection
    """
    config = yaml.safe_load(config_text) if config_text else None
    data = config.get("data") if isinstance(config, dict) else None
    roots: list[str] = []
    for value in _strings(data):
        if "://" in value or not value.strip():
            continue
        path = os.path.abspath(os.path.join(cwd or os.getcwd(), os.path.expanduser(value)))
        if path not in roots and os.path.isdir(path) and split_fingerprints(path)[0]:
            roots.append(path)
    by_path = {os.path.realpath(uri): chunks for uri, chunks in (selected or {}).items() if "://" not in uri}
    record = []
    for root in roots:
        dataset, stream = identify(root)
        splits, chunks = split_fingerprints(root, by_path.get(os.path.realpath(root)))
        entry = {"id": dataset, "stream": stream, "uri": root, "splits": splits, "weight": 1.0 / len(roots)}
        if chunks:
            entry["chunks"] = chunks
        record.append(entry)
    return record
