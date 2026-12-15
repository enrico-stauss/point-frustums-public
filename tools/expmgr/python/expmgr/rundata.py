"""
The datasets a run trains on, recorded by the ExpmgrCallback at train start as store meta `datasets`:

    [{"id": "nuscenes/v1.0-trainval", "stream": "lidar", "uri": "/abs/stream", "splits": {"train": "sha1:<index.json>"},
      "weight": 1.0}]

Found without project code: every string of the resolved config's `data` block (the LightningCLI datamodule) that names
a local directory holding litdata splits (`<dir>/<split>/index.json`) is a stream; a split's fingerprint is the sha1 of
its index.json, as in the dataset descriptors (`expmgr.dataset/1`). The id and the stream come from the descriptor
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


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def split_fingerprints(root: str) -> dict[str, str]:
    """{split: "sha1:<sha1 of its index.json>"} of the litdata splits directly below root"""
    splits = {}
    for name in sorted(os.listdir(root)):
        index = os.path.join(root, name, INDEX_FILE)
        if os.path.isfile(index):
            with open(index, "rb") as fp:
                splits[name] = f"sha1:{hashlib.sha1(fp.read()).hexdigest()}"
    return splits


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


def datasets_record(config_text: str | None, cwd: str | None = None) -> list[dict]:
    """
    The record of the streams the config's data block names (empty if none)

    :param config_text: the resolved config (YAML), e.g. the store meta `config` the launcher writes
    :param cwd: what relative paths are relative to, default the working directory (as for the datamodule)
    """
    config = yaml.safe_load(config_text) if config_text else None
    data = config.get("data") if isinstance(config, dict) else None
    roots: list[str] = []
    for value in _strings(data):
        if "://" in value or not value.strip():
            continue
        path = os.path.abspath(os.path.join(cwd or os.getcwd(), os.path.expanduser(value)))
        if path not in roots and os.path.isdir(path) and split_fingerprints(path):
            roots.append(path)
    record = []
    for root in roots:
        dataset, stream = identify(root)
        record.append({"id": dataset, "stream": stream, "uri": root, "splits": split_fingerprints(root),
                       "weight": 1.0 / len(roots)})  # fmt: skip
    return record
