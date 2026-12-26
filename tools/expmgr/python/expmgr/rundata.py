"""
The datasets a run trains on, recorded at train start as store meta `datasets`:

    [{"id": "family/version", "stream": "lidar", "uri": "/abs/stream", "splits": {"train": "sha256:<chunks>"},
      "weight": 1.0, "chunks": {"train": [["chunk-0-0.bin", "<sha256>"], ...]}}]

`record_datasets` writes the record from what the training declares, in any loop that has a MetricsStore (no framework is
imported here); `files_fingerprint` makes the fingerprint of a split that is a list of files. The ExpmgrCallback records
what the data module declares (`recorded_datasets()`), else what `litdata_datasets` finds.

litdata_datasets needs no project code: every string of the resolved config's `data` block (the LightningCLI datamodule)
that names a local directory holding litdata splits (`<dir>/<split>/index.json`) is a stream. A split with a chunk catalog
(`<split>/catalog.json`, {"chunks": {filename: {"sha256": ...}}}) records the chunks it reads and their fingerprint,
"sha256:" + the sha256 over the sorted lines "<filename> <sha256>" (equal for every copy holding the same chunks); a
split without one the sha1 of its index.json. Both are the fingerprints of the dataset descriptors (`expmgr.dataset/1`).
A data module that reads only some chunks of a split (a selection) names them by `selected` (the ExpmgrCallback passes
the data module's `selected_chunks()`, if it has one); the other splits are read whole. The id and the stream come from the descriptor
`<dir>/dataset.json` if one names the directory, else they are null and the server resolves them by fingerprint. A
remote stream (`s3://...`) is not read here. Several streams share the weight equally (a project with another mix declares
its datasets).
"""

import hashlib
import json
import os
import re
from numbers import Real
from pathlib import PurePath
from typing import Any, Iterable, Iterator

from .store import MetricsStore

DESCRIPTOR_SCHEMA = "expmgr.dataset/1"
DESCRIPTOR_FILE = "dataset.json"
INDEX_FILE = "index.json"
CATALOG_FILE = "catalog.json"
KEYS = ("id", "stream", "uri", "splits", "weight", "chunks")


def record_datasets(store: MetricsStore, datasets: list[dict], step: int | None = None, epoch: int | None = None):
    """
    Record the datasets a run trains on. The first record of a run stays; if a resume continues on other data, the event
    `datasets_changed` holds the new record. An empty list records nothing.

    :param datasets: one entry per dataset: `id` ("<family>/<version>", that of its descriptor if there is one) or `uri`
        (where it is read from), or both; `splits`, {split: fingerprint} with a fingerprint "<algorithm>:<digest>" (see
        `files_fingerprint`); optionally `stream` (the part of the dataset, e.g. a sensor), `weight` (the share of the
        training samples drawn from it: for all entries or for none, default equal shares) and `chunks`,
        {split: [[filename, sha256], ...]}
    :param step: the step and epoch of the event
    :raise ValueError: for an entry that cannot be recorded
    """
    record = [_entry(i, given, len(datasets)) for i, given in enumerate(datasets)]
    if len({given.get("weight") is None for given in datasets}) > 1:
        raise ValueError("datasets: some entries have a weight and some have none, give every entry its share or none")
    if not record:
        return
    record = json.loads(json.dumps(record))  # as it is read back: a tuple is no change
    before = store.get_meta("datasets")
    if before is None:
        store.set_meta("datasets", record)
    elif before != record:
        store.add_event("datasets_changed", step, epoch, {"datasets": record})


def _entry(i: int, given: Any, n: int) -> dict:
    """The entry i of n of the record: checked, with every key but `chunks`"""

    def check(ok: Any, message: str):
        if not ok:
            raise ValueError(f"datasets[{i}]: {message}")

    check(isinstance(given, dict), f"an entry is a dict with the keys {', '.join(KEYS)}, not {given!r}")
    unknown = sorted(str(key) for key in given.keys() - set(KEYS))
    check(not unknown, f"unknown key {', '.join(unknown)} (an entry has {', '.join(KEYS)})")
    for key in ("id", "stream", "uri"):
        value = given.get(key)
        check(value is None or (isinstance(value, str) and value), f"{key} is a non-empty string, not {value!r}")
    check(given.get("id") or given.get("uri"), "an entry names its dataset by an id or a uri, it has neither")
    splits, weight, chunks = given.get("splits"), given.get("weight"), given.get("chunks")
    check(
        isinstance(splits, dict) and splits and all(re.fullmatch(r"\w+:\S+", str(f)) for f in splits.values()),
        f'splits is {{split: fingerprint}} with fingerprints like "sha256:<hex>", not {splits!r}',
    )
    check(
        weight is None or (isinstance(weight, Real) and not isinstance(weight, bool) and 0 < weight < float("inf")),
        f"weight is a number above 0, not {weight!r}",
    )
    check(
        not chunks or (isinstance(chunks, dict) and chunks.keys() <= splits.keys()),
        "chunks is {split: [[filename, sha256], ...]} for splits that have a fingerprint",
    )
    entry = {"id": given.get("id"), "stream": given.get("stream"), "uri": given.get("uri"), "splits": splits,
             "weight": 1.0 / n if weight is None else float(weight)}  # fmt: skip
    if chunks:
        entry["chunks"] = chunks
    return entry


def files_fingerprint(root: str, files: Iterable[str]) -> str:
    """
    The fingerprint of a split that is a list of files: "sha256:" + the sha256 over the sorted lines
    "<path below root, with /> <sha256 of the content>". The order of the files, repeated ones and the place of root do
    not matter: two copies of a dataset have the same fingerprint.

    Every byte of the files is read, at every start and resume. Of a dataset with thousands of large files pass only the
    small ones that define the split: the list of its samples, their annotations and calibrations, not the sensor files
    (a change in one of those then goes unnoticed).

    :param root: the directory of the dataset
    :param files: relative to root, or absolute below it
    """
    hashes = {}
    for file in files:
        path = os.path.join(root, file)
        name = PurePath(os.path.relpath(path, root)).as_posix()
        if name == ".." or name.startswith("../"):
            raise ValueError(f"files_fingerprint: {file} is not below the dataset's root {root}")
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as fp:
                while block := fp.read(1 << 20):
                    digest.update(block)
        except FileNotFoundError:
            raise FileNotFoundError(f"files_fingerprint: {name} is missing below the dataset's root {root}") from None
        hashes[name] = digest.hexdigest()
    if not hashes:
        raise ValueError(f"files_fingerprint: no files given for the dataset at {root}")
    return chunk_fingerprint(list(hashes.items()))


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def chunk_fingerprint(chunks: Iterable[Iterable[str]]) -> str:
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


def litdata_datasets(
    config_text: str | None, cwd: str | None = None, selected: dict[str, dict[str, list]] | None = None
) -> list[dict]:
    """
    The litdata streams the config's data block names, as entries of `record_datasets` (empty if none)

    :param config_text: the resolved config (YAML), e.g. the store meta `config` the launcher writes
    :param cwd: what relative paths are relative to, default the working directory (as for the datamodule)
    :param selected: {stream directory: {split: [[filename, sha256], ...]}} of the splits read through a selection
    """
    import yaml  # pylint: disable=import-outside-toplevel  # a loop that declares its datasets needs no PyYAML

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
    entries = []
    for root in roots:
        dataset, stream = identify(root)
        splits, chunks = split_fingerprints(root, by_path.get(os.path.realpath(root)))
        entries.append({"id": dataset, "stream": stream, "uri": root, "splits": splits, "chunks": chunks})
    return entries
