import hashlib
import json
import os
import shutil

import pytest
import torch
from litdata import StreamingDataset
from litdata.streaming.writer import BinaryWriter

from point_frustums.utils import catalog, storage

# Per split the group of every chunk (two items each); one train item is larger than the multipart part size
PARTS = {"train": ["1", "1", "2", "2"], "val": ["1", "2"]}


def write_split(split_dir, n_items: int, seed: int = 0, big: bool = False):
    """A litdata split with two items per chunk and its target_counts.pt (item i has i % 3 + 1 cars)."""
    split = os.path.basename(split_dir)
    generator = torch.Generator().manual_seed(seed)
    writer = BinaryWriter(str(split_dir), chunk_size=2)
    for i in range(n_items):
        size = 17 * 2**20 if big and i == 0 else 1000
        payload = torch.randint(0, 256, (size,), generator=generator, dtype=torch.uint8).numpy().tobytes()
        writer[i] = {"token": f"{split}-{i}", "payload": payload}
    writer.done()
    writer.merge()
    index = (split_dir / "index.json").read_bytes()
    counts = torch.zeros((n_items, 3), dtype=torch.int64)
    counts[:, 0] = torch.arange(n_items) % 3 + 1
    content = {
        "fingerprint": hashlib.sha1(index).hexdigest(),
        "counts": counts,
        "sample_tokens": [f"{split}-{i}" for i in range(n_items)],
    }
    torch.save(content, split_dir / "target_counts.pt")


def write_catalog(split_dir, parts, build=None):
    index = (split_dir / "index.json").read_bytes()
    counts = torch.load(split_dir / "target_counts.pt", weights_only=True)
    entries = catalog.loads(None)
    sha256 = lambda name: storage.sha256_file(str(split_dir / name))  # noqa: E731
    catalog.add_chunks(entries, index, counts, parts, sha256, build=build)
    (split_dir / catalog.CATALOG_FILE).write_bytes(catalog.dumps(entries))
    return entries


def make_stream(root, seed: int = 0, cataloged: bool = True, big: bool = True):
    """A stream built from parts 1 and 2, with the bookkeeping of the copy that built it."""
    for split, parts in PARTS.items():
        write_split(root / split, 2 * len(parts), seed=seed + len(split), big=big and split == "train")
        if cataloged:
            write_catalog(root / split, parts)
    (root / "build_config.yaml").write_text("dataset: mini\n")
    (root / "build_state.json").write_text(json.dumps({"parts_done": [1, 2]}))
    (root / "dataset.json").write_text("{}")
    return root


def test_catalog_round_trip_and_entries(tmp_path):
    """Ensure that a catalog holds per chunk its hash, size, group, position, build and its items' tokens and counts."""
    split_dir = tmp_path / "val"
    write_split(split_dir, 3)
    entries = write_catalog(split_dir, ["1", "1-5"], build="b1")
    assert catalog.loads((split_dir / catalog.CATALOG_FILE).read_bytes()) == entries
    first, second = entries["chunks"]["chunk-0-0.bin"], entries["chunks"]["chunk-0-1.bin"]
    assert first["sha256"] == storage.sha256_file(str(split_dir / "chunk-0-0.bin"))
    assert first["bytes"] == (split_dir / "chunk-0-0.bin").stat().st_size and first["items"] == 2
    assert (first["group"], first["seq"], second["group"], second["seq"]) == ("1", 0, "1-5", 1)
    assert first["build"] == "b1" and entries["schema"] == 2
    assert second["tokens"] == ["val-2"] and second["counts"] == [[3, 0, 0]]
    assert entries["config"] == json.loads((split_dir / "index.json").read_bytes())["config"]
    # Adding the same index again adds nothing
    assert catalog.add_chunks(entries, (split_dir / "index.json").read_bytes(), {}, ["1", "1"], lambda name: "") == []


def test_regenerated_subset_loads_with_litdata(tmp_path):
    """Ensure that the index and target counts regenerated for a subset of the chunks match its items in litdata."""
    stream = make_stream(tmp_path / "stream", big=False)
    entries = json.loads((stream / "train" / catalog.CATALOG_FILE).read_bytes())
    copy = tmp_path / "copy"
    copy.mkdir()
    entries["chunks"] = {name: e for name, e in entries["chunks"].items() if e["group"] == "2"}
    for name in entries["chunks"]:
        shutil.copy(stream / "train" / name, copy / name)
    index, counts = catalog.regenerate(entries)
    (copy / "index.json").write_bytes(index)
    (copy / "target_counts.pt").write_bytes(counts)
    content = torch.load(copy / "target_counts.pt", weights_only=True)
    assert content["fingerprint"] == hashlib.sha1(index).hexdigest()
    items = StreamingDataset(input_dir=str(copy))
    tokens = [items[i]["token"] for i in range(len(items))]
    assert tokens == content["sample_tokens"] == [f"train-{i}" for i in (4, 5, 6, 7)]
    assert content["counts"][:, 0].tolist() == [i % 3 + 1 for i in (4, 5, 6, 7)]


def test_regenerated_order_is_build_order():
    """Ensure that a regenerated index orders the chunks by part and then by their position when built."""
    entry = {"sha256": "0", "bytes": 1, "items": 1, "dim": None, "tokens": ["t"], "counts": [[1]]}
    entries = {
        "config": {},
        "chunks": {
            "c": {**entry, "group": "7", "seq": 0},
            "b": {**entry, "group": "6", "seq": 12},
            "a": {**entry, "group": "1-5", "seq": 11},
            "d": {**entry, "group": "1-5", "seq": 3},
        },
    }
    index, _ = catalog.regenerate(entries)
    assert [chunk["filename"] for chunk in json.loads(index)["chunks"]] == ["d", "a", "b", "c"]
    entries["chunks"]["c"]["sha256"] = "1"
    assert json.loads(catalog.regenerate(entries)[0])["updated_at"] != json.loads(index)["updated_at"]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"parts_done": [1, 2, 3, 4, 5]}, {"train": ["1-5"] * 4, "val": ["1-5"] * 2}),
        ({"parts_done": [3]}, {"train": ["3"] * 4, "val": ["3"] * 2}),
        (
            {"parts_done": [1, 2, 3], "parts": {"1-2": {"train": {"chunks": 3}, "val": {"chunks": 2}}, "3": {"train": {"chunks": 1}}}},
            {"train": ["1-2", "1-2", "1-2", "3"], "val": ["1-2", "1-2"]},
        ),
    ],
)  # fmt: skip
def test_init_labels_from_build_state(tmp_path, state, expected):
    """Ensure that init tags the chunks of a stream built before catalogs by its build_state.json."""
    stream = make_stream(tmp_path / "stream", cataloged=False, big=False)
    (stream / "build_state.json").write_text(json.dumps(state))
    assert catalog.init(str(stream)) == {"train": 4, "val": 2}
    for split, labels in expected.items():
        entries = json.loads((stream / split / catalog.CATALOG_FILE).read_bytes())["chunks"]
        assert [entries[f"chunk-0-{i}.bin"]["group"] for i in range(len(labels))] == labels
        assert all(e["sha256"] == storage.sha256_file(str(stream / split / name)) for name, e in entries.items())
    # A second run keeps the catalogs
    assert catalog.init(str(stream)) == {}


def test_init_refuses_labels_that_do_not_fit(tmp_path):
    """Ensure that init asks for --part when the part entries do not account for the chunks of the index."""
    stream = make_stream(tmp_path / "stream", cataloged=False, big=False)
    (stream / "build_state.json").write_text(json.dumps({"parts_done": [1], "parts": {"1": {"train": {"chunks": 1}}}}))
    with pytest.raises(ValueError, match="--part"):
        catalog.init(str(stream))
    assert catalog.main(["init", "--stream", str(stream), "--part", "1-5"]) == 0
    entries = json.loads((stream / "train" / catalog.CATALOG_FILE).read_bytes())["chunks"]
    assert {e["group"] for e in entries.values()} == {"1-5"}


def test_init_of_a_bucket_reuses_the_stream_manifest(tmp_path, bucket):
    """Ensure that init of an s3:// stream takes the sha256 of a stream_manifest.json entry of the same size."""
    stream = make_stream(tmp_path / "stream", cataloged=False, big=False)
    for rel in storage.list_files(str(stream)):
        storage.write_file(str(stream / rel), storage.join(bucket, rel))
    size = (stream / "val" / "chunk-0-0.bin").stat().st_size
    files = {"val/chunk-0-0.bin": {"size": size, "sha256": "recorded"}, "val/chunk-0-1.bin": {"size": 1, "sha256": "x"}}
    manifest = {"files": files}
    storage.write_bytes(json.dumps(manifest).encode(), storage.join(bucket, "stream_manifest.json"))
    catalog.init(bucket)
    entries = json.loads(storage.read_bytes(storage.join(bucket, "val", catalog.CATALOG_FILE)))["chunks"]
    assert entries["chunk-0-0.bin"]["sha256"] == "recorded"
    assert entries["chunk-0-1.bin"]["sha256"] == storage.sha256_file(str(stream / "val" / "chunk-0-1.bin"))
    assert {e["group"] for e in entries.values()} == {"1-2"}


def test_a_catalog_of_schema_1_is_upgraded_on_read():
    """Ensure that a schema 1 catalog reads as schema 2: parts become groups and the build of its chunks is unknown."""
    entry = {"sha256": "0", "bytes": 1, "items": 1, "dim": None, "seq": 0, "tokens": ["t"], "counts": [[1]]}
    old = {"schema": 1, "config": {"c": 1}, "chunks": {"a": {**entry, "part": 3}, "b": {**entry, "part": "1-5"}}}
    old["chunks"]["c"] = {**entry, "part": None}
    upgraded = catalog.loads(json.dumps(old).encode())
    assert upgraded["schema"] == 2 and upgraded["config"] == {"c": 1}
    assert (upgraded["dataset"], upgraded["builds"]) == (None, {})
    assert {name: (e["group"], e["build"]) for name, e in upgraded["chunks"].items()} == {
        "a": ("3", None),
        "b": ("1-5", None),
        "c": (None, None),
    }
    assert "part" not in upgraded["chunks"]["a"]


def test_save_keeps_the_replaced_catalog_in_the_history(tmp_path):
    """Ensure that overwriting a catalog with other content keeps the old one by its hash, and equal content does not."""
    split = tmp_path / "val"
    split.mkdir()
    cat = catalog.empty()
    catalog.save_at(cat, str(tmp_path), "val")
    first = (split / catalog.CATALOG_FILE).read_bytes()
    catalog.save_at(cat, str(tmp_path), "val")
    assert not (split / catalog.HISTORY_DIR).exists()
    cat["chunks"]["a"] = {"sha256": "0"}
    catalog.save_at(cat, str(tmp_path), "val")
    kept = split / catalog.HISTORY_DIR / f"{hashlib.sha256(first).hexdigest()}.json"
    assert kept.read_bytes() == first and len(list((split / catalog.HISTORY_DIR).iterdir())) == 1
    assert catalog.loads((split / catalog.CATALOG_FILE).read_bytes())["chunks"] == {"a": {"sha256": "0"}}


def test_fingerprint_and_build_id():
    """Ensure that the fingerprint depends on the chunk names and hashes only, and a build id on its provenance."""
    chunks = [("b", "2"), ("a", "1")]
    assert catalog.fingerprint(chunks) == catalog.fingerprint(reversed(chunks))
    assert catalog.fingerprint(chunks) == "sha256:" + hashlib.sha256(b"a 1\nb 2").hexdigest()
    assert catalog.fingerprint([("a", "1"), ("b", "3")]) != catalog.fingerprint(chunks)
    build = {"commit": "c", "build_config_sha256": "h", "sources": [], "built_at": "t", "host": "local"}
    assert len(catalog.build_id(build)) == 12 and catalog.build_id({**build, "host": "other"}) == catalog.build_id(
        build
    )
    assert catalog.build_id({**build, "built_at": "u"}) != catalog.build_id(build)


def _entries(groups: dict[str, int]) -> dict[str, dict]:
    entry = {"sha256": "0", "bytes": 1, "items": 1, "dim": None, "build": None}
    names = [(group, f"chunk-{group}-{i}.bin") for group, n in groups.items() for i in range(n)]
    return {name: {**entry, "group": group, "seq": seq} for seq, (group, name) in enumerate(names)}


def test_select_by_fraction_is_stratified_seeded_and_whole_chunks():
    """Ensure that a fraction selects whole chunks of every group in proportion, the same for the same seed."""
    entries = _entries({"1-5": 40, "6": 8, "7": 2})
    picked = catalog.select(entries, {"fraction": 0.25, "seed": 0})
    per_group = {g: sum(e["group"] == g for e in picked.values()) for g in ("1-5", "6", "7")}
    assert len(picked) == round(0.25 * 50) and per_group["1-5"] == 10 and per_group["6"] == 2
    assert catalog.select(entries, {"fraction": 0.25, "seed": 0}) == picked
    assert catalog.select(entries, {"fraction": 0.25, "seed": 1}) != picked
    assert len(catalog.select(entries, {"fraction": 0.001})) == 1
    assert catalog.select(entries, None) == entries
    with pytest.raises(ValueError, match="fraction"):
        catalog.select(entries, {"fraction": 0})


def test_select_by_groups_and_chunks():
    """Ensure that groups and chunks select exactly the chunks of the groups and the named ones, and unknown ones fail."""
    entries = _entries({"1-5": 3, "6": 2, "7": 1})
    picked = catalog.select(entries, {"groups": ["6"], "chunks": ["chunk-1-5-0.bin"]})
    assert sorted(picked) == ["chunk-1-5-0.bin", "chunk-6-0.bin", "chunk-6-1.bin"]
    with pytest.raises(ValueError, match="8.*sync"):
        catalog.select(entries, {"groups": ["8"]})


def test_regenerate_without_items_writes_no_target_counts():
    """Ensure that the target counts are regenerated only if every chunk has the tokens and counts of its items."""
    entries = _entries({"6": 2})
    index, counts = catalog.regenerate({"config": {}, "chunks": entries})
    assert counts is None and len(json.loads(index)["chunks"]) == 2


def test_init_sets_the_dataset_of_existing_catalogs(tmp_path):
    """Ensure that init gives catalogs without dataset the id and terms of build_config.yaml and changes nothing else."""
    from point_frustums.dataloaders.nuscenes import NUSCENES_TERMS  # pylint: disable=import-outside-toplevel

    stream = make_stream(tmp_path / "stream", big=False)
    (stream / "build_config.yaml").write_text("dataset: {name: NuScenes, version: v1.0-trainval}\n")
    # val as schema 1, as the converted trainval stream holds it
    v1 = json.loads((stream / "val" / catalog.CATALOG_FILE).read_bytes())
    for entry in v1["chunks"].values():
        entry["part"] = int(entry.pop("group"))
        del entry["build"]
    v1 = {"schema": 1, "config": v1["config"], "chunks": v1["chunks"]}
    (stream / "val" / catalog.CATALOG_FILE).write_text(json.dumps(v1))
    before = {split: catalog.loads((stream / split / catalog.CATALOG_FILE).read_bytes()) for split in ("train", "val")}
    assert catalog.init(str(stream)) == {}
    dataset = {"id": "nuscenes/v1.0-trainval", "terms": NUSCENES_TERMS}
    for split in ("train", "val"):
        after = catalog.loads((stream / split / catalog.CATALOG_FILE).read_bytes())
        assert after == {**before[split], "dataset": dataset}
        assert len(list((stream / split / catalog.HISTORY_DIR).iterdir())) == 1
    # A second run is a no-op
    written = (stream / "val" / catalog.CATALOG_FILE).read_bytes()
    assert catalog.init(str(stream)) == {} and (stream / "val" / catalog.CATALOG_FILE).read_bytes() == written
    assert catalog.loads(written)["schema"] == 2
