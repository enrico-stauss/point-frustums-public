import hashlib
import json
import os
import shutil
import socket
import uuid

import pytest
import torch
import yaml

from point_frustums.dataloaders import build_streaming, describe
from point_frustums.utils import catalog, storage, stream_sync

from .test_build_streaming import CONFIG, _mini_root

SCHEMA = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "expmgr", "schema", "dataset-1.json")
CLASSES = ["car", "pedestrian", "barrier"]
SECRET = "pf-test-secret-7d2e4b"


def append_chunk(root, split, items=4, size=1000, tokens=None, part=1):
    """
    Append a chunk to a synthetic litdata split, with target counts (item i has i % 3 + 1 cars), sample tokens and a
    catalog entry with the part as its group (None: no catalog).
    """
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    index_path = split_dir / "index.json"
    chunks = json.loads(index_path.read_bytes())["chunks"] if index_path.exists() else []
    name = f"chunk-0-{len(chunks)}.bin"
    (split_dir / name).write_bytes(os.urandom(size))
    chunks.append({"chunk_bytes": size, "chunk_size": items, "dim": None, "filename": name})
    index = json.dumps({"chunks": chunks, "config": {"chunk_bytes": 1 << 26}, "updated_at": "1"}, sort_keys=True)
    index_path.write_text(index)
    n = sum(c["chunk_size"] for c in chunks)
    counts = torch.zeros((n, len(CLASSES)), dtype=torch.int64)
    counts[:, 0] = torch.arange(n) % 3 + 1
    tokens = tokens or [f"{split}-{i}" for i in range(n)]
    content = {"fingerprint": hashlib.sha1(index.encode()).hexdigest(), "counts": counts, "sample_tokens": tokens[:n]}
    torch.save(content, split_dir / "target_counts.pt")
    if part is not None:
        path = split_dir / catalog.CATALOG_FILE
        entries = catalog.loads(path.read_bytes() if path.exists() else None)
        labels = [entries["chunks"].get(c["filename"], {}).get("group", str(part)) for c in chunks]
        catalog.add_chunks(entries, index.encode(), content, labels, lambda n: storage.sha256_file(str(split_dir / n)))
        path.write_bytes(catalog.dumps(entries))


def write_state(root, parts, e1=False):
    state = {"parts_done": parts}
    if e1:
        state.update(schema=1, in_progress=None, parts={"1": {"train": {"items": 8}, "built_at": None}})
    (root / "build_state.json").write_text(json.dumps(state))


def write_build_config(root, version="v1.0-trainval"):
    dataset = {
        "name": "NuScenes",
        "version": version,
        "sensors": {"LIDAR_TOP": {"active": True, "modality": "lidar", "sweeps": 10}},
        "annotations": {"class_aliases": CLASSES},
    }
    (root / "build_config.yaml").write_text(yaml.safe_dump({"dataset": dataset, "chunk_bytes": "64MB"}))


@pytest.fixture
def stream(tmp_path):
    root = tmp_path / "stream"
    for _ in range(2):
        append_chunk(root, "train")
    append_chunk(root, "val", items=3)
    write_state(root, [1])
    write_build_config(root)
    return root


try:
    import jsonschema
except ImportError:
    jsonschema = None


def validate(descriptor):
    """Validate against the schema file if jsonschema is installed (test_schema_is_checked fails loudly otherwise)."""
    if jsonschema is not None:
        with open(SCHEMA, encoding="utf-8") as f:
            jsonschema.Draft202012Validator(json.load(f)).validate(descriptor)


def test_schema_is_checked(stream):
    pytest.importorskip("jsonschema")
    with open(SCHEMA, encoding="utf-8") as f:
        schema = json.load(f)
    jsonschema.Draft202012Validator.check_schema(schema)
    descriptor = describe.describe(str(stream))
    validate(descriptor)
    descriptor["streams"][0]["locations"][0]["status"] = "lost"
    with pytest.raises(jsonschema.ValidationError):
        validate(descriptor)


def locations(descriptor):
    return {loc["id"]: loc for loc in descriptor["streams"][0]["locations"]}


@pytest.mark.parametrize("e1", [False, True])
def test_quick_local(stream, e1):
    write_state(stream, [1], e1=e1)
    descriptor = describe.describe(str(stream))
    validate(descriptor)
    assert descriptor["id"] == "nuscenes/v1.0-trainval" and descriptor["generated"]["mode"] == "quick"
    assert descriptor["taxonomy"]["classes"] == CLASSES
    assert [p["id"] for p in descriptor["parts"]] == [str(p) for p in range(1, 11)]
    assert descriptor["streams"][0]["id"] == "lidar"
    assert descriptor["streams"][0]["config"] == {"sensors": ["LIDAR_TOP"], "sweeps": 10, "chunk_bytes": "64MB"}
    local = locations(descriptor)["local"]
    assert local["status"] == "ok" and local["uri"] == str(stream) and local["parts"] == ["1"]
    assert ("part_entries" in local) == e1 and "in_progress" not in local
    train = local["splits"]["train"]
    entries = catalog.loads((stream / "train" / catalog.CATALOG_FILE).read_bytes())["chunks"]
    assert train["fingerprint"] == catalog.fingerprint((name, e["sha256"]) for name, e in entries.items())
    assert train["items"] == 8 and train["bytes"] == 2000
    assert train["chunks"] == {"n": 2, "items_min": 4, "items_max": 4, "bytes_mean": 1000}
    assert train["objects"] == [1 + 2 + 3 + 1 + 2 + 3 + 1 + 2, 0, 0]
    assert local["splits"]["val"]["items"] == 3
    assert descriptor["storage"]["volume_free_bytes"] > 0


def test_counts_of_another_index_are_ignored(stream):
    content = torch.load(stream / "train" / "target_counts.pt", weights_only=True)
    append_chunk(stream, "train")
    torch.save(content, stream / "train" / "target_counts.pt")
    train = locations(describe.describe(str(stream)))["local"]["splits"]["train"]
    assert train["items"] == 12 and "objects" not in train


def test_absent_stream(tmp_path):
    descriptor = describe.describe(str(tmp_path / "missing"), dataset_id="nuscenes/v1.0-mini")
    validate(descriptor)
    assert locations(descriptor)["local"]["status"] == "absent"


def test_unreachable_remote_keeps_last_values(stream, tmp_path, monkeypatch):
    # A profile that does not exist fails before any request; the user's AWS configuration is never read
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    remote = "s3://bucket/stream"
    first = describe.describe(str(stream), remote=remote, remote_id="r2", profile="pf-missing")
    validate(first)
    r2 = locations(first)["r2"]
    assert r2["status"] == "unreachable" and r2["as_of"] is None and r2["profile"] == "pf-missing"
    assert "ProfileNotFound" in r2["error"]
    assert "compare" not in locations(first)["r2"] and not first["warnings"]

    # The last values read stay, with their time, when the remote cannot be read now
    previous = json.loads(json.dumps(first))
    locations(previous)["r2"].update(status="ok", error=None, as_of="2026-12-01T00:00:00Z", parts=["1", "2"])
    second = describe.describe(str(stream), remote=remote, remote_id="r2", profile="pf-missing", previous=previous)
    validate(second)
    r2 = locations(second)["r2"]
    assert r2["status"] == "unreachable" and r2["as_of"] == "2026-12-01T00:00:00Z" and r2["parts"] == ["1", "2"]


def test_compare_by_chunk_hashes(stream, tmp_path):
    """Ensure that copies are compared per split by chunk hash and that only a conflict is a warning."""

    def read(root, location_id):
        return describe.read_location(location_id, str(root), n_classes=len(CLASSES))

    local = tmp_path / "local"
    append_chunk(local, "train", part=2)
    remote = read(stream, "r2")
    assert remote.location["parts"] == ["1"] and read(local, "local").location["parts"] == ["2"]
    splits, warnings = describe.compare(read(local, "local"), remote)
    # The local train chunk-0-0.bin has other content than the remote one
    assert splits == {"train": {"same": 0, "only_here": 1, "only_local": 0, "conflicts": ["chunk-0-0.bin"]}}
    assert warnings == ["r2 and local differ on 1 train chunks, e.g. chunk-0-0.bin"]

    same = tmp_path / "same"
    shutil.copytree(stream, same)
    append_chunk(same, "train", part=2)
    splits, warnings = describe.compare(read(same, "local"), remote)
    assert splits["train"] == {"same": 2, "only_here": 0, "only_local": 1, "conflicts": []} and not warnings
    assert splits["val"] == {"same": 1, "only_here": 0, "only_local": 0, "conflicts": []}


def test_a_location_without_catalog_is_described_but_not_compared(stream, tmp_path):
    """Ensure that a copy without catalog keeps the parts of build_state.json, a note and no comparison."""
    old = tmp_path / "old"
    append_chunk(old, "train", part=None)
    write_state(old, [1, 2])
    write_build_config(old)
    read = describe.read_location("local", str(old), n_classes=len(CLASSES))
    assert read.location["note"] == "no catalog" and read.location["parts"] == ["1", "2"] and not read.hashes
    descriptor = describe.describe(str(old), remote=str(stream), remote_id="r2")
    validate(descriptor)
    assert "compare" not in locations(descriptor)["r2"] and not descriptor["warnings"]


def test_fingerprints_of_copies_with_the_same_chunks_agree(stream, tmp_path):
    """Ensure that two copies with the same chunks but another index.json have the same split fingerprint."""
    copy = tmp_path / "copy"
    shutil.copytree(stream, copy)
    index = json.loads((copy / "train" / "index.json").read_bytes())
    (copy / "train" / "index.json").write_text(json.dumps({**index, "updated_at": "other"}))
    ours, theirs = (locations(describe.describe(str(root)))["local"]["splits"]["train"] for root in (stream, copy))
    assert ours["fingerprint"] == theirs["fingerprint"] and ours["fingerprint"].startswith("sha256:")
    # Without catalog, the sha1 of the index.json
    os.remove(copy / "train" / catalog.CATALOG_FILE)
    plain = locations(describe.describe(str(copy)))["local"]["splits"]["train"]["fingerprint"]
    assert plain == "sha1:" + hashlib.sha1((copy / "train" / "index.json").read_bytes()).hexdigest()


def test_chunk_view_of_the_locations(stream, tmp_path):
    """Ensure that each location lists its chunks and the stream the union of the entries, in build order, and terms."""
    other = tmp_path / "other"
    shutil.copytree(stream, other)
    append_chunk(other, "train", part=2)
    cat = catalog.loads((other / "train" / catalog.CATALOG_FILE).read_bytes())
    cat["dataset"] = {"id": "nuscenes/v1.0-trainval", "terms": {"license": "CC BY-NC-SA 4.0"}}
    (other / "train" / catalog.CATALOG_FILE).write_bytes(catalog.dumps(cat))
    descriptor = describe.describe(str(stream), remote=str(other), remote_id="r2")
    validate(descriptor)
    hashes = {name: e["sha256"][:12] for name, e in cat["chunks"].items()}
    assert locations(descriptor)["local"]["chunks"]["train"] == {
        n: hashes[n] for n in ("chunk-0-0.bin", "chunk-0-1.bin")
    }
    assert locations(descriptor)["r2"]["chunks"]["train"] == hashes
    view = descriptor["streams"][0]["catalog"]
    assert [(e["name"], e["group"], e["items"]) for e in view["train"]] == [
        ("chunk-0-0.bin", "1", 4),
        ("chunk-0-1.bin", "1", 4),
        ("chunk-0-2.bin", "2", 4),
    ]
    assert view["train"][2]["sha256"] == hashes["chunk-0-2.bin"] and [e["name"] for e in view["val"]] == [
        "chunk-0-0.bin"
    ]
    assert descriptor["streams"][0]["terms"] == {"license": "CC BY-NC-SA 4.0"}
    # The objects per class of a chunk: its items' counts summed (item i of the split has i % 3 + 1 cars)
    assert view["train"][0]["classes"] == [1 + 2 + 3 + 1] + [0] * (len(CLASSES) - 1)


def test_quick_keeps_full_results_until_the_stream_changes(stream):
    previous = describe.describe(str(stream))
    previous["splits"] = {"train": {"scenes": 700, "frames": 28130, "objects": [5, 6, 7]}}
    panel = {"id": "p", "kind": "value", "title": "t", "value": 1, "scope": "lidar@local/train", "fingerprint": "x"}
    previous["panels"] = [panel]
    locations(previous)["local"]["splits"]["train"]["scenes"] = 2
    descriptor = describe.describe(str(stream), previous=previous)
    validate(descriptor)
    assert descriptor["splits"] == previous["splits"] and descriptor["panels"] == [panel]
    assert locations(descriptor)["local"]["splits"]["train"]["scenes"] == 2
    append_chunk(stream, "train")
    descriptor = describe.describe(str(stream), previous=previous)
    assert "scenes" not in locations(descriptor)["local"]["splits"]["train"]
    # Totals per class in another class order are not carried over
    previous["taxonomy"]["classes"] = list(reversed(CLASSES))
    assert "splits" not in describe.describe(str(stream), previous=previous)


def test_main_writes_atomically(stream, tmp_path, capsys):
    output = tmp_path / "out" / "dataset.json"
    output.parent.mkdir()
    assert describe.main(["--stream", str(stream), "--output", str(output)]) == 0
    assert capsys.readouterr().out.strip() == str(output)
    assert json.loads(output.read_text())["schema"] == describe.SCHEMA
    assert sorted(os.listdir(output.parent)) == ["dataset.json"]
    describe.main(["--stream", str(stream)])
    assert (stream / "dataset.json").exists()


# Remote locations, against a local S3 server (moto); skipped if moto is not installed


def test_build_hook_keeps_remote_and_never_raises(stream, monkeypatch):
    # Without the mirror the build cannot read the remote, so its last values are carried over unchanged
    path = stream / describe.DESCRIPTOR_FILE
    r2 = {"id": "r2", "kind": "s3", "uri": "s3://b/stream", "status": "ok", "as_of": "2026-12-01T00:00:00Z"}
    previous = describe.describe(str(stream))
    previous["streams"][0]["locations"].append(r2)
    path.write_text(json.dumps(previous))
    write_state(stream, [1], e1=True)
    build_streaming.refresh_descriptor(str(stream), None, None)
    descriptor = json.loads(path.read_text())
    validate(descriptor)
    assert locations(descriptor)["r2"] == r2 and "part_entries" in locations(descriptor)["local"]

    def fail(*args, **kwargs):
        raise RuntimeError("describe failed")

    monkeypatch.setattr(describe, "describe", fail)
    build_streaming.refresh_descriptor(str(stream), None, None)  # Logs a warning, keeps the last descriptor
    assert json.loads(path.read_text()) == descriptor


@pytest.fixture(scope="module")
def endpoint():
    moto_server = pytest.importorskip("moto.server")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    server.start()
    yield f"http://127.0.0.1:{port}"
    server.stop()


@pytest.fixture
def bucket(endpoint, monkeypatch, tmp_path):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    name = f"describe-{uuid.uuid4().hex[:12]}"
    storage.s3_client().create_bucket(Bucket=name)
    return f"s3://{name}/stream"


def test_remote_compared_by_hash(stream, bucket, tmp_path):
    """Ensure that a remote copy is read with its catalogs and compared with the local copy by chunk hash."""
    assert stream_sync.main([str(stream), bucket]) == 0
    local = tmp_path / "local"
    assert stream_sync.main([bucket, str(local)]) == 0
    # The remote grew by one part
    append_chunk(stream, "train", part=2)
    assert stream_sync.main([str(stream), bucket]) == 0

    descriptor = describe.describe(str(local), remote=bucket, remote_id="r2")
    validate(descriptor)
    r2 = locations(descriptor)["r2"]
    assert r2["status"] == "ok" and r2["kind"] == "s3" and r2["parts"] == ["1", "2"] and "note" not in r2
    assert r2["splits"]["train"]["items"] == 12 and r2["splits"]["train"]["objects"][0] == 4 * (1 + 2 + 3)
    assert r2["compare"]["train"] == {"same": 2, "only_here": 1, "only_local": 0, "conflicts": []}
    assert not descriptor["warnings"] and SECRET not in json.dumps(descriptor)

    # A local chunk that differs from the remote one
    (local / "train" / "chunk-0-1.bin").write_bytes(b"x")
    entries = catalog.loads((local / "train" / catalog.CATALOG_FILE).read_bytes())
    entries["chunks"]["chunk-0-1.bin"]["sha256"] = hashlib.sha256(b"x").hexdigest()
    (local / "train" / catalog.CATALOG_FILE).write_bytes(catalog.dumps(entries))
    descriptor = describe.describe(str(local), remote=bucket, remote_id="r2")
    assert locations(descriptor)["r2"]["compare"]["train"]["conflicts"] == ["chunk-0-1.bin"]
    assert descriptor["warnings"][0].startswith("r2 and local differ on 1 train chunks")


def test_a_described_stream_keeps_its_id(stream):
    """Ensure that describing a stream again without --id keeps the dataset id of its descriptor."""
    assert describe.main(["--stream", str(stream), "--id", "mine/v1"]) == 0
    assert describe.main(["--stream", str(stream)]) == 0
    assert json.loads((stream / "dataset.json").read_text())["id"] == "mine/v1"


def test_also_describes_the_other_streams_from_their_descriptors(stream, bucket, tmp_path, capsys):
    """Ensure that --also describes every other stream with a descriptor again from it, its remote copy included."""
    root = tmp_path / "litdata"
    other, broken = root / "other", root / "broken"
    shutil.copytree(stream, other)
    stream_sync.sync(str(other), bucket)
    describe.write_descriptor(
        describe.describe(str(other), remote=bucket, remote_id="r2", dataset_id="other/v1"), str(other / "dataset.json")
    )
    broken.mkdir()
    (broken / "dataset.json").write_text("{}")
    # The copies change after their descriptor was written: a chunk more locally, one less in the bucket
    append_chunk(other, "train", part=2)
    stream_sync.remove(bucket, chunks=["chunk-0-0.bin"], splits=["train"], allow_last_copy=True)
    assert describe.main(["--stream", str(stream), "--also", str(root)]) == 0
    assert str(other / "dataset.json") in capsys.readouterr().out
    again = json.loads((other / "dataset.json").read_text())
    validate(again)
    assert again["id"] == "other/v1" and len(locations(again)["local"]["chunks"]["train"]) == 3
    assert locations(again)["r2"]["uri"] == bucket and "chunk-0-0.bin" not in locations(again)["r2"]["chunks"]["train"]


def test_remote_absent_and_unreachable(stream, bucket, monkeypatch):
    descriptor = describe.describe(str(stream), remote=f"{bucket}-missing", remote_id="r2")
    validate(descriptor)
    # An absent copy holds none of the chunks, so the Data page can sync into it
    assert locations(descriptor)["r2"]["status"] == "absent"
    assert locations(descriptor)["r2"]["chunks"] == {"train": {}, "val": {}}
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9")  # nothing listens there
    descriptor = describe.describe(str(stream), remote=bucket, remote_id="r2")
    validate(descriptor)
    r2 = locations(descriptor)["r2"]
    assert r2["status"] == "unreachable" and r2["error"] and SECRET not in json.dumps(descriptor)


@pytest.mark.skipif(_mini_root() is None, reason="NuScenes v1.0-mini is not available")
def test_full_on_mini(tmp_path, monkeypatch):
    from pytorch_lightning.cli import LightningCLI  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr("point_frustums.dataloaders.nuscenes.data_root_getter", lambda *args, **kwargs: _mini_root())
    # The data root may hold much more than mini; its size is not what this test checks
    monkeypatch.setattr(describe, "_du", lambda path: 1)
    cli = LightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        run=False,
        args=[
            "--config", CONFIG,
            "--data.streaming_data_root=null",
            "--data.dataset.version=v1.0-mini",
            "--trainer.logger=false",
            "--trainer.accelerator=cpu",
        ],
    )  # fmt: skip
    datamodule = cli.datamodule
    classes = list(datamodule.dataset.annotations.class_aliases)
    train = datamodule.nuscenes_split("train")
    # A stream that holds the first 50 frames of mini train (one or two scenes)
    tokens = train.sample_tokens[:50]
    root = tmp_path / "stream"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    index = json.dumps({"chunks": [{"chunk_bytes": 10, "chunk_size": 50, "filename": "chunk-0-0.bin"}]})
    (split_dir / "index.json").write_text(index)
    counts = train.count_targets()[:50]
    content = {"fingerprint": hashlib.sha1(index.encode()).hexdigest(), "counts": counts, "sample_tokens": tokens}
    torch.save(content, split_dir / "target_counts.pt")

    descriptor = describe.describe(str(root), datamodule=datamodule, full=True)
    validate(descriptor)
    # The same from the command line without a training config: the stream's build_config.yaml defines its dataset
    build_streaming.check_build_config(str(root), datamodule.dataset, "64MB")
    assert describe.main(["--stream", str(root), "--full"]) == 0
    again = json.loads((root / describe.DESCRIPTOR_FILE).read_text())
    assert again["generated"]["mode"] == "full" and again["splits"] == descriptor["splits"]
    assert descriptor["id"] == "nuscenes/v1.0-mini" and descriptor["generated"]["mode"] == "full"
    assert "parts" not in descriptor and descriptor["taxonomy"]["classes"] == classes
    assert descriptor["splits"]["train"]["scenes"] == len(train.scenes)
    assert descriptor["splits"]["train"]["frames"] == len(train)
    assert descriptor["splits"]["train"]["objects"] == train.count_targets().sum(dim=0).tolist()
    local = locations(descriptor)["local"]
    scenes = {train.db.get("sample", token)["scene_token"] for token in tokens}
    assert local["splits"]["train"]["scenes"] == len(scenes)
    panels = {panel["id"]: panel for panel in descriptor["panels"]}
    assert set(panels) == {"range-train", "objects-train"}
    # Every relevant annotation of the stream falls into one range bin
    histogram = panels["range-train"]["series"]
    assert [sum(histogram[alias]) for alias in classes] == counts.sum(dim=0).tolist()
    for alias, total, no_points, in_range in panels["objects-train"]["rows"]:
        assert total == sum(histogram[alias]) and 0 <= no_points <= total and 0 <= in_range <= total
    assert panels["range-train"]["fingerprint"] == local["splits"]["train"]["fingerprint"]
    assert descriptor["storage"]["raw_root"]["bytes"] > 0
