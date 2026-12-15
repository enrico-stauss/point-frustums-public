import hashlib
import json
import os
import socket
import uuid

import pytest
import torch
import yaml

from point_frustums.dataloaders import build_streaming, describe
from point_frustums.utils import storage, stream_sync

from .test_build_streaming import CONFIG, _mini_root

SCHEMA = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "expmgr", "schema", "dataset-1.json")
CLASSES = ["car", "pedestrian", "barrier"]
SECRET = "pf-test-secret-7d2e4b"


def append_chunk(root, split, items=4, size=1000, tokens=None):
    """Append a chunk to a synthetic litdata split, with target counts (item i has i % 3 + 1 cars) and sample tokens."""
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
    index = (stream / "train" / "index.json").read_bytes()
    assert train["fingerprint"] == f"sha1:{hashlib.sha1(index).hexdigest()}"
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
    assert locations(first)["local"]["prefix_of"] is None and not first["warnings"]

    # The last values read stay, with their time, when the remote cannot be read now
    previous = json.loads(json.dumps(first))
    locations(previous)["r2"].update(status="ok", error=None, as_of="2026-12-01T00:00:00Z", parts=["1", "2"])
    second = describe.describe(str(stream), remote=remote, remote_id="r2", profile="pf-missing", previous=previous)
    validate(second)
    r2 = locations(second)["r2"]
    assert r2["status"] == "unreachable" and r2["as_of"] == "2026-12-01T00:00:00Z" and r2["parts"] == ["1", "2"]


def test_check_prefix(stream, tmp_path):
    def read(root):
        return describe.read_location("x", str(root), n_classes=len(CLASSES))

    local = tmp_path / "local"
    append_chunk(local, "train")
    append_chunk(local, "val", items=3)
    write_state(local, [1])
    remote = read(stream)
    remote.location["id"] = "r2"
    # The chunk names and sizes of the local copy are a prefix of the remote ones
    assert describe.check_prefix(read(local), remote) is None
    write_state(local, [2])
    assert "parts ['2'] are not a prefix" in describe.check_prefix(read(local), remote)
    write_state(local, [1])
    for _ in range(2):
        append_chunk(local, "train")
    assert "local train is ahead" in describe.check_prefix(read(local), remote)
    other = tmp_path / "other"
    append_chunk(other, "train", size=999)
    write_state(other, [1])
    assert "local diverges from r2" in describe.check_prefix(read(other), remote)


def test_a_copy_with_fewer_splits_is_compared_on_the_splits_it_has(stream, tmp_path):
    """Ensure that a remote copy holding only some splits is not reported as diverging from the local stream."""
    local = tmp_path / "local"
    append_chunk(local, "train")
    append_chunk(local, "val", items=3)
    write_state(local, [1])
    only_val = tmp_path / "only_val"
    append_chunk(only_val, "val", items=3)
    write_state(only_val, [1])
    remote = describe.read_location("r2", str(only_val), n_classes=len(CLASSES))
    assert describe.check_prefix(describe.read_location("x", str(local), n_classes=len(CLASSES)), remote) is None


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


def test_remote_prefix_ok_and_diverged(stream, bucket, tmp_path):
    assert stream_sync.main([str(stream), bucket]) == 0
    local = tmp_path / "local"
    assert stream_sync.main([bucket, str(local)]) == 0
    # The remote grew by one part
    append_chunk(stream, "train")
    write_state(stream, [1, 2], e1=True)
    assert stream_sync.main([str(stream), bucket]) == 0

    descriptor = describe.describe(str(local), remote=bucket, remote_id="r2")
    validate(descriptor)
    r2, loc = locations(descriptor)["r2"], locations(descriptor)["local"]
    assert r2["status"] == "ok" and r2["kind"] == "s3" and r2["parts"] == ["1", "2"] and "part_entries" in r2
    assert r2["splits"]["train"]["items"] == 12 and r2["splits"]["train"]["objects"][0] == 4 * (1 + 2 + 3)
    assert loc["prefix_of"] == "r2" and not descriptor["warnings"]
    assert SECRET not in json.dumps(descriptor)

    # A local chunk that differs from the remote one
    (local / "train" / "chunk-0-1.bin").write_bytes(b"x")
    index = json.loads((local / "train" / "index.json").read_text())
    index["chunks"][1]["chunk_bytes"] = 1
    (local / "train" / "index.json").write_text(json.dumps(index))
    descriptor = describe.describe(str(local), remote=bucket, remote_id="r2")
    assert locations(descriptor)["local"]["prefix_of"] is None
    assert descriptor["warnings"] and descriptor["warnings"][0].startswith("local diverges from r2")


def test_remote_absent_and_unreachable(stream, bucket, monkeypatch):
    descriptor = describe.describe(str(stream), remote=f"{bucket}-missing", remote_id="r2")
    assert locations(descriptor)["r2"]["status"] == "absent"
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
