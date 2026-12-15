import hashlib
import json
import logging
import os
import threading

import pytest
import torch

from point_frustums.utils import storage, stream_sync


def _write_index(split_dir, chunks):
    index = json.dumps({"chunks": chunks, "config": {"chunk_bytes": 1 << 26}, "updated_at": "1"}, sort_keys=True)
    with open(split_dir / "index.json", "w", encoding="utf-8") as f:
        f.write(index)
    n_items = sum(c["chunk_size"] for c in chunks)
    counts = {"fingerprint": hashlib.sha1(index.encode()).hexdigest(), "counts": torch.zeros((n_items, 3))}
    torch.save(counts, split_dir / "target_counts.pt")


def _write_state(root):
    totals = {}
    for split in ("train", "val"):
        if not (root / split / "index.json").exists():
            continue
        chunks = json.loads((root / split / "index.json").read_bytes())["chunks"]
        totals[split] = {
            "items": sum(c["chunk_size"] for c in chunks),
            "chunks": len(chunks),
            "bytes": sum(c["chunk_bytes"] for c in chunks),
        }
    (root / "build_state.json").write_text(json.dumps({"schema": 1, "parts_done": [1], "totals": totals}))


def append_chunk(root, split, size=1000, seed=0):
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    chunks = (
        json.loads((split_dir / "index.json").read_bytes())["chunks"] if (split_dir / "index.json").exists() else []
    )
    name = f"chunk-0-{len(chunks)}.bin"
    (split_dir / name).write_bytes(
        torch.randint(0, 256, (size,), generator=torch.Generator().manual_seed(seed)).byte().numpy().tobytes()
    )
    chunks.append({"chunk_bytes": size, "chunk_size": 4, "dim": None, "filename": name})
    _write_index(split_dir, chunks)
    _write_state(root)


def make_stream(root):
    # One chunk is larger than the multipart part size, so that ranged transfers are covered
    sizes = {"train": [17 * 2**20, 3000, 5000, 7000], "val": [2000, 4000]}
    for split, split_sizes in sizes.items():
        for i, size in enumerate(split_sizes):
            append_chunk(root, split, size=size, seed=len(split) * 100 + i)
    (root / "build_config.yaml").write_text("dataset: mini\n")
    return root


def read_tree(root):
    return {rel: (root / rel).read_bytes() for rel in storage.list_files(str(root)) if rel != "stream_manifest.json"}


def test_round_trip(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    stats = stream_sync.sync(str(src), bucket, workers=4)
    assert stats["files"] == 6 + 2 * 2 + 2
    back = tmp_path / "back"
    stream_sync.sync(bucket, str(back), workers=4, verify="sha256")
    assert read_tree(back) == read_tree(src)
    manifest = json.loads((back / "stream_manifest.json").read_bytes())
    assert (
        manifest["fingerprints"]["train"] == "sha1:" + hashlib.sha1((src / "train/index.json").read_bytes()).hexdigest()
    )
    assert (
        manifest["fingerprints"]
        == json.loads(storage.read_bytes(storage.join(bucket, "stream_manifest.json")))["fingerprints"]
    )
    # Nothing to do the second time, in both directions
    assert stream_sync.sync(str(src), bucket)["files"] == 0
    assert stream_sync.sync(bucket, str(back))["files"] == 0


def test_resume_after_cancel(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    dst = tmp_path / "dst"
    stop = threading.Event()
    done = []

    def on_progress(state):
        done.append(state)
        if len(done) == 2:
            stop.set()

    with pytest.raises(stream_sync.Cancelled):
        stream_sync.sync(bucket, str(dst), workers=1, stop=stop, on_progress=on_progress)
    # Neither an index nor build_state.json is committed before all chunks are there
    assert not (dst / "train/index.json").exists() and not (dst / "build_state.json").exists()
    # The file in flight when the stop is noticed completes as well
    n_done = len(json.loads((dst / "stream_manifest.json").read_bytes())["files"])
    assert 2 <= n_done < 6
    stats = stream_sync.sync(bucket, str(dst))
    assert stats["files"] == (6 - n_done) + 2 * 2 + 2
    assert read_tree(dst) == read_tree(src)


def test_unrecorded_local_files_are_hashed_not_downloaded(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    dst = tmp_path / "dst"
    stream_sync.sync(bucket, str(dst))
    os.remove(dst / "stream_manifest.json")
    os.remove(dst / "train/index.json")
    stats = stream_sync.sync(bucket, str(dst))
    assert stats["files"] == 2 + 2 + 2  # metadata only, all chunks were hashed
    assert read_tree(dst) == read_tree(src)


def test_prefix_guard(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    # Ahead: the destination has more chunks than the source
    behind = tmp_path / "behind"
    for split, n in (("train", 3), ("val", 2)):
        for i in range(n):
            append_chunk(
                behind, split, size=(src / split / f"chunk-0-{i}.bin").stat().st_size, seed=len(split) * 100 + i
            )
    with pytest.raises(stream_sync.Refused, match="ahead"):
        stream_sync.sync(str(behind), bucket)
    # Diverged: different chunks
    other = tmp_path / "other"
    append_chunk(other, "train", size=123)
    append_chunk(other, "val", size=123)
    with pytest.raises(stream_sync.Refused, match="diverged"):
        stream_sync.sync(str(other), bucket)


def test_concurrent_append_copies_the_snapshot(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    old = read_tree(src)

    def on_progress(state):
        if not (src / "train/chunk-0-4.bin").exists():
            append_chunk(src, "train", size=999, seed=7)

    stream_sync.sync(str(src), bucket, workers=1, on_progress=on_progress)
    back = tmp_path / "back"
    stream_sync.sync(bucket, str(back))
    assert read_tree(back) == old
    # The next sync continues the prefix
    stream_sync.sync(str(src), bucket)
    stream_sync.sync(bucket, str(back))
    assert read_tree(back) == read_tree(src)


def test_inconsistent_source_is_refused(tmp_path, bucket, monkeypatch):
    monkeypatch.setattr(stream_sync, "SNAPSHOT_RETRY_DELAY_S", 0.0)
    src = make_stream(tmp_path / "src")
    torch.save({"fingerprint": "0" * 40, "counts": torch.zeros((16, 3))}, src / "train/target_counts.pt")
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_REFUSED
    assert storage.list_files(bucket) == {}

    src = make_stream(tmp_path / "src2")
    state = json.loads((src / "build_state.json").read_bytes())
    state["totals"]["val"]["chunks"] += 1
    (src / "build_state.json").write_text(json.dumps(state))
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_REFUSED


def test_in_progress_upload_needs_opt_in(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    state = json.loads((src / "build_state.json").read_bytes())
    state["in_progress"] = {"part": 2, "since": "2026-12-12T10:00:00Z", "host": "mac"}
    (src / "build_state.json").write_text(json.dumps(state))
    with pytest.raises(stream_sync.Refused, match="in progress"):
        stream_sync.sync(str(src), bucket)
    stream_sync.sync(str(src), bucket, allow_in_progress=True)


def test_commit_order(tmp_path, bucket, monkeypatch):
    src = make_stream(tmp_path / "src")
    writes = []
    upload, write = storage.upload_file, stream_sync._Location.write

    def record_upload(local_path, url, *args, **kwargs):
        writes.append(url.split("/nuscenes/")[1])
        upload(local_path, url, *args, **kwargs)

    def record_write(self, rel, data):
        writes.append(rel)
        write(self, rel, data)

    monkeypatch.setattr(storage, "upload_file", record_upload)
    monkeypatch.setattr(stream_sync._Location, "write", record_write)
    stream_sync.sync(str(src), bucket)
    position = {rel: i for i, rel in enumerate(writes)}  # the last write of each file
    last_chunk = max(i for rel, i in position.items() if rel.endswith(".bin"))
    for split in ("train", "val"):
        assert last_chunk < position[f"{split}/target_counts.pt"] < position[f"{split}/index.json"]
    first_manifest_after_index = writes.index(
        "stream_manifest.json", max(position[f"{s}/index.json"] for s in ("train", "val"))
    )
    assert first_manifest_after_index < position["build_config.yaml"] < position["build_state.json"]
    assert writes[-2:] == ["build_state.json", "stream_manifest.json"]


def test_verify_sha256_detects_corruption(tmp_path, bucket):
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    bucket_name, key = storage.split_url(storage.join(bucket, "val/chunk-0-1.bin"))
    storage.s3_client().put_object(Bucket=bucket_name, Key=key, Body=b"x" * 4000)
    assert stream_sync.main([str(src), bucket, "--verify", "size"]) == stream_sync.EXIT_DONE
    assert stream_sync.main([str(src), bucket, "--verify", "sha256"]) == stream_sync.EXIT_FAILED
    # The corrupted file is forgotten and copied again
    assert stream_sync.sync(str(src), bucket, verify="sha256")["files"] == 1
    back = tmp_path / "back"
    stream_sync.sync(bucket, str(back))
    assert read_tree(back) == read_tree(src)


def test_no_secret_in_logs(tmp_path, bucket, capsys, caplog, monkeypatch):
    secret = os.environ["AWS_SECRET_ACCESS_KEY"]
    monkeypatch.setattr(stream_sync, "SNAPSHOT_RETRY_DELAY_S", 0.0)
    caplog.set_level(logging.DEBUG)
    src = make_stream(tmp_path / "src")
    assert stream_sync.main([str(src), bucket, "--dry-run"]) == stream_sync.EXIT_DONE
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_DONE
    assert stream_sync.main([str(src), "s3://no-such-bucket/x"]) == stream_sync.EXIT_FAILED
    assert stream_sync.main([str(tmp_path / "missing"), bucket]) == stream_sync.EXIT_REFUSED
    out = capsys.readouterr()
    assert caplog.text and secret not in caplog.text + out.out + out.err
    assert secret not in json.dumps(json.loads(storage.read_bytes(storage.join(bucket, "stream_manifest.json"))))


def test_splits_copies_only_those_datasets_and_cuts_the_totals(tmp_path, bucket):
    """Ensure that --splits uploads only the named dataset, with totals a later download accepts."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket, workers=4, splits=["val"])
    uploaded = set(storage.list_files(bucket))
    assert not any(rel.startswith("train/") for rel in uploaded)
    assert {"val/index.json", "val/target_counts.pt", "build_config.yaml", "build_state.json"} <= uploaded
    state = json.loads(storage.read_bytes(storage.join(bucket, "build_state.json")))
    assert set(state["totals"]) == {"val"}
    back = tmp_path / "back"
    stream_sync.sync(bucket, str(back), workers=4, verify="sha256")
    assert {rel: data for rel, data in read_tree(back).items() if rel.startswith("val/")} == {
        rel: data for rel, data in read_tree(src).items() if rel.startswith("val/")
    }


def test_splits_keeps_the_other_datasets_of_the_destination(tmp_path, bucket):
    """Ensure that syncing one split into a full copy keeps the other split and its manifest entries."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket, workers=4)
    append_chunk(src, "val", size=1500, seed=7)
    stream_sync.sync(str(src), bucket, workers=4, splits=["val"])
    manifest = json.loads(storage.read_bytes(storage.join(bucket, "stream_manifest.json")))
    assert "train" in manifest["fingerprints"] and "val" in manifest["fingerprints"]
    assert any(rel.startswith("train/") for rel in manifest["files"])
    assert any(rel.startswith("train/") for rel in storage.list_files(bucket))


def test_splits_refuses_an_unknown_dataset(tmp_path, bucket):
    """Ensure that --splits names the datasets the source has when asked for one it lacks."""
    src = make_stream(tmp_path / "src")
    with pytest.raises(stream_sync.Refused, match="no dataset test .*has train, val"):
        stream_sync.sync(str(src), bucket, splits=["test"])
