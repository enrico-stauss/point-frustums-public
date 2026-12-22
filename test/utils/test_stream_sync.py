import hashlib
import json
import logging
import os
import re
import threading

import pytest
import torch
from botocore.exceptions import ConnectionClosedError, NoCredentialsError
from litdata import StreamingDataset

from point_frustums.utils import catalog, storage, stream_sync

from .test_catalog import make_stream

CHUNKS = {f"train/chunk-0-{i}.bin" for i in range(4)} | {f"val/chunk-0-{i}.bin" for i in range(2)}


def read_tree(root):
    return {rel: (root / rel).read_bytes() for rel in storage.list_files(str(root))}


def chunks(tree: dict) -> dict:
    return {rel: data for rel, data in tree.items() if rel.endswith(".bin")}


def remote_chunks(bucket: str) -> set[str]:
    return {rel for rel in storage.list_files(bucket) if rel.endswith(".bin")}


def assert_loads(root, split):
    """The regenerated index and target counts of a copy match its items in litdata."""
    counts = torch.load(root / split / "target_counts.pt", weights_only=True)
    items = StreamingDataset(input_dir=str(root / split))
    assert [items[i]["token"] for i in range(len(items))] == counts["sample_tokens"]
    assert counts["counts"].shape == (len(items), 3)


def test_round_trip(tmp_path, bucket):
    """Ensure that a copy there and back holds the same chunks and catalogs, without the build bookkeeping."""
    src = make_stream(tmp_path / "src")
    stats = stream_sync.sync(str(src), bucket, workers=4)
    assert stats["files"] == 6 + 1 + 2 * 2
    assert "build_state.json" not in storage.list_files(bucket) and "dataset.json" not in storage.list_files(bucket)
    back = tmp_path / "back"
    stream_sync.sync(bucket, str(back), workers=4)
    assert chunks(read_tree(back)) == chunks(read_tree(src))
    for split in ("train", "val"):
        assert (back / split / "catalog.json").read_bytes() == (src / split / "catalog.json").read_bytes()
        remote_index = storage.read_bytes(storage.join(bucket, split, "index.json"))
        assert (back / split / "index.json").read_bytes() == remote_index
        assert_loads(back, split)
    assert (back / "build_config.yaml").read_bytes() == (src / "build_config.yaml").read_bytes()
    assert not (back / "build_state.json").exists()
    # Nothing to do the second time, in both directions
    assert stream_sync.sync(str(src), bucket)["files"] == 0
    assert stream_sync.sync(bucket, str(back)) == {"files": 0, "bytes": 0, "skipped": 6}


def test_subsets_by_split_and_group_in_both_directions(tmp_path, bucket):
    """Ensure that splits and groups copy only the chunks with that split and group, up and down."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket, splits=["val"], groups=["1"])
    assert remote_chunks(bucket) == {"val/chunk-0-0.bin"}
    stream_sync.sync(str(src), bucket, groups=["2"])
    part_2 = {"val/chunk-0-1.bin", "train/chunk-0-2.bin", "train/chunk-0-3.bin"}
    assert remote_chunks(bucket) == {"val/chunk-0-0.bin"} | part_2
    val = catalog.loads(storage.read_bytes(storage.join(bucket, "val", catalog.CATALOG_FILE)))
    assert set(val["chunks"]) == {"chunk-0-0.bin", "chunk-0-1.bin"}

    down = tmp_path / "down"
    stream_sync.sync(bucket, str(down), groups=["2"], splits=["train"])
    assert set(chunks(read_tree(down))) == {"train/chunk-0-2.bin", "train/chunk-0-3.bin"}
    assert_loads(down, "train")
    assert torch.load(down / "train" / "target_counts.pt")["sample_tokens"] == [f"train-{i}" for i in (4, 5, 6, 7)]
    with pytest.raises(stream_sync.Refused, match="no split test .*has train, val"):
        stream_sync.sync(str(src), bucket, splits=["test"])


def test_a_part_only_in_the_bucket_after_the_local_chunks_are_gone(tmp_path, bucket):
    """Ensure that chunks deleted locally stay in the bucket and come back with a sync of their part."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    for name in ("chunk-0-2.bin", "chunk-0-3.bin"):
        os.remove(src / "train" / name)
    assert stream_sync.sync(str(src), bucket)["files"] == 0
    assert remote_chunks(bucket) == CHUNKS
    stream_sync.sync(bucket, str(src), groups=["2"])
    assert set(chunks(read_tree(src))) == CHUNKS
    assert_loads(src, "train")


def test_conflict_is_refused(tmp_path, bucket):
    """Ensure that a chunk of the same name with another hash in the destination refuses the sync before any copy."""
    stream_sync.sync(str(make_stream(tmp_path / "other", seed=7)), bucket, splits=["val"], groups=["1"])
    before = storage.list_files(bucket)
    src = make_stream(tmp_path / "src")
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_REFUSED
    with pytest.raises(stream_sync.Refused, match="val/chunk-0-0.bin"):
        stream_sync.sync(str(src), bucket)
    assert storage.list_files(bucket) == before


def test_refusals_name_the_fix(tmp_path, bucket):
    """Ensure that copies without catalog and another build_config.yaml are refused with what to do."""
    old = make_stream(tmp_path / "old", cataloged=False, big=False)
    with pytest.raises(stream_sync.Refused, match=re.escape(f"catalog init --stream {old}")):
        stream_sync.sync(str(old), bucket)
    raw = bucket.replace("/nuscenes", "/raw")
    for rel in storage.list_files(str(old)):
        storage.write_file(str(old / rel), storage.join(raw, rel))
    src = make_stream(tmp_path / "src", big=False)
    with pytest.raises(stream_sync.Refused, match=re.escape(f"catalog init --stream {raw}")):
        stream_sync.sync(str(src), raw)

    stream_sync.sync(str(src), bucket)
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "build_config.yaml").write_text("dataset: other\n")
    with pytest.raises(stream_sync.Refused, match="build_config.yaml differs"):
        stream_sync.sync(bucket, str(dst))


def test_resume_after_cancel(tmp_path, bucket):
    """Ensure that a cancelled sync records the chunks it copied and a rerun copies only the rest."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket)
    dst = tmp_path / "dst"
    stop, done = threading.Event(), []

    def on_progress(state):
        done.append(state)
        if len(done) == 2:
            stop.set()

    with pytest.raises(stream_sync.Cancelled):
        stream_sync.sync(bucket, str(dst), workers=1, stop=stop, on_progress=on_progress)
    assert done[0]["unit"] == "B" and done[0]["safe_to_cancel"]
    assert done[0]["total"] == sum(map(len, chunks(read_tree(src)).values()))
    # No index is committed before all chunks are there; the catalogs name the chunks that are complete
    assert not (dst / "train/index.json").exists() and not (dst / "val/index.json").exists()
    copied = set(chunks(read_tree(dst)))
    cataloged = {
        f"{split}/{name}"
        for split in ("train", "val")
        if (dst / split / catalog.CATALOG_FILE).exists()
        for name in catalog.loads((dst / split / catalog.CATALOG_FILE).read_bytes())["chunks"]
    }
    assert cataloged == copied and 2 <= len(copied) < 6
    # A chunk that was copied but not recorded (a crash before the checkpoint) is recognized by its hash
    recorded = next(iter(copied))
    split, name = recorded.split("/")
    entries = catalog.loads((dst / split / catalog.CATALOG_FILE).read_bytes())
    del entries["chunks"][name]
    (dst / split / catalog.CATALOG_FILE).write_bytes(catalog.dumps(entries))
    stats = stream_sync.sync(bucket, str(dst))
    assert stats["files"] == (6 - len(copied)) + 1 + 2 * 2
    assert chunks(read_tree(dst)) == chunks(read_tree(src))
    assert_loads(dst, "train")


def _break_uploads(monkeypatch, failures: dict[str, int], error: Exception) -> list[str]:
    """Let the first uploads of the chunks named in failures raise error; returns the log of all attempts."""
    upload, attempts = storage.upload_file, []

    def flaky(local_path, url, *args, **kwargs):
        name = url.rsplit("/", 1)[1]
        attempts.append(name)
        if attempts.count(name) <= failures.get(name, 0):
            raise error
        return upload(local_path, url, *args, **kwargs)

    monkeypatch.setattr(storage, "upload_file", flaky)
    monkeypatch.setattr(stream_sync, "CHUNK_RETRY_PAUSE_S", 0.0)
    return attempts


def test_a_broken_connection_is_retried(tmp_path, bucket, monkeypatch):
    """Ensure that a chunk whose connection breaks is copied again and the sync completes."""
    src = make_stream(tmp_path / "src", big=False)
    name = sorted(chunks(read_tree(src)))[0].split("/")[1]
    closed = ConnectionClosedError(endpoint_url="https://r2.test")
    attempts = _break_uploads(monkeypatch, {name: stream_sync.CHUNK_ATTEMPTS - 1}, closed)
    stream_sync.sync(str(src), bucket, splits=["train"])
    assert attempts.count(name) == stream_sync.CHUNK_ATTEMPTS
    dst = tmp_path / "dst"
    stream_sync.sync(bucket, str(dst))
    assert_loads(dst, "train")


@pytest.mark.parametrize(
    "error, tries",
    [
        (ConnectionClosedError(endpoint_url="https://r2.test"), stream_sync.CHUNK_ATTEMPTS),
        (NoCredentialsError(), 1),
    ],
)
def test_a_lasting_error_ends_the_sync(tmp_path, bucket, monkeypatch, error, tries):
    """Ensure that a connection that stays broken ends the sync after its attempts, and another error at once."""
    src = make_stream(tmp_path / "src", big=False)
    names = [rel.split("/")[1] for rel in sorted(chunks(read_tree(src))) if rel.startswith("train/")]
    attempts = _break_uploads(monkeypatch, dict.fromkeys(names, 99), error)
    with pytest.raises(type(error)):
        stream_sync.sync(str(src), bucket, splits=["train"], workers=1)
    assert attempts == names[:1] * tries


def test_workers_and_request_attempts_reach_the_client(tmp_path, bucket, monkeypatch):
    """Ensure that the default number of workers depends on the direction, that workers and --workers override it, and
    that only the sync raises the attempts per request."""
    clients, s3_client = [], storage.s3_client

    def spy(**kwargs):
        clients.append(s3_client(**kwargs))
        return clients[-1]

    monkeypatch.setattr(storage, "s3_client", spy)
    src = make_stream(tmp_path / "src", big=False)
    stream_sync.sync(str(src), bucket)
    stream_sync.sync(bucket, str(tmp_path / "dst"))
    stream_sync.sync(str(src), bucket, workers=2)
    assert stream_sync.main([bucket, str(tmp_path / "dst"), "--workers", "3"]) == stream_sync.EXIT_DONE
    configs = [client.meta.config for client in clients]
    assert [config.max_pool_connections for config in configs] == [workers * 4 + 4 for workers in (4, 16, 2, 3)]
    assert {config.retries["total_max_attempts"] for config in configs} == {stream_sync.REQUEST_ATTEMPTS}
    assert "total_max_attempts" not in (s3_client().meta.config.retries or {})


def test_a_corrupt_chunk_is_not_kept(tmp_path, bucket):
    """Ensure that a chunk whose transferred content does not match its catalog entry fails and is removed again."""
    src = make_stream(tmp_path / "src", big=False)
    stream_sync.sync(str(src), bucket)
    bucket_name, key = storage.split_url(storage.join(bucket, "val/chunk-0-1.bin"))
    storage.s3_client().put_object(Bucket=bucket_name, Key=key, Body=b"x" * 4000)
    dst = tmp_path / "dst"
    assert stream_sync.main([bucket, str(dst)]) == stream_sync.EXIT_FAILED
    assert not (dst / "val/chunk-0-1.bin").exists() and not (dst / "val/index.json").exists()
    # Uploaded again from the intact local copy, the bucket matches its catalog
    storage.s3_client().delete_object(Bucket=bucket_name, Key=key)
    assert stream_sync.sync(str(src), bucket)["files"] == 1
    assert stream_sync.main([bucket, str(dst)]) == stream_sync.EXIT_DONE


def test_commit_order(tmp_path, bucket, monkeypatch):
    """Ensure that the chunks are written first and index.json last, after the catalog and the target counts."""
    src = make_stream(tmp_path / "src", big=False)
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
    assert last_chunk < position["build_config.yaml"]
    for split in ("train", "val"):
        assert position["build_config.yaml"] < position[f"{split}/catalog.json"]
        catalog_at, counts_at = position[f"{split}/catalog.json"], position[f"{split}/target_counts.pt"]
        assert catalog_at < counts_at < position[f"{split}/index.json"]


def test_progress_for_expmgr(tmp_path, bucket, monkeypatch):
    """Ensure that the sync started as an expmgr job writes its progress (bytes copied of all) to EXPMGR_PROGRESS."""
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(progress))
    src = make_stream(tmp_path / "src", big=False)
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_DONE
    state = json.loads(progress.read_text())
    assert state["unit"] == "bytes" and state["phase"] == "metadata" and state["safe_to_cancel"] is True
    assert state["total"] > 0 and state["done"] == state["total"]
    assert not (tmp_path / "progress.json.tmp").exists()


def test_no_secret_in_logs(tmp_path, bucket, capsys, caplog):
    """Ensure that neither the logs nor the written files hold the secret of the credentials."""
    secret = os.environ["AWS_SECRET_ACCESS_KEY"]
    caplog.set_level(logging.DEBUG)
    src = make_stream(tmp_path / "src", big=False)
    assert stream_sync.main([str(src), bucket, "--dry-run"]) == stream_sync.EXIT_DONE
    assert storage.list_files(bucket) == {}
    assert stream_sync.main([str(src), bucket]) == stream_sync.EXIT_DONE
    assert stream_sync.main([str(src), "s3://no-such-bucket/x"]) == stream_sync.EXIT_FAILED
    assert stream_sync.main([str(tmp_path / "missing"), bucket]) == stream_sync.EXIT_REFUSED
    out = capsys.readouterr()
    assert caplog.text and secret not in caplog.text + out.out + out.err
    assert secret not in json.dumps(catalog.loads(storage.read_bytes(storage.join(bucket, "val", "catalog.json"))))


def test_subsets_by_chunk(tmp_path, bucket):
    """Ensure that --chunks copies the named chunks, a bare filename in every split and split/filename in that one."""
    src = make_stream(tmp_path / "src", big=False)
    assert stream_sync.main([str(src), bucket, "--chunks", "chunk-0-1.bin", "train/chunk-0-3.bin"]) == 0
    assert remote_chunks(bucket) == {"train/chunk-0-1.bin", "val/chunk-0-1.bin", "train/chunk-0-3.bin"}
    assert stream_sync.main([str(src), bucket, "--parts", "1", "--chunks", "val/chunk-0-1.bin"]) == 0
    assert remote_chunks(bucket) == {"train/chunk-0-0.bin", "val/chunk-0-0.bin"} | {
        "train/chunk-0-1.bin",
        "val/chunk-0-1.bin",
        "train/chunk-0-3.bin",
    }


def test_copies_get_identical_catalogs_and_keep_their_history(tmp_path, bucket):
    """Ensure that a full copy has the source's catalog byte for byte (dataset, builds) and no catalog history."""
    src = make_stream(tmp_path / "src", big=False)
    build = {"commit": "c", "build_config_sha256": "h", "sources": [], "built_at": "t", "host": "local"}
    for split in ("train", "val"):
        cat = catalog.loads((src / split / catalog.CATALOG_FILE).read_bytes())
        cat["dataset"] = {"id": "toy/v1", "terms": {"license": "L"}}
        cat["builds"] = {"b1": build, "unused": build}
        for entry in cat["chunks"].values():
            entry["build"] = "b1"
        catalog.save_at(cat, str(src), split)
    assert (src / "val" / catalog.HISTORY_DIR).is_dir()
    stream_sync.sync(str(src), bucket)
    assert not any(catalog.HISTORY_DIR in rel for rel in storage.list_files(bucket))
    for split in ("train", "val"):
        remote = catalog.loads(storage.read_bytes(storage.join(bucket, split, catalog.CATALOG_FILE)))
        assert remote["dataset"] == {"id": "toy/v1", "terms": {"license": "L"}} and remote["builds"] == {"b1": build}


def _remove_fixture(tmp_path, bucket):
    src = make_stream(tmp_path / "src", big=False)
    state = {"parts_done": [1, 2], "totals": {"train": {"items": 8, "chunks": 4, "bytes": 0}}}
    (src / "build_state.json").write_text(json.dumps(state))
    stream_sync.sync(str(src), bucket, groups=["2"])
    return src


def test_remove_deletes_chunks_and_rewrites_the_copy(tmp_path, bucket):
    """Ensure that remove deletes the selected chunks held elsewhere and regenerates catalog, index and counts."""
    src = _remove_fixture(tmp_path, bucket)
    old_catalog = (src / "train" / catalog.CATALOG_FILE).read_bytes()
    result = stream_sync.remove(str(src), groups=["2"], splits=["train"], others=[(bucket, None)])
    assert result["removed"] == {"train": ["chunk-0-2.bin", "chunk-0-3.bin"]} and result["last_copies"] == []
    assert set(chunks(read_tree(src))) == CHUNKS - {"train/chunk-0-2.bin", "train/chunk-0-3.bin"}
    entries = catalog.loads((src / "train" / catalog.CATALOG_FILE).read_bytes())["chunks"]
    assert set(entries) == {"chunk-0-0.bin", "chunk-0-1.bin"}
    assert_loads(src, "train")
    assert len(StreamingDataset(input_dir=str(src / "train"))) == 4
    history = src / "train" / catalog.HISTORY_DIR / f"{hashlib.sha256(old_catalog).hexdigest()}.json"
    assert history.read_bytes() == old_catalog
    # The bookkeeping's totals follow the index; a sync brings the chunks back
    totals = json.loads((src / "build_state.json").read_text())["totals"]
    assert totals == {"train": {"items": 4, "chunks": 2, "bytes": sum(e["bytes"] for e in entries.values())}}
    stream_sync.sync(bucket, str(src), splits=["train"])
    assert set(chunks(read_tree(src))) == CHUNKS


def test_remove_refuses_the_last_copy(tmp_path, bucket):
    """Ensure that remove refuses chunks no other copy holds (by name and hash) unless the last copy may go."""
    src = _remove_fixture(tmp_path, bucket)
    before = read_tree(src)
    with pytest.raises(stream_sync.Refused, match="2 chunks .* no other copy, e.g. train/chunk-0-0.bin.*data.sync"):
        stream_sync.remove(str(src), splits=["train"], others=[(bucket, None)])
    assert read_tree(src) == before
    dry = stream_sync.remove(str(src), splits=["train"], others=[(bucket, None)], allow_last_copy=True, dry_run=True)
    assert dry["last_copies"] == ["train/chunk-0-0.bin", "train/chunk-0-1.bin"] and read_tree(src) == before
    # All chunks of val, one of them only here: the split keeps only its catalog
    stream_sync.remove(str(src), splits=["val"], others=[(bucket, None)], allow_last_copy=True)
    assert not (src / "val" / "index.json").exists() and not (src / "val" / "target_counts.pt").exists()
    assert catalog.loads((src / "val" / catalog.CATALOG_FILE).read_bytes())["chunks"] == {}
    # A copy that cannot be read holds nothing
    result = stream_sync.remove(str(src), chunks=["train/chunk-0-2.bin"], others=[("s3://no-such-bucket/x", None)],
                                dry_run=True, allow_last_copy=True)  # fmt: skip
    assert result["unreadable"] == ["s3://no-such-bucket/x"] and result["last_copies"] == ["train/chunk-0-2.bin"]


def test_remove_from_the_bucket(tmp_path, bucket):
    """Ensure that remove works on an s3:// copy, with the local copy as the other one."""
    src = _remove_fixture(tmp_path, bucket)
    stream_sync.remove(bucket, chunks=["val/chunk-0-1.bin"], others=[(str(src), None)])
    assert remote_chunks(bucket) == {"train/chunk-0-2.bin", "train/chunk-0-3.bin"}
    assert not storage.exists(storage.join(bucket, "val", "index.json"))


def test_only_the_catalog_a_sync_replaces_goes_into_the_history(tmp_path, bucket, monkeypatch):
    """Ensure that a sync keeps the committed catalog it started from in the history, and none of its checkpoints."""
    src = make_stream(tmp_path / "src", big=False)
    dst = tmp_path / "dst"
    stream_sync.sync(str(src), bucket, groups=["1"])
    stream_sync.sync(bucket, str(dst))
    started = (dst / "train" / catalog.CATALOG_FILE).read_bytes()
    assert not (dst / "train" / catalog.HISTORY_DIR).exists()
    stream_sync.sync(str(src), bucket)
    # A checkpoint after every chunk; cancelled after the first, then resumed
    monkeypatch.setattr(stream_sync, "CHECKPOINT_FILES", 1)
    stop, done = threading.Event(), []

    def on_progress(state):
        done.append(state)
        stop.set()

    with pytest.raises(stream_sync.Cancelled):
        stream_sync.sync(bucket, str(dst), splits=["train"], workers=1, stop=stop, on_progress=on_progress)
    stream_sync.sync(bucket, str(dst), splits=["train"], workers=1)
    history = dst / "train" / catalog.HISTORY_DIR
    assert [p.read_bytes() for p in history.iterdir()] == [started]
    assert (dst / "train" / catalog.CATALOG_FILE).read_bytes() != started
