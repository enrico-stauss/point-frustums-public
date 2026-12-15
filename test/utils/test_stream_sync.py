import json
import logging
import os
import re
import threading

import pytest
import torch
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


def test_subsets_by_split_and_part_in_both_directions(tmp_path, bucket):
    """Ensure that --splits and --parts copy only the chunks with that split and part tag, up and down."""
    src = make_stream(tmp_path / "src")
    stream_sync.sync(str(src), bucket, splits=["val"], parts=["1"])
    assert remote_chunks(bucket) == {"val/chunk-0-0.bin"}
    stream_sync.sync(str(src), bucket, parts=["2"])
    part_2 = {"val/chunk-0-1.bin", "train/chunk-0-2.bin", "train/chunk-0-3.bin"}
    assert remote_chunks(bucket) == {"val/chunk-0-0.bin"} | part_2
    val = catalog.loads(storage.read_bytes(storage.join(bucket, "val", catalog.CATALOG_FILE)))
    assert set(val["chunks"]) == {"chunk-0-0.bin", "chunk-0-1.bin"}

    down = tmp_path / "down"
    stream_sync.sync(bucket, str(down), parts=["2"], splits=["train"])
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
    stream_sync.sync(bucket, str(src), parts=["2"])
    assert set(chunks(read_tree(src))) == CHUNKS
    assert_loads(src, "train")


def test_conflict_is_refused(tmp_path, bucket):
    """Ensure that a chunk of the same name with another hash in the destination refuses the sync before any copy."""
    stream_sync.sync(str(make_stream(tmp_path / "other", seed=7)), bucket, splits=["val"], parts=["1"])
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
