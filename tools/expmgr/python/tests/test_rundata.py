"""The run's record of the datasets it trains on (store meta `datasets`), found from the config's data block."""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.rundata import datasets_record  # noqa: E402
from test_expmgr import launch, rows  # noqa: E402
from toy import EXPMGR_LOGGER  # noqa: E402


def toy_stream(root, splits=("train", "val"), descriptor=True) -> dict[str, str]:
    """A litdata stream directory with an index.json per split (and its descriptor); the fingerprints of its splits"""
    fingerprints = {}
    for split in splits:
        os.makedirs(root / split, exist_ok=True)
        index = json.dumps({"chunks": [{"chunk_size": 3}], "split": split}).encode()
        (root / split / "index.json").write_bytes(index)
        fingerprints[split] = f"sha1:{hashlib.sha1(index).hexdigest()}"
    if descriptor:
        location = {"id": "local", "kind": "local", "uri": str(root), "status": "ok"}
        (root / "dataset.json").write_text(json.dumps({"schema": "expmgr.dataset/1", "id": "toy/v1",
                                                       "streams": [{"id": "lidar", "locations": [location]}]}))  # fmt: skip
    return fingerprints


def test_the_streams_of_the_data_block_are_recorded(tmp_path):
    fingerprints = toy_stream(tmp_path / "stream")
    toy_stream(tmp_path / "other", descriptor=False)
    (tmp_path / "raw").mkdir()
    config = f"""
model: {{init_args: {{path: {tmp_path / "stream"}}}}}
data:
  init_args:
    stream: stream
    raw: {tmp_path / "raw"}
    remote: s3://bucket/stream
    nested: [{{again: {tmp_path / "stream"}}}, other]
"""
    record = datasets_record(config, cwd=str(tmp_path))
    assert record == [
        {"id": "toy/v1", "stream": "lidar", "uri": str(tmp_path / "stream"), "splits": fingerprints, "weight": 0.5},
        # Without a descriptor naming it: the server resolves it by fingerprint
        {"id": None, "stream": None, "uri": str(tmp_path / "other"), "splits": fingerprints, "weight": 0.5},
    ]
    assert datasets_record("data: {init_args: {stream: nowhere}}", cwd=str(tmp_path)) == []
    assert datasets_record(None) == [] and datasets_record("trainer: {}") == []


def test_the_launch_records_the_datasets_and_a_resume_keeps_them(tmp_path):
    stream = tmp_path / "stream"
    fingerprints = toy_stream(stream, splits=("train",))
    proc, run_dir, db = launch(tmp_path, max_epochs=2, fail_at_step=12, loggers=EXPMGR_LOGGER, stream=str(stream))
    assert proc.returncode != 0
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["datasets"] == [
        {"id": "toy/v1", "stream": "lidar", "uri": str(stream), "splits": fingerprints, "weight": 1.0}
    ]

    # The stream grew before the resume: the record of the first start stays, the change is an event
    grown = toy_stream(stream, splits=("train", "val"))
    version = os.path.join(run_dir, "lightning_logs", "version_0", "checkpoints")
    ckpt = os.path.join(version, os.listdir(version)[0])
    proc, _, db = launch(tmp_path, max_epochs=2, loggers=EXPMGR_LOGGER, stream=str(stream), env={"EXPMGR_RESUME": ckpt})
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads(rows(db, "SELECT value FROM meta WHERE key = 'datasets'")[0][0])[0]["splits"] == fingerprints
    (changed,) = rows(db, "SELECT data FROM events WHERE kind = 'datasets_changed'")
    assert json.loads(changed[0])["datasets"][0]["splits"] == grown


def test_a_run_without_streams_records_nothing(tmp_path):
    proc, _, db = launch(tmp_path, max_epochs=1, loggers=EXPMGR_LOGGER)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert rows(db, "SELECT COUNT(*) FROM meta WHERE key = 'datasets'") == [(0,)]
