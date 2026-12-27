"""The run's record of the datasets it trains on (store meta `datasets`): declared, or found in the config's data block."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.rundata import files_fingerprint, litdata_datasets, record_datasets  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402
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


def write_files(root, files: dict[str, str]):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, newline="\n")  # the same bytes on Windows


# A training loop that has nothing but the store: these imports would fail
WITHOUT_A_FRAMEWORK = """
import sys
sys.modules.update(dict.fromkeys(("torch", "lightning", "pytorch_lightning", "yaml")))
from expmgr.rundata import files_fingerprint, record_datasets
from expmgr.store import MetricsStore
store = MetricsStore(sys.argv[1])
record_datasets(store, [{"id": "toy/files", "splits": {"train": files_fingerprint(sys.argv[2], ["train.txt"])}}], 7, 1)
store.close()
"""


def test_any_loop_declares_its_datasets(tmp_path):
    """Ensure that a loop without a framework records its datasets, once, and a change of the data as an event."""
    db, root = str(tmp_path / "metrics.db"), tmp_path / "data"

    def train():
        env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE))
        subprocess.run([sys.executable, "-P", "-c", WITHOUT_A_FRAMEWORK, db, str(root)], env=env, check=True)

    write_files(root, {"train.txt": "000000"})
    train()
    train()
    first = json.loads(rows(db, "SELECT value FROM meta WHERE key = 'datasets'")[0][0])
    splits = {"train": files_fingerprint(str(root), ["train.txt"])}
    assert first == [{"id": "toy/files", "stream": None, "uri": None, "splits": splits, "weight": 1.0}]
    assert rows(db, "SELECT COUNT(*) FROM events") == [(0,)], "the same data is no change"
    write_files(root, {"train.txt": "000001"})
    train()
    assert json.loads(rows(db, "SELECT value FROM meta WHERE key = 'datasets'")[0][0]) == first
    ((step, epoch, changed),) = rows(db, "SELECT step, epoch, data FROM events WHERE kind = 'datasets_changed'")
    assert (step, epoch) == (7, 1)
    assert json.loads(changed)["datasets"][0]["splits"] == {"train": files_fingerprint(str(root), ["train.txt"])}


ENTRY = {"id": "toy/files", "splits": {"train": "sha256:00"}}


@pytest.mark.parametrize(
    "entries, message",
    [
        (["toy/files"], r"datasets\[0\]: an entry is a dict"),
        ([ENTRY, {**ENTRY, "name": "x"}], r"datasets\[1\]: unknown key name"),
        ([{"splits": ENTRY["splits"]}], r"datasets\[0\]: an entry names its dataset by an id or a uri"),
        ([{**ENTRY, "id": 3}], "id is a non-empty string, not 3"),
        ([{"id": "toy/files"}], r"splits is \{split: fingerprint\}"),
        ([{**ENTRY, "splits": {"train": "00"}}], 'fingerprints like "sha256:<hex>"'),
        ([{**ENTRY, "weight": 0}], "weight is a number above 0, not 0"),
        ([{**ENTRY, "weight": True}], "weight is a number above 0, not True"),
        ([{**ENTRY, "chunks": {"val": []}}], "chunks is"),
        ([ENTRY, {**ENTRY, "weight": 0.5}], "some entries have a weight and some have none"),
    ],
)
def test_an_entry_that_cannot_be_recorded_is_named(tmp_path, entries, message):
    """Ensure that a wrong entry is refused by its position, with what is expected, and that nothing is written."""
    store = MetricsStore(str(tmp_path / "metrics.db"))
    with pytest.raises(ValueError, match=message):
        record_datasets(store, entries)
    assert store.get_meta("datasets") is None


def test_the_fingerprint_of_files_is_their_content(tmp_path):
    """Ensure that the fingerprint depends on the names and the content of the files, not on their order or the root."""
    files = {"train.txt": "0\n1", "label_2/0.txt": "Car 1", "label_2/1.txt": "Car 2"}
    write_files(tmp_path / "a", files)
    write_files(tmp_path / "b" / "copy", files)
    lines = "\n".join(f"{name} {hashlib.sha256(files[name].encode()).hexdigest()}" for name in sorted(files))
    fingerprint = files_fingerprint(str(tmp_path / "a"), files)
    assert fingerprint == "sha256:" + hashlib.sha256(lines.encode()).hexdigest()
    absolute = [str(tmp_path / "b" / "copy" / name) for name in reversed(files)]
    assert files_fingerprint(str(tmp_path / "b" / "copy"), absolute) == fingerprint

    write_files(tmp_path / "b" / "copy", {"label_2/1.txt": "Car 3"})
    assert files_fingerprint(str(tmp_path / "b" / "copy"), files) != fingerprint
    assert files_fingerprint(str(tmp_path / "a"), ["train.txt", "label_2/0.txt"]) != fingerprint
    with pytest.raises(FileNotFoundError, match="label_2/2.txt is missing below the dataset's root"):
        files_fingerprint(str(tmp_path / "a"), ["label_2/2.txt"])
    for outside in (str(tmp_path / "b" / "copy" / "train.txt"), ".."):
        with pytest.raises(ValueError, match="is not below the dataset's root"):
            files_fingerprint(str(tmp_path / "a"), [outside])
    with pytest.raises(ValueError, match="no files given"):
        files_fingerprint(str(tmp_path / "a"), [])


def test_the_streams_of_the_data_block_are_found(tmp_path):
    """Ensure that every directory with litdata splits that the data block names is found once."""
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
    assert litdata_datasets(config, cwd=str(tmp_path)) == [
        {"id": "toy/v1", "stream": "lidar", "uri": str(tmp_path / "stream"), "splits": fingerprints, "chunks": {}},
        # Without a descriptor naming it: the server resolves it by fingerprint
        {"id": None, "stream": None, "uri": str(tmp_path / "other"), "splits": fingerprints, "chunks": {}},
    ]
    assert litdata_datasets("data: {init_args: {stream: nowhere}}", cwd=str(tmp_path)) == []
    assert litdata_datasets(None) == [] and litdata_datasets("trainer: {}") == []


def test_cataloged_splits_record_their_chunks(tmp_path):
    """Ensure that a split with a chunk catalog records its chunks and their fingerprint, or those of a selection."""
    stream = tmp_path / "stream"
    sha1 = toy_stream(stream, descriptor=False)
    chunks = {"b.bin": {"sha256": "2", "group": "6"}, "a.bin": {"sha256": "1", "group": None}}
    (stream / "train" / "catalog.json").write_text(json.dumps({"schema": 2, "chunks": chunks}))
    config = f"data: {{init_args: {{stream: {stream}}}}}"
    (entry,) = litdata_datasets(config)
    assert entry["chunks"] == {"train": [["a.bin", "1"], ["b.bin", "2"]]}
    assert entry["splits"] == {"train": "sha256:" + hashlib.sha256(b"a.bin 1\nb.bin 2").hexdigest(), "val": sha1["val"]}
    (entry,) = litdata_datasets(config, selected={str(stream): {"train": [["b.bin", "2"]]}})
    assert entry["chunks"] == {"train": [["b.bin", "2"]]}
    assert entry["splits"]["train"] == "sha256:" + hashlib.sha256(b"b.bin 2").hexdigest()


def test_the_record_of_litdata_streams_keeps_its_form(tmp_path):
    """Ensure that a run recorded before datasets could be declared sees no change of its data when it resumes."""
    sha1 = toy_stream(tmp_path / "a", splits=("train",))["train"]
    toy_stream(tmp_path / "b", splits=("train",), descriptor=False)
    (tmp_path / "b" / "train" / "catalog.json").write_text(json.dumps({"chunks": {"a.bin": {"sha256": "1"}}}))
    store = MetricsStore(str(tmp_path / "metrics.db"))
    record_datasets(store, litdata_datasets(f"data: [{tmp_path / 'a'}, {tmp_path / 'b'}]"))
    store.close()
    chunks = "sha256:" + hashlib.sha256(b"a.bin 1").hexdigest()
    uri_a, uri_b = (json.dumps(str(tmp_path / name)) for name in "ab")  # a Windows path has backslashes to escape
    assert rows(str(tmp_path / "metrics.db"), "SELECT value FROM meta WHERE key = 'datasets'") == [
        (
            f'[{{"id": "toy/v1", "stream": "lidar", "uri": {uri_a}, "splits": {{"train": "{sha1}"}}, "weight": 0.5}}, '
            f'{{"id": null, "stream": null, "uri": {uri_b}, "splits": {{"train": "{chunks}"}}, "weight": 0.5, '
            '"chunks": {"train": [["a.bin", "1"]]}}]',
        )
    ]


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


def test_a_declared_dataset_comes_before_the_streams_found(tmp_path):
    """Ensure that what the data module declares is recorded, and that a failing declaration does not end the training."""
    data = {"loggers": EXPMGR_LOGGER, "stream": str(tmp_path / "data"), "data": "toy.DeclaredData"}
    toy_stream(tmp_path / "data")
    proc, _, db = launch(tmp_path, max_epochs=1, **data)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "the datasets of the run are not recorded" in proc.stderr and "train.txt is missing" in proc.stderr
    assert rows(db, "SELECT COUNT(*) FROM meta WHERE key = 'datasets'") == [(0,)]

    write_files(tmp_path / "data", {"train.txt": "0\n1", "val.txt": "2"})
    (tmp_path / "second").mkdir()
    proc, _, db = launch(tmp_path / "second", max_epochs=1, **data)
    assert proc.returncode == 0, proc.stderr[-3000:]
    (entry,) = json.loads(rows(db, "SELECT value FROM meta WHERE key = 'datasets'")[0][0])
    assert (entry["id"], entry["uri"], sorted(entry["splits"])) == ("toy/files", None, ["train", "val"])


def test_a_run_without_streams_records_nothing(tmp_path):
    proc, _, db = launch(tmp_path, max_epochs=1, loggers=EXPMGR_LOGGER)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert rows(db, "SELECT COUNT(*) FROM meta WHERE key = 'datasets'") == [(0,)]
