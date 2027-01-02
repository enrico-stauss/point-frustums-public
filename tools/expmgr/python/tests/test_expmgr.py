import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.pointcloud import decode_points, encode_boxes, encode_points  # noqa: E402
from expmgr.store import SCHEMA_VERSION, MetricsStore  # noqa: E402
from toy import write_config  # noqa: E402


def rows(db: str, sql: str, *args):
    # Closed, not only committed (`with` on a connection): Windows does not replace a file that is open
    with contextlib.closing(sqlite3.connect(db)) as con:
        return con.execute(sql, args).fetchall()


def test_store_needs_no_framework(tmp_path):
    """A JAX or plain numpy loop writes the store: importing it pulls in neither torch nor Lightning"""
    blocked = ("torch", "lightning", "pytorch_lightning", "jax")
    code = (f"import sys\nfor n in {blocked!r}: sys.modules[n] = None\n"
            "from expmgr.store import MetricsStore\n"
            f"s = MetricsStore({str(tmp_path / 'm.db')!r}, flush_secs=0)\ns.add_scalars({{'loss': 1.0}}, 1)\ns.close()\n")  # fmt: skip
    env = {**os.environ, "PYTHONPATH": os.path.dirname(HERE)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    assert rows(str(tmp_path / "m.db"), "SELECT value FROM scalars") == [(1.0,)]


def test_store_buffers_until_flush_and_keeps_order(tmp_path):
    db = str(tmp_path / "m.db")
    store = MetricsStore(db, flush_secs=1e9)
    store.add_scalars({"a": 1.0, "b": float("nan")}, step=3)
    assert rows(db, "SELECT COUNT(*) FROM scalars") == [(0,)]  # buffered
    store.add_event("val_start", 3, 0)  # an event flushes the buffer first
    assert rows(db, "SELECT COUNT(*) FROM scalars") == [(2,)]
    assert rows(db, "SELECT value FROM scalars JOIN tags ON tags.id = tag_id WHERE name = 'b'") == [(None,)]
    store.set_meta("schedule", {"max_epochs": 2})
    assert json.loads(rows(db, "SELECT value FROM meta WHERE key = 'schedule'")[0][0]) == {"max_epochs": 2}
    store.close()
    # Reopening keeps the tag ids
    store = MetricsStore(db)
    store.add_scalars({"a": 2.0}, step=4)
    store.close()
    assert rows(db, "SELECT COUNT(DISTINCT tag_id) FROM scalars") == [(2,)]


def test_a_metric_says_which_direction_is_better(tmp_path):
    """Ensure that directions add up over calls and launches, and that another word is refused and changes nothing."""
    from expmgr.lightning import ExpmgrLogger

    db = str(tmp_path / "metrics.db")
    store = MetricsStore(db)
    store.define_metrics({"val/loss": "max", "val/acc": "max"})
    store.close()
    logger = ExpmgrLogger(path=db)
    logger.define_metrics({"val/loss": "min"})
    with pytest.raises(ValueError, match="val/f1"):
        logger.define_metrics({"val/f1": "higher"})
    assert logger.experiment.get_meta("metrics_better") == {"val/loss": "min", "val/acc": "max"}
    logger.experiment.close()


def test_store_of_a_newer_expmgr_is_refused_and_unchanged(tmp_path):
    """Ensure that a store with a higher schema version is not opened for writing, and one without a version is."""
    db = str(tmp_path / "m.db")
    MetricsStore(db).close()
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),))
        con.execute("DROP TABLE images")  # opening it for writing would create the table again
        con.commit()
    with pytest.raises(RuntimeError, match="use the newer expmgr"):
        MetricsStore(db)
    assert rows(db, "SELECT value FROM meta WHERE key = 'schema_version'") == [(str(SCHEMA_VERSION + 1),)]
    assert rows(db, "SELECT COUNT(*) FROM sqlite_master WHERE name = 'images'") == [(0,)]
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("DELETE FROM meta WHERE key = 'schema_version'")
        con.commit()
    MetricsStore(db).close()
    assert rows(db, "SELECT value FROM meta WHERE key = 'schema_version'") == [(str(SCHEMA_VERSION),)]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs sqlite3.Connection.setconfig")
def test_refusing_the_store_of_a_newer_expmgr_leaves_its_wal(tmp_path):
    """Ensure that the last changes of a newer training that crashed are not moved from the `-wal` into the file."""
    live, db = str(tmp_path / "live.db"), str(tmp_path / "m.db")
    MetricsStore(live).close()
    with contextlib.closing(sqlite3.connect(live)) as con:
        con.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),))
        con.commit()
        for suffix in ("", "-wal"):
            shutil.copyfile(live + suffix, db + suffix)

    def content() -> list[bytes]:
        return [(tmp_path / name).read_bytes() for name in ("m.db", "m.db-wal")]

    before = content()
    assert before[1], "the change is not in the -wal"
    with pytest.raises(RuntimeError, match="use the newer expmgr"):
        MetricsStore(db)
    assert content() == before


def test_importer_does_not_replace_the_store_of_a_newer_expmgr(tmp_path, capsys):
    """Ensure that a re-import refuses a store with a higher schema version, whose rendered frames it would lose."""
    from torch.utils.tensorboard import SummaryWriter

    from expmgr.importer import main

    writer = SummaryWriter(str(tmp_path / "logs" / "runC" / "lightning_logs" / "version_0"))
    writer.add_scalar("loss", 1.0, 1)
    writer.close()
    argv = ["--logs", str(tmp_path / "logs"), "--out", str(tmp_path / "imported")]
    assert main(argv) == 0
    db = str(tmp_path / "imported" / "runC" / "metrics.db")
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),))
        con.commit()
    capsys.readouterr()
    assert main(argv) == 0
    assert "use the newer expmgr" in json.loads(capsys.readouterr().out)[0]["error"]
    assert rows(db, "SELECT value FROM meta WHERE key = 'schema_version'") == [(str(SCHEMA_VERSION + 1),)]


def test_pointcloud_roundtrip_and_subsampling():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-100, 100, size=(5000, 3)).astype(np.float32)
    xyz[0] = [500, 0, 0]  # outside of the int16 range: dropped
    intensity = rng.uniform(0, 255, size=5000)
    blob, n = encode_points(xyz, intensity, max_points=100000)
    assert n == 4999
    decoded = decode_points(blob)
    assert np.abs(decoded[:, :3] - xyz[1:]).max() <= 0.0051
    blob, n = encode_points(xyz, None, max_points=1000)
    assert n == 1000 and len(decode_points(blob)) == 1000
    boxes = encode_boxes(np.zeros((2, 8, 3)) + 1.234, [3, 1], [0.91234, 0.5])
    assert boxes[0] == {"c": 3, "k": [123] * 24, "s": 0.912}


def test_pointcloud_default_bytes_are_unchanged_and_channels_are_stored():
    import zlib

    rng = np.random.default_rng(1)
    xyz = rng.uniform(-50, 50, size=(300, 3)).astype(np.float32)
    values = rng.uniform(0, 255, size=(300, 3)).astype(np.float32)
    # The records before the named channels: x, y, z int16 cm, intensity uint8, pad
    legacy = np.zeros(300, dtype=[("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("i", "u1"), ("pad", "u1")])
    q = np.round(xyz * 100).astype(np.int16)
    legacy["x"], legacy["y"], legacy["z"], legacy["i"] = q[:, 0], q[:, 1], q[:, 2], values[:, 0].astype(np.uint8)
    assert encode_points(xyz, values[:, 0], 1000)[0] == zlib.compress(legacy.tobytes(), level=6)
    assert encode_points(xyz, values[:, :1], 1000)[0] == zlib.compress(legacy.tobytes(), level=6)
    legacy["i"] = 0
    assert encode_points(xyz, None, 1000)[0] == zlib.compress(legacy.tobytes(), level=6)
    # Two channels fill the pad byte, three need one: records of 8 and 10 bytes
    for n_channels, size in ((2, 8), (3, 10)):
        blob, n = encode_points(xyz, values[:, :n_channels], 1000)
        assert len(zlib.decompress(blob)) == n * size
        decoded = decode_points(blob, n_channels)
        assert decoded.shape == (300, 3 + n_channels)
        assert np.array_equal(decoded[:, 3:], values[:, :n_channels].astype(np.uint8))


def launch(tmp_path, env: dict | None = None, **kwargs):
    run_dir = str(tmp_path / "run")
    config = write_config(str(tmp_path / "experiment.yaml"), run_dir, **kwargs)
    env = dict(
        os.environ,
        **(env or {}),
        EXPMGR_RUN_DIR=run_dir,
        EXPMGR_HEARTBEAT_SECS="0",
        EXPMGR_FLUSH_SECS="0",
        PYTHONPATH=os.pathsep.join([os.path.dirname(HERE), HERE]),
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-m", "expmgr.launch", "fit", "--config", config],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return proc, run_dir, os.path.join(run_dir, "metrics.db")


def test_launch_end_to_end(tmp_path):
    proc, run_dir, db = launch(tmp_path, max_epochs=2)
    assert proc.returncode == 0, proc.stderr[-3000:]
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["status"] == "finished" and meta["exit_code"] == 0
    assert meta["schedule"]["max_epochs"] == 2 and meta["schedule"]["num_training_batches"] == 8
    assert "toy.ToyModel" in meta["config"]
    assert meta["executor"] == {"name": "local", "accelerator": "cpu", "gpus": 0, "gpu_name": None}
    kinds = [k for (k,) in rows(db, "SELECT kind FROM events ORDER BY rowid")]
    assert kinds[0] == "fit_start" and kinds[-1] == "fit_end" and kinds.count("val_end") == 2
    tags = {t for (t,) in rows(db, "SELECT name FROM tags")}
    assert {"Loss/sum/train", "Loss/sum/val", "Metric/NDS/val", "epoch"} <= tags
    assert rows(db, "SELECT MAX(step) FROM progress WHERE phase = 'train'")[0][0] == 16
    # The TensorBoard logger was redirected into the run directory, next to the metrics store
    assert os.path.isdir(os.path.join(run_dir, "lightning_logs", "version_0"))
    assert not os.path.exists("/nonexistent")


def test_launch_records_the_host(tmp_path):
    """Ensure that a run launched on a host records its alias, driver and CUDA toolkit in the run meta `executor`."""
    host = {
        "EXPMGR_EXECUTOR": "gpu1",
        "EXPMGR_HOST_ALIAS": "gpu1",
        "EXPMGR_GPU_DRIVER": "550.54",
        "EXPMGR_CUDA": "12.4",
    }
    proc, _, db = launch(tmp_path, env=host, max_epochs=1)
    assert proc.returncode == 0, proc.stderr[-3000:]
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["executor"] == {"name": "gpu1", "accelerator": "cpu", "gpus": 0, "gpu_name": None, "host_alias": "gpu1",
                                "driver": "550.54", "cuda": "12.4"}  # fmt: skip


def test_launch_failure_is_recorded(tmp_path):
    proc, _, db = launch(tmp_path, max_epochs=1, fail_at_step=3)
    assert proc.returncode != 0
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["status"] == "failed" and meta["exit_code"] != 0
    (data,) = rows(db, "SELECT data FROM events WHERE kind = 'exception'")[0]
    assert "toy failure" in json.loads(data)["message"]


def test_resume_continues_in_the_version_directory(tmp_path):
    # A training that dies in its second epoch, after the checkpoint of the first
    proc, run_dir, db = launch(tmp_path, max_epochs=2, fail_at_step=12)
    assert proc.returncode != 0
    version = os.path.join(run_dir, "lightning_logs", "version_0")
    (ckpt,) = [os.path.join(version, "checkpoints", f) for f in os.listdir(os.path.join(version, "checkpoints"))]
    assert rows(db, "SELECT MAX(step) FROM progress")[0][0] > 8
    # The newest checkpoint was cut off by the crash: the launcher falls back to the newest one that loads
    broken = os.path.join(version, "checkpoints", "last.ckpt")
    with open(broken, "wb") as fp:
        fp.write(b"PK\x03\x04 truncated")
    os.utime(broken, (os.path.getmtime(ckpt) + 10, os.path.getmtime(ckpt) + 10))

    proc, _, db = launch(tmp_path, max_epochs=2, env={"EXPMGR_RESUME": broken})
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "unusable checkpoints skipped" in proc.stderr
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["status"] == "finished" and meta["exit_code"] == 0
    (data,) = rows(db, "SELECT data FROM events WHERE kind = 'resume'")[0]
    assert json.loads(data)["checkpoint"] == os.path.relpath(ckpt, run_dir)
    # Same version directory (no version_1), and every training step logged once
    assert sorted(os.listdir(os.path.join(run_dir, "lightning_logs"))) == ["version_0"]
    steps = [
        s
        for (s,) in rows(
            db, "SELECT step FROM scalars JOIN tags ON tags.id = tag_id WHERE name = 'Loss/sum/train' ORDER BY step"
        )
    ]
    assert steps == sorted(set(steps)) and steps[-1] == 15  # logged every second step
    assert rows(db, "SELECT COUNT(*) FROM progress WHERE phase = 'train' AND step = 12")[0][0] == 1


def test_importer_merges_resumed_versions(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    logs = tmp_path / "training_logs"
    for version, steps in [(0, range(0, 100, 10)), (1, range(50, 120, 10))]:
        directory = logs / "runA" / "lightning_logs" / f"version_{version}"
        writer = SummaryWriter(str(directory))
        for step in steps:
            writer.add_scalar("Loss/sum/train", version * 1000 + step, step)
            writer.add_scalar("epoch", step // 40, step)
        writer.close()
        (directory / "config.yaml").write_text("trainer:\n  max_epochs: 3\n  log_every_n_steps: 10\n")
    from expmgr.importer import main

    assert main(["--logs", str(logs), "--out", str(tmp_path / "imported")]) == 0
    db = str(tmp_path / "imported" / "runA" / "metrics.db")
    values = rows(db, "SELECT step, value FROM scalars JOIN tags ON tags.id = tag_id WHERE name = 'Loss/sum/train' "
                      "ORDER BY step")  # fmt: skip
    assert [s for s, _ in values] == list(range(0, 120, 10))
    assert all(v == (s if s < 50 else 1000 + s) for s, v in values)
    assert rows(db, "SELECT COUNT(*) FROM progress")[0][0] == 12
    meta = dict(rows(db, "SELECT key, value FROM meta"))
    assert json.loads(meta["schedule"])["max_epochs"] == 3 and json.loads(meta["status"]) == "imported"
    # --if-changed skips the unchanged run
    assert main(["--logs", str(logs), "--out", str(tmp_path / "imported"), "--if-changed"]) == 0
    # A re-import keeps what jobs made from checkpoints (it exists only in the store)
    from expmgr.store import MetricsStore

    store = MetricsStore(db)
    store.add_pointcloud(tag="val/1", step=5, epoch=0, source="checkpoint:last.ckpt", sample=None, n_points=1,
                         meta={}, points=b"x" * 8, boxes={})  # fmt: skip
    store.add_artifact("toy/table@v1", 5, "a", None, b"x")
    store.close()
    assert main(["--logs", str(logs), "--out", str(tmp_path / "imported")]) == 0
    assert rows(db, "SELECT tag, source FROM pointclouds") == [("val/1", "checkpoint:last.ckpt")]
    assert rows(db, "SELECT id, key, data FROM artifacts") == [(1, "a", b"x")]
    assert rows(db, "PRAGMA journal_mode")[0][0] == "delete"


def test_importer_marks_validation_ends_by_the_given_tags(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    from expmgr.importer import main

    logs = tmp_path / "training_logs"
    directory = logs / "runB" / "lightning_logs" / "version_0"
    writer = SummaryWriter(str(directory))
    for step in range(0, 100, 10):
        writer.add_scalar("loss", step, step)
        if step % 40 == 30:
            writer.add_scalar("val/acc", 0.5, step)
    writer.close()
    out = tmp_path / "imported"
    db = str(out / "runB" / "metrics.db")
    ends = lambda: [s for (s,) in rows(db, "SELECT step FROM events WHERE kind = 'val_end' ORDER BY step")]  # noqa: E731
    # None of the default tags: no validation ends
    assert main(["--logs", str(logs), "--out", str(out)]) == 0
    assert ends() == []
    # The first of the given tags the run has
    assert main(["--logs", str(logs), "--out", str(out), "--val-tag", "Metric/NDS/val", "--val-tag", "val/acc"]) == 0
    assert ends() == [30, 70]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_configdocs_reads_docstrings_and_field_comments():
    from expmgr.configdocs import describe

    config = {
        "seed_everything": 1,
        "model": {
            "class_path": "docs_fixture.Model",
            "init_args": {
                "lr": 0.1,
                "encoder": {
                    "class_path": "docs_fixture.Encoder",
                    "init_args": {"width": 2, "window": {"lo": 0, "hi": 2}},
                },
                "parts": [{"lo": 1, "hi": 2}],
                "undocumented": 3,
            },
        },
        "trainer": {"max_epochs": 3},
    }
    d = describe(config)
    assert d["model.init_args.lr"] == "Learning rate."
    assert d["model.init_args.encoder"] == "The encoder module."
    assert d["model.init_args.encoder"].startswith("The encoder")
    assert d["model.init_args.encoder.init_args.width"] == "Number of channels"
    assert d["model.init_args.encoder.init_args.window.lo"] == "Lower edge in degrees"
    assert d["model.init_args.encoder.init_args.window.hi"] == "Upper edge in degrees"
    assert d["model.init_args.parts[0].hi"] == "Upper edge in degrees"
    assert "model.init_args.undocumented" not in d
    assert "epoch" in d["trainer.max_epochs"].lower()
    assert d["seed_everything"].startswith("Set to an int")


def test_package_installs_only_expmgr_and_its_store_needs_no_torch():
    import tomllib

    with open(os.path.join(os.path.dirname(HERE), "pyproject.toml"), "rb") as fp:
        project = tomllib.load(fp)
    assert project["project"]["name"] == "expmgr" and project["project"]["dependencies"] == []
    assert project["tool"]["setuptools"]["packages"] == ["expmgr"]
    code = "import sys, expmgr.store; assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
    proc = subprocess.run([sys.executable, "-P", "-c", code], env=dict(os.environ, PYTHONPATH=os.path.dirname(HERE)),
                          capture_output=True, text=True, check=False)  # fmt: skip
    assert proc.returncode == 0, proc.stderr


def test_boxes_carry_their_finite_velocity():
    corners = np.zeros((3, 8, 3))
    velocities = np.array([[1.234, -0.5], [np.nan, 0.0], [0.0, 2.0]])
    boxes = encode_boxes(corners, [0, 1, 2], velocities=velocities)
    assert boxes[0]["v"] == [123, -50] and "v" not in boxes[1] and boxes[2]["v"] == [0, 200]
    assert "v" not in encode_boxes(corners, [0, 1, 2])[0]


def test_a_frame_names_the_code_of_its_job(tmp_path, monkeypatch):
    """Ensure that a frame written in a job names the job's code, and that a training's frame has no such key."""
    db = str(tmp_path / "metrics.db")
    store = MetricsStore(db)
    frame = {"step": 1, "epoch": 0, "sample": None, "n_points": 0, "points": b"", "boxes": {}}
    store.add_pointcloud(tag="val/0", source="val", meta={"classes": []}, **frame)
    monkeypatch.setenv("EXPMGR_CODE", '{"worktree": "/code", "version": "12345678"}')
    store.add_pointcloud(tag="val/0", source="checkpoint:last.ckpt", meta={"classes": []}, **frame)
    store.close()
    logged, rendered = (json.loads(meta) for (meta,) in rows(db, "SELECT meta FROM pointclouds ORDER BY id"))
    assert logged == {"classes": []}
    assert rendered == {"classes": [], "code": {"worktree": "/code", "version": "12345678"}}
