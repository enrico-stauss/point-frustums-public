"""`expmgr.run`, the record of a training loop of any kind. The server's side of it is tests/conformance.rs."""

import argparse
import contextlib
import dataclasses
import enum
import importlib.util
import json
import multiprocessing
import os
import pathlib
import signal
import sqlite3
import subprocess
import sys
import threading
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import expmgr  # noqa: E402
from expmgr.plain import plain  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402


@pytest.fixture(name="db")
def _db(tmp_path, monkeypatch) -> str:
    """The store of a run that expmgr launched, everything written at once"""
    for variable in [name for name in os.environ if name.startswith("EXPMGR_")] + ["RANK", "LOCAL_RANK", "NODE_RANK"]:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("EXPMGR_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("EXPMGR_FLUSH_SECS", "0")
    monkeypatch.setenv("EXPMGR_HEARTBEAT_SECS", "0")
    return str(tmp_path / "metrics.db")


def rows(db: str, sql: str) -> list[tuple]:
    with contextlib.closing(sqlite3.connect(db)) as con:
        return con.execute(sql).fetchall()


def meta(db: str) -> dict:
    return {key: json.loads(value) for key, value in rows(db, "SELECT key, value FROM meta")}


def events(db: str) -> list[tuple]:
    """(kind, step, epoch, data) of every event"""
    return [
        (*row[:3], json.loads(row[3] or "{}"))
        for row in rows(db, "SELECT kind, step, epoch, data FROM events ORDER BY rowid")
    ]


def steps(db: str, tag: str) -> list[int]:
    return [
        step
        for (step,) in rows(
            db, f"SELECT step FROM scalars JOIN tags ON tags.id = tag_id WHERE name = '{tag}' ORDER BY step"
        )
    ]


def train(until: int, fail_at: int | None = None, **schedule) -> None:
    """A loop that logs `loss` at every step"""
    with expmgr.run(**schedule) as run:
        step = 0
        if run.resume:
            step = int(run.resume.rpartition("_")[2])
            run.resumed(step)
        while step < until and not run.should_stop:
            step += 1
            run.log({"loss": 1 / step}, step)
            if step == fail_at:
                raise ValueError("the loss exploded")


class OneElement:
    """Like a tensor of one element"""

    def __float__(self):
        return 0.5


def test_a_run_records_how_it_went(db, tmp_path, monkeypatch):
    """Ensure that a loop gets its process, config, schedule, scalars, heartbeats and end recorded, in epochs as well."""
    (tmp_path / "c.json").write_bytes(b'{"lr": 0.1}\n')
    monkeypatch.setattr(sys, "argv", ["loop.py", "--config", str(tmp_path / "c.json")])
    with expmgr.run(total_steps=5, steps_per_epoch=2, eval_every_steps=2) as run:
        assert (run.resume, meta(db)["status"], meta(db)["pid"]) == (None, "running", os.getpid())
        for step in range(1, 6):
            run.log({"loss": OneElement(), "n": step}, step)
            if step == 2:
                with run.evaluating(step):
                    pass
    record = meta(db)
    assert record["command"] == ["loop.py", "--config", str(tmp_path / "c.json")]
    assert (record["config"], record["executor"]) == ('{"lr": 0.1}\n', {"name": "local"})
    assert record["environment"]["python"] and record["launched"] <= record["started"] <= record["ended"]
    assert record["schedule"] == {"total_steps": 5, "steps_per_epoch": 2.0, "epochs": 3, "eval_every_steps": 2}
    # The process goes on after the block: its own exit code tells how it ended
    assert record["status"] == "finished" and "exit_code" not in record
    assert events(db) == [
        ("fit_start", None, None, {}),
        ("val_start", 2, 0, {}),
        ("val_end", 2, 0, {}),
        ("fit_end", 5, 2, {"status": "finished"}),
    ]
    values = "SELECT name, step, value FROM scalars JOIN tags ON tags.id = tag_id WHERE name != 'n' ORDER BY name, step"
    assert rows(db, values) == [("epoch", s, (s - 1) // 2) for s in range(1, 6)] + [
        ("loss", s, 0.5) for s in range(1, 6)
    ]
    beats = rows(db, "SELECT step, epoch, phase FROM progress")
    assert beats == [(1, 0, "train"), (2, 0, "train"), (2, 0, "val"), (3, 1, "train"), (4, 1, "train"), (5, 2, "train")]


def test_a_run_without_epochs_says_so(db):
    """Ensure that a loop that knows no epochs records none: no scalar, no schedule key, and -1 in the heartbeats."""
    train(3, total_steps=3)
    assert meta(db)["schedule"] == {"total_steps": 3}
    assert rows(db, "SELECT name FROM tags") == [("loss",)]
    assert rows(db, "SELECT DISTINCT epoch FROM progress") == [(-1,)]
    assert events(db)[-1] == ("fit_end", 3, None, {"status": "finished"})


def test_the_last_step_is_a_heartbeat(db, monkeypatch):
    """Ensure that a training of a few seconds shows all its steps as done: heartbeats are written every few seconds."""
    monkeypatch.setenv("EXPMGR_HEARTBEAT_SECS", "1000")
    train(4, total_steps=4)
    assert rows(db, "SELECT step FROM progress") == [(1,), (4,)]


def test_an_exception_is_recorded_and_raised(db):
    """Ensure that a failure is the run's status, with its message, step and exit code, and still ends the process."""
    with pytest.raises(ValueError, match="exploded"):
        train(5, fail_at=3)
    kind, step, _, data = events(db)[-1]
    assert (kind, step, data["type"], data["message"]) == ("exception", 3, "ValueError", "the loss exploded")
    assert "in train" in data["traceback"]
    assert (meta(db)["status"], meta(db)["exit_code"], steps(db, "loss")) == ("failed", 1, [1, 2, 3])


@pytest.mark.parametrize(
    "error, status, code",
    [
        (SystemExit(), "finished", 0),
        (SystemExit(3), "failed", 3),
        (SystemExit("no data"), "failed", 1),
        (KeyboardInterrupt(), "interrupted", 1),
    ],
)
def test_leaving_the_block_by_an_exit(db, error, status, code):
    """Ensure that sys.exit() and a second Ctrl+C inside the block are recorded as what they are."""
    with pytest.raises(type(error)):
        with expmgr.run():
            raise error
    assert (meta(db)["status"], meta(db)["exit_code"]) == (status, code)


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"])
def test_a_stop_signal_ends_the_loop(db, name):
    """Ensure that every signal an adapter can name asks the loop to stop, and that the next one is not swallowed."""
    if not hasattr(signal, name):
        pytest.skip(f"no {name} on this platform")
    received = []
    before = signal.signal(getattr(signal, name), lambda signum, _: received.append(signum))
    try:
        with expmgr.run(total_steps=5) as run:
            run.log({}, 1)
            signal.raise_signal(getattr(signal, name))
            assert run.should_stop and not received
            signal.raise_signal(getattr(signal, name))
            assert received == [getattr(signal, name)]
    finally:
        signal.signal(getattr(signal, name), before)
    assert events(db)[-1] == ("fit_end", 1, None, {"status": "interrupted", "signal": int(getattr(signal, name))})
    assert meta(db)["status"] == "interrupted"


def test_the_signal_handlers_of_the_outer_code_are_back(db):
    """Ensure that Ctrl+C acts as before once the block is left, however that happens."""
    before = signal.getsignal(signal.SIGINT)
    train(1)
    assert signal.getsignal(signal.SIGINT) is before
    with pytest.raises(ValueError):
        train(1, fail_at=1)
    assert signal.getsignal(signal.SIGINT) is before and meta(db)["status"] == "failed"


def test_a_stop_at_the_last_step_is_a_finished_run(db):
    """Ensure that a stop signal that comes when all steps are done does not mark the run as interrupted."""
    with expmgr.run(total_steps=2) as run:
        run.log({}, 2)
        signal.raise_signal(signal.SIGINT)
    assert meta(db)["status"] == "finished"


def test_a_stop_that_another_process_got(db):
    """Ensure that a process which learns of the stop from another one records it like a signal of its own."""
    with expmgr.run(total_steps=5) as run:
        run.log({}, 1)
        run.stop()
        assert run.should_stop
    assert events(db)[-1] == ("fit_end", 1, None, {"status": "interrupted"})
    assert meta(db)["status"] == "interrupted"


def test_an_ignored_signal_stays_ignored(db):
    """Ensure that a training under nohup (or whose framework ignores a signal) is not stopped by it."""
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        with expmgr.run() as run:
            signal.raise_signal(signal.SIGTERM)
            assert not run.should_stop
    finally:
        signal.signal(signal.SIGTERM, before)
    assert meta(db)["status"] == "finished"


def test_a_run_outside_the_main_thread(db):
    """Ensure that a loop in another thread is recorded: Python lets only the main one handle signals."""
    thread = threading.Thread(target=train, args=(2,))
    thread.start()
    thread.join()
    assert (meta(db)["status"], steps(db, "loss")) == ("finished", [1, 2])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_worker_outlives_the_stop_but_not_its_parent(db):
    """Ensure that a data worker still serves the loop after the SIGINT of a stop, and that SIGTERM ends it as ever."""
    fork = multiprocessing.get_context("fork")
    with expmgr.run():
        started, asked, served, forever = (fork.Event() for _ in range(4))
        work = lambda: (started.set(), asked.wait(), served.set(), forever.wait())  # noqa: E731
        worker = fork.Process(target=work, daemon=True)
        worker.start()
        assert started.wait(20)  # Python forgets a signal that arrives while it sets up the forked process
        os.kill(worker.pid, signal.SIGINT)
        asked.set()
        assert served.wait(20)
        worker.terminate()
        worker.join(20)
        try:
            assert worker.exitcode == -signal.SIGTERM
        finally:
            worker.kill()


def test_a_resume_logs_no_step_twice(db, tmp_path, monkeypatch):
    """Ensure that each resume, also a second one from the same checkpoint, drops what is logged again."""
    with pytest.raises(ValueError):
        train(8, fail_at=5)
    monkeypatch.setenv("EXPMGR_RESUME", str(tmp_path / "ckpt" / "step_3"))
    with pytest.raises(ValueError):
        train(8, fail_at=4)
    train(8)
    assert steps(db, "loss") == list(range(1, 9))
    resumed = [event[1:] for event in events(db) if event[0] == "resume"]
    assert [(step, data["checkpoint"], data["deleted"]["scalars"]) for step, _, data in resumed] == [
        (3, os.path.join("ckpt", "step_3"), dropped) for dropped in (2, 1)
    ]
    assert meta(db)["status"] == "finished" and "exit_code" not in meta(db)  # not that of the failed launch


def test_a_resume_into_an_empty_store(db, monkeypatch):
    """Ensure that a checkpoint of another run, or a lost store, is a run that starts at that step."""
    monkeypatch.setenv("EXPMGR_RESUME", "/elsewhere/step_3")
    train(5)
    assert (steps(db, "loss"), meta(db)["status"]) == ([4, 5], "finished")


def test_a_killed_training_is_no_ended_one(db, monkeypatch):
    """Ensure that a process that dies in the block leaves no end and no exit code, and its next launch goes on."""
    code = (
        "import os, expmgr\nwith expmgr.run(total_steps=9) as run:\n    run.log({'loss': 1}, 1)\n"
        "    run.log({'loss': 1}, 2)\n    os._exit(9)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.path.dirname(HERE)}
    assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 9
    record = meta(db)
    assert record["status"] == "running" and not {"exit_code", "ended"} & record.keys()
    assert [event[0] for event in events(db)] == ["fit_start"]
    monkeypatch.setenv("EXPMGR_RESUME", "step_1")
    train(3)
    assert (steps(db, "loss"), meta(db)["status"]) == ([1, 2, 3], "finished")


@pytest.mark.parametrize("env, main, recorded", [({"RANK": "1"}, None, False), ({"RANK": "0"}, None, True),
                                                 ({}, False, False), ({"RANK": "1"}, True, True)])  # fmt: skip
def test_only_the_main_process_records(db, monkeypatch, env, main, recorded):
    """Ensure that the other ranks train without touching the store, by the launcher's variables or by `main`."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with expmgr.run(main=main) as run:
        run.resumed(0)
        run.datasets([{"id": "toy/v1", "splits": {"train": "sha256:0"}}])
        run.log({"loss": 1}, 1)
        with run.evaluating(1):
            signal.raise_signal(signal.SIGINT)
        assert run.should_stop
    assert os.path.exists(db) == recorded


def test_outside_expmgr(db, tmp_path, monkeypatch):
    """Ensure that a loop run by hand stores nothing, or into the store it names; under expmgr the run's store counts."""
    by_hand = tmp_path / "by-hand.db"
    with expmgr.run(path=str(by_hand)) as run:
        run.log({"loss": 1}, 1)
    assert os.path.exists(db) and not by_hand.exists()
    monkeypatch.delenv("EXPMGR_RUN_DIR")
    before = sorted(os.listdir(tmp_path))
    train(2)
    assert sorted(os.listdir(tmp_path)) == before
    with expmgr.run(path=str(by_hand)) as run:
        run.log({"loss": 1}, 7)
    assert steps(str(by_hand), "loss") == [7]


def test_datasets_and_own_events(db):
    """Ensure that a loop declares its datasets and reaches the store for what `Run` has no method for."""
    entry = {"id": "toy/v1", "splits": {"train": "sha256:0"}}
    with expmgr.run() as run:
        run.datasets([entry])
        run.store.add_event("curriculum", 0, data={"stage": 1})
        with pytest.raises(ValueError, match="fingerprint"):
            run.datasets([{"id": "toy/v1", "splits": {"train": "0"}}])
    assert meta(db)["datasets"][0]["splits"] == entry["splits"]
    assert ("curriculum", 0, None, {"stage": 1}) in events(db)


def test_a_store_of_a_newer_expmgr_is_not_written(db):
    """Ensure that a run refuses it before the training begins."""
    MetricsStore(db).close()
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        con.commit()
    with pytest.raises(RuntimeError, match="use the newer expmgr"):
        with expmgr.run():
            pytest.fail("the loop ran")


@pytest.mark.parametrize("name", ["total_steps", "steps_per_epoch", "eval_every_steps"])
@pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf")])
def test_a_schedule_that_cannot_be_is_refused(db, name, value):
    """Ensure that a wrong number of steps ends the training before it begins, and is not recorded."""
    with pytest.raises(ValueError, match=f"{name} is a number above 0, or None if it is not known, not {value}"):
        with expmgr.run(**{name: value}):
            pytest.fail("the loop ran")
    assert not os.path.exists(db)


def test_a_schedule_known_only_inside_the_block(db):
    """Ensure that it counts as the one given at the start, for the epochs and the end too, and is checked alike."""
    with expmgr.run(total_steps=99) as run:
        run.scheduled(4, steps_per_epoch=2, eval_every_steps=2)
        for step in range(1, 5):
            run.log({"loss": 1}, step)
        with pytest.raises(ValueError, match="total_steps is a number above 0, or None if it is not known, not 0"):
            run.scheduled(0)
        signal.raise_signal(signal.SIGINT)
    assert meta(db)["schedule"] == {"total_steps": 4, "steps_per_epoch": 2.0, "epochs": 2, "eval_every_steps": 2}
    assert events(db)[-1][1:3] == (4, 1) and meta(db)["status"] == "finished"


def test_the_logged_config_is_the_one_of_the_run(db, tmp_path, monkeypatch):
    """Ensure that it takes the place of the `--config` file, the last call counting, and only for the launch that logged
    it: a resume has its file again until it logs its own."""
    (tmp_path / "c.toml").write_bytes(b"lr = 0.1\n")
    monkeypatch.setattr(sys, "argv", ["loop.py", "--config", str(tmp_path / "c.toml")])
    with expmgr.run() as run:
        assert (meta(db)["config"], "config_logged" in meta(db)) == ("lr = 0.1\n", False)
        run.log_config({"lr": 0.5})
        run.log_config({"lr": 0.2, "seed": 1})
        with pytest.raises(TypeError, match="not list"):
            run.log_config([1])
    record = meta(db)
    assert (json.loads(record["config"]), record["config_logged"]) == ({"lr": 0.2, "seed": 1}, True)
    assert record["configs"][0]["text"] == "lr = 0.1\n"
    monkeypatch.setenv("EXPMGR_RESUME", "step_1")
    with expmgr.run():
        assert (meta(db)["config"], "config_logged" in meta(db)) == ("lr = 0.1\n", False)


class Phase(enum.Enum):
    WARMUP = "warm up"


@dataclasses.dataclass
class Data:
    root: pathlib.Path
    size: tuple[int, int] = (2, 3)


def test_a_config_of_anything_becomes_json():
    """Ensure that equal configs give equal, readable JSON whatever their values are."""
    config = types.SimpleNamespace(
        data=Data(pathlib.Path("a") / "b"),
        phase=Phase.WARMUP,
        lr=np.float32(0.5),
        steps=np.int64(7),
        scale=np.arange(3),
        zero_dim=torch.tensor(2),
        dtype=torch.float32,
        layers={1: "x", Phase.WARMUP: None},
        names={"b", "a"},
        clip=float("inf"),
        flag=True,
        model=Data,
        act=json.dumps,
        opaque=object(),
        cli=argparse.Namespace(seed=np.bool_(True)),
    )
    values = plain(config)
    assert values == {
        "data": {"root": os.path.join("a", "b"), "size": [2, 3]},
        "phase": "warm up",
        "lr": 0.5,
        "steps": 7,
        "scale": [0, 1, 2],
        "zero_dim": 2,
        "dtype": "torch.float32",
        "layers": {"1": "x", "warm up": None},
        "names": ["a", "b"],
        "clip": "inf",
        "flag": True,
        "model": f"{__name__}.Data",
        "act": "json.dumps",
        "opaque": "builtins.object",
        "cli": {"seed": True},
    }
    assert json.loads(json.dumps(values, allow_nan=False)) == values


def test_a_record_that_cannot_begin_closes_its_store(db, monkeypatch):
    """Ensure that an error before the loop is raised and leaves no open connection to the store."""
    closed = []
    close = MetricsStore.close
    monkeypatch.setattr(MetricsStore, "close", lambda store: (closed.append(store.path), close(store)))

    def full(*_args):
        raise OSError("disk full")

    monkeypatch.setattr("expmgr.record.environment.record", full)
    with pytest.raises(OSError, match="disk full"):
        with expmgr.run():
            pytest.fail("the loop ran")
    assert closed == [db]


def test_no_module_shadows_run():
    """Ensure that `expmgr.run` stays the function: importing a submodule of that name would replace it."""
    assert importlib.util.find_spec("expmgr.run") is None
