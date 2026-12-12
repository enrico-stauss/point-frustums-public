"""The remote agent on a temp dir: launch/status/stop of a detached process, the exit record, a snapshot of a store
under a concurrent writer, the checkpoint listing."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from expmgr import remote  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402

REMOTE = os.path.join(os.path.dirname(HERE), "expmgr", "remote.py")


def agent(*args: str) -> dict:
    # As on a host: the file run by a plain python, without the package on the path
    out = subprocess.run([sys.executable, "-I", REMOTE, *args], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(out.stdout)


def wait_for(predicate, timeout: float = 20.0):
    end = time.time() + timeout
    while time.time() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_launch_runs_detached_and_records_the_exit(tmp_path):
    run = tmp_path / "run"
    log = str(run / "run.log")
    started = agent("launch", "--cwd", str(tmp_path), "--log", log, "--",
                    sys.executable, "-c", "import os, sys; print('hello', os.getcwd()); sys.exit(3)")  # fmt: skip
    assert started["pid"] > 0 and started["boot_id"] == remote.boot_id()
    d = wait_for(lambda: (s := agent("status", "--dir", str(run))["dirs"][str(run)])["exit_code"] is not None and s)
    assert d["exit_code"] == 3 and not d["alive"] and d["launched"]
    with open(log, encoding="utf-8") as fp:
        assert fp.read().strip() == f"hello {tmp_path}"
    assert d["log_bytes"] == os.path.getsize(log)


def test_stop_and_a_relaunch_in_the_same_directory(tmp_path):
    run = tmp_path / "run"
    log = str(run / "run.log")
    started = agent("launch", "--cwd", str(tmp_path), "--log", log, "--", sys.executable, "-c",
                    "import time; time.sleep(60)")  # fmt: skip
    d = agent("status", "--dir", str(run))["dirs"][str(run)]
    assert d["alive"] and d["exit_code"] is None and d["pid"] == started["pid"]
    # The group: the training and its supervisor (which survives to record the exit)
    assert agent("stop", "--pid", str(started["pid"]), "--signal", "TERM", "--group") == {"sent": True}
    d = wait_for(lambda: (s := agent("status", "--dir", str(run))["dirs"][str(run)])["exit_code"] is not None and s)
    assert d["exit_code"] == 128 + 15 and not d["alive"]
    assert agent("stop", "--pid", str(started["pid"]), "--signal", "TERM") == {"sent": False}
    # A resume launches into the same directory: the old exit no longer describes it
    agent("launch", "--cwd", str(tmp_path), "--log", log, "--", sys.executable, "-c", "import time; time.sleep(60)")
    d = agent("status", "--dir", str(run))["dirs"][str(run)]
    assert d["alive"] and d["exit_code"] is None
    agent("stop", "--pid", str(d["pid"]), "--signal", "KILL")
    d = wait_for(lambda: (s := agent("status", "--dir", str(run))["dirs"][str(run)])["exit_code"] is not None and s)
    assert d["exit_code"] == 128 + 9


def test_lost_process_and_reboot_are_not_alive(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    # A launch of an earlier boot whose pid now belongs to a live process (this one)
    with open(run / remote.RECORD, "w", encoding="utf-8") as fp:
        json.dump({"pid": os.getpid(), "boot_id": "an earlier boot", "log": str(run / "run.log")}, fp)
    d = remote.dir_status(str(run), remote.boot_id())
    assert d["launched"] and not d["alive"] and d["exit_code"] is None
    assert remote.dir_status(str(tmp_path / "never"), remote.boot_id()) == {
        "launched": False, "alive": False, "pid": None, "exit_code": None, "status": None, "meta_exit_code": None,
        "log_bytes": 0, "db_mtime": None,
    }  # fmt: skip


def test_status_reads_the_store(tmp_path):
    run = tmp_path / "run"
    store = MetricsStore(str(run / "metrics.db"), flush_secs=0)
    store.set_meta("status", "failed")
    store.set_meta("exit_code", 1)
    s = agent("status", "--dir", str(run), "--disk", str(tmp_path))
    d = s["dirs"][str(run)]
    assert (d["status"], d["meta_exit_code"]) == ("failed", 1) and d["db_mtime"] is not None
    assert s["disk_free"] > 0 and isinstance(s["gpus"], list)
    # The WAL file changes before the database file does
    before = d["db_mtime"]
    time.sleep(0.05)
    store.add_event("val_end", 1, 0)
    assert remote.dir_status(str(run), None)["db_mtime"] > before
    store.close()


def test_parse_nvidia_smi():
    text = "0, NVIDIA H100 80GB HBM3, 1234, 81559, 97\n1, NVIDIA H100 80GB HBM3, [N/A], 81559, 0\n"
    assert remote.parse_nvidia_smi(text) == [
        {"index": 0, "name": "NVIDIA H100 80GB HBM3", "memory_used_mib": 1234, "memory_total_mib": 81559,
         "utilization": 97},
        {"index": 1, "name": "NVIDIA H100 80GB HBM3", "memory_used_mib": None, "memory_total_mib": 81559,
         "utilization": 0},
    ]  # fmt: skip


def test_snapshot_under_a_concurrent_writer(tmp_path):
    db, out = str(tmp_path / "metrics.db"), str(tmp_path / "copy" / "metrics.db")
    os.makedirs(os.path.dirname(out))
    stop = threading.Event()

    def write():
        store = MetricsStore(db, flush_secs=0)
        step = 0
        while not stop.is_set():
            # Two tables per step, committed together: a torn copy would hold one without the other
            store.add_scalars({"a": float(step)}, step=step)
            store.add_event("tick", step, 0)
            step += 1
        store.close()

    MetricsStore(db).close()
    writer = threading.Thread(target=write)
    writer.start()
    try:
        counts = []
        for _ in range(20):
            assert agent("snapshot", "--db", db, "--out", out)["bytes"] == os.path.getsize(out)
            # One self-contained file, no WAL next to it
            assert not os.path.exists(out + "-wal") and not os.path.exists(out + ".tmp")
            con = sqlite3.connect(out)
            assert con.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert con.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            scalars = con.execute("SELECT COUNT(*) FROM scalars").fetchone()[0]
            events = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            con.close()
            assert scalars in (events, events + 1)  # the scalar is flushed by the event that follows it
            counts.append(events)
    finally:
        stop.set()
        writer.join()
    assert counts == sorted(counts) and counts[-1] > 0


def test_ckpts(tmp_path):
    version = tmp_path / "lightning_logs" / "version_0" / "checkpoints"
    version.mkdir(parents=True)
    (version / "a.ckpt").write_bytes(b"x" * 10)
    time.sleep(0.02)
    (version / "last.ckpt").write_bytes(b"y" * 3)
    (version / "notes.txt").write_text("no checkpoint")
    found = agent("ckpts", "--dir", str(tmp_path))["ckpts"]
    rel = os.path.join("lightning_logs", "version_0", "checkpoints")
    assert [(c["rel"], c["bytes"]) for c in found] == [(os.path.join(rel, "a.ckpt"), 10),
                                                       (os.path.join(rel, "last.ckpt"), 3)]  # fmt: skip
