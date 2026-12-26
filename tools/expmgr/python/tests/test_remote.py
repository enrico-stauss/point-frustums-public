"""The remote agent on a temp dir: launch/status/stop of a detached process, the exit record, a snapshot of a store
under a concurrent writer, the checkpoint listing."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from expmgr import remote  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402

# The agent runs on the POSIX hosts of the remote executor (sessions, process groups, killpg)
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the remote agent runs on POSIX hosts")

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


def test_launch_takes_its_variables_from_stdin_and_records_no_values(tmp_path):
    """Ensure that the variables of a launch reach the training from stdin and that no file of the run directory nor the
    command line holds their values"""
    run = tmp_path / "run"
    log = str(run / "run.log")
    code = "import os; print(os.environ['HF_TOKEN'], os.environ['EXPMGR_RUN_DIR'], 'PATH' in os.environ)"
    argv = [
        sys.executable,
        "-I",
        REMOTE,
        "launch",
        "--cwd",
        str(tmp_path),
        "--log",
        log,
        "--env-stdin",
        "--",
        sys.executable,
        "-c",
        code,
    ]
    env = {"HF_TOKEN": "hf_s3cr3t", "EXPMGR_RUN_DIR": str(run)}
    out = subprocess.run(argv, input=json.dumps(env), capture_output=True, text=True, timeout=60, check=True)
    assert json.loads(out.stdout)["pid"] > 0
    d = wait_for(lambda: (s := agent("status", "--dir", str(run))["dirs"][str(run)])["exit_code"] is not None and s)
    assert d["exit_code"] == 0
    with open(log, encoding="utf-8") as fp:
        assert fp.read().strip() == f"hf_s3cr3t {run} True", "set over the host's environment"
    for name in os.listdir(run):
        if name != "run.log":
            assert "hf_s3cr3t" not in (run / name).read_text(encoding="utf-8"), name
    with open(run / remote.RECORD, encoding="utf-8") as fp:
        assert json.load(fp)["env"] == ["EXPMGR_RUN_DIR", "HF_TOKEN"]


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
        "log_bytes": 0, "db_mtime": None, "r2_scope": None,
    }  # fmt: skip


# No system gives a process an id this high
NO_PID = 2**31 - 1


def ended_run(tmp_path, name: str, **record) -> str:
    """The directory of a run whose process ended without an exit record so far"""
    run = tmp_path / name
    run.mkdir()
    text = json.dumps({"pid": NO_PID, "boot_id": remote.boot_id(), **record})
    (run / remote.RECORD).write_text(text, encoding="utf-8")
    return str(run)


def test_a_process_that_just_ended_is_not_lost(tmp_path):
    """Ensure that a status between the end of a training and its exit record waits for the record."""
    code = "import json, sys, time; time.sleep(0.5); json.dump({'exit_code': 0}, open(sys.argv[1], 'w'))"
    with subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "run" / remote.EXIT)]) as supervisor:
        d = remote.dir_status(ended_run(tmp_path, "run", supervisor=supervisor.pid), remote.boot_id())
    assert (d["alive"], d["exit_code"]) == (False, 0)


@pytest.mark.parametrize("record", [{"supervisor": NO_PID}, {}], ids=["killed", "of-an-older-expmgr"])
def test_no_exit_record_is_awaited_without_a_supervisor(tmp_path, record):
    """Ensure that a status does not wait if nothing is left that could write the exit record."""
    run, asked = ended_run(tmp_path, "run", **record), time.monotonic()
    d = remote.dir_status(run, remote.boot_id())
    assert (d["alive"], d["exit_code"]) == (False, None) and time.monotonic() - asked < remote.EXIT_WAIT_S / 2


def test_the_wait_for_exit_records_ends(tmp_path, monkeypatch):
    """Ensure that supervisors that live on without writing (here: this process) delay a status once, not per run."""
    monkeypatch.setattr(remote, "EXIT_WAIT_S", 1.0)
    runs = [ended_run(tmp_path, name, supervisor=os.getpid()) for name in ("a", "b", "c")]
    asked = time.monotonic()
    dirs = remote.status(runs, None)["dirs"]
    assert [(d["alive"], d["exit_code"]) for d in dirs.values()] == [(False, None)] * 3
    assert 1.0 <= time.monotonic() - asked < 2.5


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


def test_ckpts_by_pattern_and_directories(tmp_path):
    """Ensure that ckpts selects the files of the adapter's entries: matching names, or every file below a matching
    directory."""
    (tmp_path / "ckpt" / "step_10").mkdir(parents=True)
    (tmp_path / "ckpt" / "step_10" / "weights.npy").write_bytes(b"w" * 4)
    (tmp_path / "ckpt" / "step_10" / "COMMITTED").write_text("")
    (tmp_path / "ckpt" / "other").mkdir()
    (tmp_path / "ckpt" / "other" / "x.npy").write_text("x")
    (tmp_path / "a.pt").write_text("pt")
    found = agent("ckpts", "--dir", str(tmp_path), "--pattern", "step_*", "--directories")["ckpts"]
    step = os.path.join("ckpt", "step_10")
    assert sorted(c["rel"] for c in found) == [os.path.join(step, "COMMITTED"), os.path.join(step, "weights.npy")]
    assert [c["rel"] for c in agent("ckpts", "--dir", str(tmp_path), "--pattern", "*.pt")["ckpts"]] == ["a.pt"]


def test_macos_boottime_drift_stays_alive(tmp_path):
    """Ensure that a small macOS kern.boottime drift still counts as the same boot while a reboot does not."""
    run = tmp_path / "run"
    run.mkdir()
    record_path = run / remote.RECORD
    with open(record_path, "w", encoding="utf-8") as fp:
        json.dump({"pid": os.getpid(), "boot_id": "sec = 1795809442, usec = 81194", "log": str(run / "run.log")}, fp)
    drifted = remote.dir_status(str(run), "sec = 1795809444, usec = 500000")
    assert drifted["alive"] is True
    rebooted = remote.dir_status(str(run), "sec = 1795810000, usec = 0")
    assert rebooted["alive"] is False
    # Linux UUIDs still require an exact match
    uuid = "3f8c2a1b-4d5e-6f7a-8b9c-0d1e2f3a4b5c"
    with open(record_path, "w", encoding="utf-8") as fp:
        json.dump({"pid": os.getpid(), "boot_id": uuid, "log": str(run / "run.log")}, fp)
    assert remote.dir_status(str(run), uuid)["alive"] is True
    assert remote.dir_status(str(run), "00000000-0000-0000-0000-000000000000")["alive"] is False


def test_stop_group_kills_orphaned_worker_after_leader_exits(tmp_path):
    """Ensure that stop --group signals remaining workers after the group leader has exited and been reaped."""
    worker_pid_file = tmp_path / "worker.pid"
    leader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, subprocess, sys; "
                "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(worker_pid_file)!r}).write_text(str(w.pid))"
            ),
        ],
        start_new_session=True,
    )
    leader.wait(timeout=10)
    worker_pid = int(worker_pid_file.read_text().strip())
    try:
        # Leader is reaped, so getpgid(leader.pid) fails while the worker still lives in process group leader.pid
        try:
            os.getpgid(leader.pid)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError("expected leader process to be reaped")
        assert agent("stop", "--pid", str(leader.pid), "--signal", "TERM", "--group") == {"sent": True}
        wait_for(lambda: not remote._pid_alive(worker_pid), timeout=5.0)
    finally:
        try:
            os.kill(worker_pid, 9)
        except ProcessLookupError:
            pass


def test_stop_rejects_nonpositive_pid(monkeypatch):
    """Ensure that stop rejects pid <= 0 without signalling its own process group."""
    for args in (["stop", "--pid", "0", "--signal", "TERM", "--group"], ["stop", "--pid", "-1", "--signal", "TERM"]):
        # Run in a new session so a broken remote.py cannot kill the test runner
        proc = subprocess.run(
            [sys.executable, "-I", REMOTE, *args],
            capture_output=True,
            text=True,
            timeout=10,
            start_new_session=True,
        )
        assert proc.returncode == 0
        assert json.loads(proc.stdout) == {"sent": False}
    called = []
    monkeypatch.setattr(os, "kill", lambda *a: called.append(("kill", a)))
    monkeypatch.setattr(os, "killpg", lambda *a: called.append(("killpg", a)))
    assert remote.stop(0, "TERM", group=True) == {"sent": False}
    assert remote.stop(-5, "TERM", group=False) == {"sent": False}
    assert called == []


def test_pid_alive_rejects_permission_errors_and_nonpositive_pids(monkeypatch):
    """Ensure that _pid_alive returns False for PermissionError and non-positive PIDs."""
    assert remote._pid_alive(os.getpid()) is True
    assert remote._pid_alive(0) is False
    assert remote._pid_alive(-1) is False

    # A PID owned by another user (PermissionError) cannot be our training after PID reuse
    def deny(pid, sig):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(os, "kill", deny)
    assert remote._pid_alive(12345) is False


def test_status_survives_non_json_meta_values(tmp_path):
    """Ensure that non-JSON values in metrics.db meta do not crash status."""
    bad = tmp_path / "bad"
    good = tmp_path / "good"
    bad.mkdir()
    con = sqlite3.connect(str(bad / "metrics.db"))
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("INSERT INTO meta VALUES ('status', 'running')")
    con.execute("INSERT INTO meta VALUES ('exit_code', '{corrupt')")
    con.commit()
    con.close()

    store = MetricsStore(str(good / "metrics.db"), flush_secs=0)
    store.set_meta("status", "completed")
    store.set_meta("exit_code", 0)
    store.close()

    s = agent("status", "--dir", str(bad), "--dir", str(good), "--disk", str(tmp_path))
    assert s["dirs"][str(bad)]["status"] == "running"
    assert s["dirs"][str(bad)]["meta_exit_code"] == "{corrupt"
    assert s["dirs"][str(good)]["status"] == "completed"
    assert s["dirs"][str(good)]["meta_exit_code"] == 0


def test_ckpts_skips_vanished_checkpoint(tmp_path, monkeypatch):
    """Ensure that ckpts skips a checkpoint removed between directory listing and stat."""
    keep = tmp_path / "keep.ckpt"
    vanished = tmp_path / "vanished.ckpt"
    keep.write_bytes(b"ok")
    vanished.write_bytes(b"gone")
    real_stat = os.stat

    def flaky_stat(path, *args, **kwargs):
        if os.fspath(path) == str(vanished):
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", flaky_stat)
    found = remote.ckpts(str(tmp_path))["ckpts"]
    assert [c["rel"] for c in found] == ["keep.ckpt"]


@pytest.mark.parametrize(
    ("busy", "idle_s", "silent_s", "expected"),
    [
        (False, 30 * 60, 2 * 3600, True),  # idle and no poll for long enough
        (True, 30 * 60, 2 * 3600, False),  # a training runs
        (False, 29 * 60, 2 * 3600, False),  # not idle long enough
        (False, 30 * 60, 2 * 3600 - 1, False),  # the server polled lately (the Mac is on)
        (False, 0, 0, False),
    ],
)
def test_the_watchdog_shuts_down_only_idle_and_unpolled(busy, idle_s, silent_s, expected):
    """Ensure that the watchdog decides on shutdown only with no training for N minutes and no poll for H hours"""
    now = 1_000_000.0
    assert remote.should_shut_down(now, busy, now - idle_s, now - silent_s, idle_min=30, poll_hours=2) is expected


def _age(path, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_the_watchdog_runs_the_hosts_command_when_idle(tmp_path):
    """Ensure that a check runs the configured command once the host is idle and unpolled, and nothing without a config
    or while a training of expmgr runs"""
    workdir, marker = str(tmp_path), tmp_path / "shut-down"
    assert agent("watchdog", "--workdir", workdir) == {"shutdown": False, "configured": False}
    command = json.dumps([sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"])
    with open(tmp_path / remote.WATCHDOG, "w", encoding="utf-8") as fp:
        json.dump({"idle_min": 1, "poll_hours": 1, "command": json.loads(command)}, fp)
    agent("status", "--dir", str(tmp_path / "experiments"), "--polled", str(tmp_path / remote.POLLED))
    assert agent("watchdog", "--workdir", workdir)["shutdown"] is False, "polled just now"
    for name in (remote.WATCHDOG, remote.POLLED):
        _age(tmp_path / name, 2 * 3600)

    run = tmp_path / "experiments" / "g" / "n" / "run"
    agent(
        "launch",
        "--cwd",
        str(tmp_path),
        "--log",
        str(run / "run.log"),
        "--",
        sys.executable,
        "-c",
        "import time; time.sleep(30)",
    )
    assert agent("watchdog", "--workdir", workdir)["shutdown"] is False, "a training runs"
    assert (tmp_path / remote.BUSY).exists()
    agent("stop", "--pid", str(remote._read_json(str(run / remote.RECORD))["pid"]), "--signal", "KILL", "--group")
    wait_for(lambda: not agent("status", "--dir", str(run))["dirs"][str(run)]["alive"])
    assert agent("watchdog", "--workdir", workdir)["shutdown"] is False, "idle for less than a minute"
    _age(tmp_path / remote.BUSY, 120)
    assert agent("watchdog", "--workdir", workdir)["shutdown"] is True
    assert marker.exists()
    assert "idle since" in (tmp_path / "watchdog.log").read_text(encoding="utf-8")


def test_the_watchdog_is_installed_in_cron_once_and_turned_off(tmp_path, monkeypatch):
    """Ensure that installing twice leaves one crontab line (the user's own lines kept), that turning the watchdog off
    removes its config and its line, and that a crontab without the line is not written when it is off"""
    table = ["0 3 * * * backup"]
    writes = []

    def fake_run(argv, **kwargs):
        if argv == ["crontab", "-l"]:
            return subprocess.CompletedProcess(argv, 0, "\n".join(table) + "\n", "")
        writes.append(kwargs["input"])
        table[:] = kwargs["input"].splitlines()
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote.shutil, "which", lambda name: "/usr/bin/crontab")
    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    for _ in range(2):
        assert remote.watchdog_install(str(tmp_path), 30, 2, ["colab", "stop"]) == {"installed": "cron"}
    assert table[0] == "0 3 * * * backup" and len(table) == 2 and table[1].endswith(f"# expmgr-watchdog {tmp_path}")
    config = json.loads((tmp_path / remote.WATCHDOG).read_text(encoding="utf-8"))
    assert config == {"idle_min": 30, "poll_hours": 2, "command": ["colab", "stop"]}
    assert remote.watchdog_install(str(tmp_path), None, 2, []) == {"installed": None}
    assert not (tmp_path / remote.WATCHDOG).exists()
    assert table == ["0 3 * * * backup"], "its line removed, the user's kept"
    written = len(writes)
    assert remote.watchdog_install(str(tmp_path), None, 2, []) == {"installed": None}
    assert len(writes) == written, "off already: the crontab is not written"


def test_the_watchdog_loop_runs_once_and_stops_when_turned_off(tmp_path, monkeypatch):
    """Ensure that without crontab one detached loop runs per workdir, that a pid the system reused for another
    process is not taken for the loop, and that turning the watchdog off stops the loop"""
    monkeypatch.setattr(remote.shutil, "which", lambda name: None)
    workdir = str(tmp_path)
    # Idle for a day and polled just now (the install): the loop never runs the command here
    assert remote.watchdog_install(workdir, 24 * 60, 2, ["true"]) == {"installed": "loop"}
    pid = json.loads((tmp_path / remote.WATCHDOG_PID).read_text(encoding="utf-8"))
    try:
        assert remote._watchdog_loop(workdir) == pid
        assert remote.watchdog_install(workdir, 24 * 60, 2, ["true"]) == {"installed": "loop"}
        assert json.loads((tmp_path / remote.WATCHDOG_PID).read_text(encoding="utf-8")) == pid, "no second loop"
        (tmp_path / remote.WATCHDOG_PID).write_text(str(os.getpid()), encoding="utf-8")
        assert remote._watchdog_loop(workdir) is None, "a live process that is not the loop"
        (tmp_path / remote.WATCHDOG_PID).write_text(str(pid), encoding="utf-8")

        assert remote.watchdog_install(workdir, None, 2, []) == {"installed": None}
        deadline = time.time() + 10
        while remote._pid_alive(pid) and time.time() < deadline:
            # Reaped by this process, its parent
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                break
            time.sleep(0.05)
        assert not remote._pid_alive(pid)
        assert not (tmp_path / remote.WATCHDOG_PID).exists() and not (tmp_path / remote.WATCHDOG).exists()
    finally:
        if remote._pid_alive(pid):
            os.kill(pid, 9)


def test_status_reports_the_scopes_of_minted_credentials_and_never_reads_them(tmp_path):
    """Ensure that status names each minted scope with its expiry and never the credentials beside it."""
    secrets = tmp_path / ".secrets"
    secrets.mkdir()
    expires = time.time() + 3000.0
    (secrets / "r2-ab12.scope").write_text(json.dumps({"bucket": "b", "prefix": "stream/", "expires": expires}))
    (secrets / "r2-ab12.json").write_text(json.dumps({"SecretAccessKey": "SECRET-VALUE"}))
    (secrets / "broken.scope").write_text("{")
    s = agent("status", "--disk", str(tmp_path), "--scopes", str(secrets))
    assert s["scopes"] == [{"key": "r2-ab12", "bucket": "b", "prefix": "stream/", "expires": expires}]
    assert "SECRET-VALUE" not in json.dumps(s)
    assert agent("status", "--disk", str(tmp_path))["scopes"] == []


def test_status_names_the_scope_of_each_run_and_drops_long_expired_scopes(tmp_path):
    """Ensure that a run's scope key is reported and that a scope expired over an hour ago is deleted, not reported."""
    run = tmp_path / "run"
    run.mkdir()
    (run / remote.R2_SCOPE).write_text("r2-ab12")
    assert remote.dir_status(str(run), None)["r2_scope"] == "r2-ab12"
    assert remote.dir_status(str(tmp_path), None)["r2_scope"] is None
    secrets = tmp_path / ".secrets"
    secrets.mkdir()
    for key, expires in (("r2-old", 1000.0), ("r2-recent", 1000.0 + 4000.0)):
        (secrets / f"{key}.scope").write_text(json.dumps({"bucket": "b", "prefix": "p/", "expires": expires}))
        (secrets / f"{key}.json").write_text("{}")
        (secrets / f"{key}.config").write_text("")
    found = remote.scopes(str(secrets), now=1000.0 + remote.SCOPE_KEEP + 1.0)
    assert [s["key"] for s in found] == ["r2-recent"]
    assert sorted(p.name for p in secrets.iterdir()) == ["r2-recent.config", "r2-recent.json", "r2-recent.scope"]
