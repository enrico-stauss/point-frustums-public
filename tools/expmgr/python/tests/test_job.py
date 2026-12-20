import json
import os
import signal
import subprocess
import sys
import time

import pytest

import expmgr
from expmgr import job


def test_progress_and_result_are_written_where_the_environment_says(tmp_path, monkeypatch):
    progress, result = tmp_path / "p.json", tmp_path / "r.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(progress))
    monkeypatch.setenv("EXPMGR_RESULT", str(result))
    job.progress(3, 10, unit="frames", phase="eval")
    assert json.loads(progress.read_text()) == {"done": 3, "total": 10, "unit": "frames", "phase": "eval"}
    job.progress(4)
    assert json.loads(progress.read_text()) == {"done": 4, "total": None, "unit": "items"}
    job.result({"ledger": "/x.db"})
    assert json.loads(result.read_text()) == {"ledger": "/x.db"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.json", "r.json"]


def test_outside_of_expmgr_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("EXPMGR_PROGRESS", raising=False)
    monkeypatch.delenv("EXPMGR_RESULT", raising=False)
    monkeypatch.chdir(tmp_path)
    job.progress(1, 2)
    job.result({"a": 1})
    assert not list(tmp_path.iterdir())


def test_a_console_break_raises_keyboard_interrupt(tmp_path):
    """Ensure that after interrupt_on_break a console break (how expmgr stops a process on Windows) raises
    KeyboardInterrupt, so a training shuts down as after Ctrl+C."""
    expmgr.interrupt_on_break()
    if not hasattr(signal, "SIGBREAK"):
        return  # nothing to translate: the stop signals arrive as they are
    assert signal.getsignal(signal.SIGBREAK) is signal.default_int_handler
    script = (
        "import sys, time; from expmgr import interrupt_on_break; interrupt_on_break(); print('ready', flush=True)\n"
        "try:\n    for _ in range(300):\n        time.sleep(0.1)\nexcept KeyboardInterrupt:\n    sys.exit(42)\n"
    )
    # Short sleeps: on Windows only SIGINT wakes a sleeping time.sleep, a SIGBREAK handler runs at the next step
    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(expmgr.__file__))}
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    assert proc.stdout.readline().strip() == b"ready"
    time.sleep(0.2)
    try:
        os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
    except OSError as e:  # no console shared with the child (a service): the executor's own test covers this case
        proc.kill()
        pytest.skip(f"no console to send a break through: {e}")
    assert proc.wait(timeout=20) == 42
