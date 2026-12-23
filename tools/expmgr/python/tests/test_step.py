"""`remote.py step`: a step of a preparation runs while its caller holds stdin, and leaves nothing behind when it is cut
short. On every platform: the server runs its local builds with it."""

import os
import subprocess
import sys
import time

import pytest

REMOTE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "expmgr", "remote.py")

# Writes argv[1], then starts a child that beats into argv[2] and ignores SIGTERM, and waits for it
BUILD = """
import subprocess, sys
beat = '''
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
while True:
    with open(sys.argv[1], "a") as fp:
        fp.write("x")
    time.sleep(0.05)
'''
open(sys.argv[1], "w").write("half")
subprocess.run([sys.executable, "-c", beat, sys.argv[2]])
"""


def step(*args: str) -> subprocess.Popen:
    argv = [sys.executable, "-I", REMOTE, "step", *args]
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def size(path) -> int:
    return path.stat().st_size if path.exists() else 0


def wait_for(predicate, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, "timeout"
        time.sleep(0.05)


@pytest.mark.parametrize("exit_code", [0, 3])
def test_a_step_passes_its_output_and_exit_code_on(tmp_path, exit_code):
    """Ensure that a step gives its caller the output and exit code, and that only a failed one loses what it wrote."""
    code = (
        "import sys; print('out'); print('err', file=sys.stderr); open(sys.argv[1], 'w').close(); "
        f"sys.exit({exit_code})"
    )
    made, kept = tmp_path / "ext.so", tmp_path / "old.so"
    kept.write_text("complete")
    args = ["--lock", str(tmp_path / "locks" / "a"), "--unfinished", str(tmp_path), "*.so"]
    p = step(*args, "--", sys.executable, "-c", code, str(made))
    # Not communicate(): it would close stdin
    assert (p.stdout.read().split(), p.stderr.read().split()) == (["out"], ["err"])
    assert p.wait(timeout=30) == exit_code
    assert made.exists() == (exit_code == 0) and kept.exists()
    p.stdin.close()


def test_a_step_ends_with_its_stdin(tmp_path):
    """Ensure that closing stdin ends the whole process tree and deletes only the outputs that the step had begun."""
    made, kept, beat = tmp_path / "new.so", tmp_path / "old.so", tmp_path / "beat"
    kept.write_text("complete")
    lock = str(tmp_path / "lock")
    args = ["--lock", lock, "--unfinished", str(tmp_path), "*.so"]
    p = step(*args, "--", sys.executable, "-c", BUILD, str(made), str(beat))
    wait_for(lambda: size(beat) > 0)
    # The next step waits for this one: also while it is being ended
    code = "import os, sys; print(os.path.exists(sys.argv[1]), os.path.getsize(sys.argv[2]))"
    after = step("--lock", lock, "--", sys.executable, "-c", code, str(made), str(beat))
    assert "waiting for the end of an earlier step" in after.stderr.readline()
    p.stdin.close()
    p.wait(timeout=30)
    left, beats = after.stdout.read().split()
    assert after.wait(timeout=30) == 0
    assert left == "False" and kept.read_text() == "complete"
    time.sleep(0.5)
    assert size(beat) == int(beats), "a process of the step outlived it"


def test_a_step_that_waits_for_the_lock_can_be_given_up(tmp_path):
    """Ensure that a step whose stdin closes while it waits for the lock never starts its command."""
    lock, beat, ran = str(tmp_path / "lock"), tmp_path / "beat", tmp_path / "ran"
    first = step("--lock", lock, "--", sys.executable, "-c", BUILD, str(tmp_path / "x"), str(beat))
    wait_for(lambda: size(beat) > 0)
    second = step("--lock", lock, "--", sys.executable, "-c", "import sys; open(sys.argv[1], 'w')", str(ran))
    assert "waiting" in second.stderr.readline()
    second.stdin.close()
    assert second.wait(timeout=30) != 0
    first.stdin.close()
    first.wait(timeout=30)
    assert not ran.exists()
