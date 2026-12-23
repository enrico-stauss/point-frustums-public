"""
The remote agent of expmgr: what the server runs on a host over SSH to start, watch and stop trainings and jobs there.
Standard library only, so it runs with the host's `python3` before any venv exists. Every command prints one JSON
object on stdout.

    python3 remote.py launch --cwd C --log D/run.log [--env-stdin] -- argv...   {pid, pgid, boot_id, started}
    python3 remote.py status [--disk W] [--polled F] [--scopes S] --dir D...  {boot_id, disk_free, gpus[], dirs{D: {...}}, scopes[]}
    python3 remote.py snapshot --db SRC --out DST                  {bytes}
    python3 remote.py stop --pid P --signal TERM [--group]         {sent}
    python3 remote.py ckpts --dir D [--pattern P] [--directories]  {ckpts[{rel, bytes, mtime}]}
    python3 remote.py watchdog-install --workdir W [--idle-min N --poll-hours H --command-json ARGV]  {installed}
    python3 remote.py watchdog --workdir W [--loop]                {shutdown}
    python3 remote.py step [--lock F]... [--unfinished D P]... -- argv...  (the command's own output and exit code)

A launch is detached (a new session, so it survives the SSH connection) and runs under a small supervisor that waits
for it and writes its exit code to `D/.exit`, D being the directory of the log; `D/.expmgr-launch.json` records the
launch (without the values of the variables `--env-stdin` read: `{"NAME": "value", ...}` on stdin, set for the training
over the host's environment and kept off the command line, where `ps` shows them). So `status --dir D` tells "still running" from "exited with code N" from "lost" (no `.exit`, the process gone:
killed with SIGKILL, or the host rebooted, which the boot id shows).

The idle watchdog (opt-in per host) is a dead man's switch for a host that costs money while it idles: run every
minute (cron, or a loop where there is no cron), it shuts the host down once no training of expmgr ran for N minutes
AND the server has not polled for H hours (`status --polled` marks each poll), e.g. because the Mac is off. Many
providers bill a stopped machine's disk, and some the machine itself: shutdown is not always the end of the bill.

A step of a preparation (an environment, a build) must not outlive its caller: `step` runs it while its own stdin stays
open. The caller holds the other end, so a stopped preparation, a server that ended and a lost connection all close it;
the step is then ended with everything it started. The server runs its local builds with it too, also on Windows.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import glob
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

RECORD = ".expmgr-launch.json"
EXIT = ".exit"
# How long a status waits, for all runs together, for the exit records of processes that have just ended
EXIT_WAIT_S = 5.0
# Names the scope (its key) of the R2 credentials a run uses, so that the server renews only those
R2_SCOPE = ".expmgr-r2-scope"
# How long the files of an expired scope stay before they are deleted
SCOPE_KEEP = 3600.0


# macOS derives kern.boottime from wall clock minus uptime, so sleep/clock adjustments can shift it slightly
_BOOT_TIME_TOLERANCE_S = 60.0


def boot_id() -> str | None:
    """Changes with every boot of the host (Linux: the kernel's boot_id, macOS: kern.boottime)"""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as fp:
            return fp.read().strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, check=True, timeout=5)
        return out.stdout.split("}")[0].strip(" {")
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_boottime(value: str) -> float | None:
    if "sec =" in value:
        try:
            sec = float(value.split("sec =", 1)[1].split(",", 1)[0].split("}", 1)[0].strip())
        except ValueError:
            return None
        usec = 0.0
        if "usec =" in value:
            try:
                usec = float(value.split("usec =", 1)[1].split("}", 1)[0].strip())
            except ValueError:
                usec = 0.0
        result = sec + usec / 1e6
    else:
        try:
            result = float(value)
        except ValueError:
            return None
    return result if math.isfinite(result) else None


def same_boot(recorded: str | None, current: str | None) -> bool:
    """Whether two boot_id values describe the same boot (exact for UUIDs, tolerant for macOS kern.boottime)."""
    if recorded == current:
        return True
    if recorded is None or current is None:
        return False
    rec_time, cur_time = _parse_boottime(recorded), _parse_boottime(current)
    if rec_time is not None and cur_time is not None:
        return abs(rec_time - cur_time) <= _BOOT_TIME_TOLERANCE_S
    return False


def _write_json(path: str, value) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(value, fp)
    os.replace(tmp, path)


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


# --- launch ---------------------------------------------------------------------------------------------------------
def launch(cwd: str, log: str, argv: list[str], env: dict[str, str] | None = None) -> dict:
    directory = os.path.dirname(os.path.abspath(log))
    os.makedirs(directory, exist_ok=True)
    # The exit of an earlier launch in this directory (a resume) must not describe this one
    for name in (EXIT, RECORD):
        try:
            os.remove(os.path.join(directory, name))
        except FileNotFoundError:
            pass
    read, write = os.pipe()
    supervisor = subprocess.Popen(
        [
            sys.executable,
            os.path.abspath(__file__),
            "_supervise",
            "--log",
            os.path.abspath(log),
            "--fd",
            str(write),
            "--",
            *argv,
        ],  # fmt: skip
        cwd=cwd,
        env={**os.environ, **env} if env else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        pass_fds=(write,),
    )
    os.close(write)
    with os.fdopen(read, encoding="utf-8") as fp:
        started = fp.read()
    if not started:
        supervisor.wait()
        raise SystemExit(f"remote: the supervisor failed to start {argv!r} (see {log})")
    # The names of the variables only: their values (tokens) stay out of the files on the host
    record = {
        **json.loads(started),
        "supervisor": supervisor.pid,
        "argv": argv,
        "cwd": cwd,
        "log": log,
        "env": sorted(env or {}),
    }
    _write_json(os.path.join(directory, RECORD), record)
    return {k: record[k] for k in ("pid", "pgid", "boot_id", "started")}


def supervise(log: str, fd: int, argv: list[str]) -> int:
    """Run argv (in this session and process group) and write its exit code next to the log"""
    # A handler, not SIG_IGN: the child gets the default dispositions back at exec, so a TERM to the group stops the
    # training and not the supervisor, which then records how it ended
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: None)
    directory = os.path.dirname(log)
    with open(log, "ab") as out:
        try:
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        except OSError as error:
            out.write(f"remote: cannot start {argv!r}: {error}\n".encode())
            os.close(fd)
            _write_json(os.path.join(directory, EXIT), {"exit_code": 127, "ended": time.time()})
            return 127
    with os.fdopen(fd, "w", encoding="utf-8") as fp:
        fp.write(json.dumps({"pid": child.pid, "pgid": os.getpgid(0), "boot_id": boot_id(), "started": time.time()}))
    while True:
        try:
            code = child.wait()
            break
        except InterruptedError:
            continue
    # A signal shows as 128 + its number, as in a shell
    _write_json(os.path.join(directory, EXIT), {"exit_code": code if code >= 0 else 128 - code, "ended": time.time()})
    return 0


# --- step -----------------------------------------------------------------------------------------------------------
# How long a step that is ended may clean up (a compiler deletes its unfinished output on SIGTERM) before SIGKILL
STEP_GRACE = 5.0


def _step_lock(path: str, cut: threading.Event):
    """Hold the lock file `path` until this process ends, waiting for the step that holds it; None once `cut` is set"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fp = open(path, "a", encoding="utf-8")
    waited = False
    while True:
        try:
            if os.name == "nt":
                import msvcrt

                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fp
        except (BlockingIOError, PermissionError):
            if not waited:
                print("waiting for the end of an earlier step", file=sys.stderr, flush=True)
                waited = True
            if cut.wait(0.1):
                fp.close()
                return None
        except OSError as error:
            # A file system without locks: the step runs, as it can only overlap with one that is just being ended
            print(f"note: no lock on {path} ({error})", file=sys.stderr, flush=True)
            return fp


def _end_tree(child: subprocess.Popen) -> None:
    """End a step with everything it started, and wait until it is gone"""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True, check=False)
        child.wait()
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        end = time.monotonic() + STEP_GRACE
        try:
            os.killpg(child.pid, sig)
            while time.monotonic() < end:
                child.poll()
                os.killpg(child.pid, 0)
                time.sleep(0.02)
        except (ProcessLookupError, PermissionError):
            # No process of the group is left (macOS: EPERM while only zombies are)
            break
    child.wait()


def _remove(path: str) -> None:
    """Delete a file; on Windows it stays locked for a moment after the process that wrote it was killed"""
    for _ in range(50):
        with contextlib.suppress(PermissionError):
            os.remove(path)
            return
        time.sleep(0.1)


def _outputs(unfinished: list[list[str]]) -> dict[str, tuple[int, int]]:
    """The files matching the (directory, name pattern) pairs, with what changes when one is written"""
    found = {}
    for directory, pattern in unfinished:
        for path in glob.glob(os.path.join(glob.escape(directory), pattern)):
            with contextlib.suppress(OSError):
                st = os.stat(path)
                found[path] = (st.st_mtime_ns, st.st_size)
    return found


def step(argv: list[str], locks: list[str], unfinished: list[list[str]]) -> int:
    """Run argv while stdin stays open, holding `locks`; its exit code. When stdin closes, end it with everything it
    started. Of a step that was cut short or failed, delete what it wrote of `unfinished` (it may be half a file), before
    the locks are free"""
    cut = threading.Event()

    def watch() -> None:
        with contextlib.suppress(OSError):
            while os.read(0, 4096):
                pass
        cut.set()

    threading.Thread(target=watch, daemon=True).start()
    # A signal to this process alone (Ctrl-C of the server in a terminal) must not leave the step behind
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: cut.set())
    held = [_step_lock(path, cut) for path in locks]
    if cut.is_set():
        return 128 + signal.SIGTERM
    before = _outputs(unfinished)
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, start_new_session=True)
    finished = True
    while child.poll() is None:
        if cut.wait(0.05):
            _end_tree(child)
            finished = False
    if not finished or child.returncode != 0:
        for path, stamp in _outputs(unfinished).items():
            if before.get(path) != stamp:
                _remove(path)
    del held
    # A signal shows as 128 + its number, as in a shell
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


# --- status ---------------------------------------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _db_meta(db: str, keys: tuple[str, ...]) -> dict:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        try:
            marks = ",".join("?" * len(keys))
            rows = con.execute(f"SELECT key, value FROM meta WHERE key IN ({marks})", keys).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    result = {}
    for k, v in rows:
        try:
            result[k] = json.loads(v)
        except (ValueError, TypeError):
            result[k] = v
    return result


def _mtime(path: str) -> float | None:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _size(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _run_state(directory: str, record: dict | None, boot: str | None, until: float) -> tuple[bool, dict | None]:
    """Whether a launched run is alive, and its exit record. The supervisor writes that record a moment after the
    process is gone: it is waited for while the supervisor lives (at most `until`), else a finished run would look like a
    lost one"""
    file = os.path.join(directory, EXIT)
    if not record or not same_boot(record.get("boot_id"), boot):
        return False, _read_json(file)
    while True:
        # In this order: a record written after the process ended is seen, one that a dead supervisor wrote too
        alive = _pid_alive(int(record.get("pid") or 0))
        writing = _pid_alive(int(record.get("supervisor") or 0))
        ended = _read_json(file)
        if ended is not None or alive or not writing or time.monotonic() >= until:
            return alive and ended is None, ended
        time.sleep(0.02)


def dir_status(directory: str, boot: str | None, until: float | None = None) -> dict:
    """The state of a run directory; `until` (time.monotonic): see `_run_state`, by default EXIT_WAIT_S from now"""
    record = _read_json(os.path.join(directory, RECORD))
    alive, ended = _run_state(directory, record, boot, time.monotonic() + EXIT_WAIT_S if until is None else until)
    log = record.get("log") if record else None
    db = os.path.join(directory, "metrics.db")
    # A WAL database changes in its -wal file until a checkpoint
    mtimes = [m for m in (_mtime(db), _mtime(db + "-wal")) if m is not None]
    meta = _db_meta(db, ("status", "exit_code")) if mtimes else {}
    return {
        "launched": record is not None,
        "alive": alive,
        "pid": record.get("pid") if record else None,
        "exit_code": ended.get("exit_code") if ended else None,
        "status": meta.get("status"),
        "meta_exit_code": meta.get("exit_code"),
        "log_bytes": _size(log) if log else 0,
        "db_mtime": max(mtimes) if mtimes else None,
        "r2_scope": _read_text(os.path.join(directory, R2_SCOPE)),
    }


def _read_text(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip() or None
    except OSError:
        return None


def gpus() -> list[dict]:
    if shutil.which("nvidia-smi") is None:
        return []
    fields = ("index", "name", "memory.used", "memory.total", "utilization.gpu")
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=20)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(out.stdout)


def parse_nvidia_smi(text: str) -> list[dict]:
    result = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        index, name, used, total, util = parts

        def number(value: str):
            try:
                return int(value)
            except ValueError:
                return None  # "[N/A]"

        result.append({"index": number(index), "name": name, "memory_used_mib": number(used),
                       "memory_total_mib": number(total), "utilization": number(util)})  # fmt: skip
    return result


def scopes(directory: str | None, now: float | None = None) -> list[dict]:
    """The scopes of the credentials the server minted for this host (`<key>.scope`: bucket, prefix, expiry), so that
    it renews them in time also after a restart. Only these files are read: never the credentials next to them. The
    files of a scope that expired more than `SCOPE_KEEP` seconds ago are deleted (no run renews it any more)"""
    now = time.time() if now is None else now
    found = []
    for path in sorted(glob.glob(os.path.join(directory, "*.scope"))) if directory else []:
        try:
            with open(path) as f:
                scope = json.load(f)
        except (OSError, ValueError):
            continue
        expires = scope.get("expires")
        if isinstance(expires, (int, float)) and now - expires > SCOPE_KEEP:
            stem = path[: -len(".scope")]
            for suffix in (".json", ".config", ".scope"):
                with contextlib.suppress(OSError):
                    os.remove(stem + suffix)
            continue
        found.append({"key": os.path.basename(path)[: -len(".scope")], **scope})
    return found


def status(dirs: list[str], disk: str | None, polled: str | None = None, scope_dir: str | None = None) -> dict:
    boot = boot_id()
    if polled:
        _touch(polled)
    until = time.monotonic() + EXIT_WAIT_S
    return {
        "boot_id": boot,
        "disk_free": shutil.disk_usage(disk or (dirs[0] if dirs and os.path.isdir(dirs[0]) else ".")).free,
        "gpus": gpus(),
        "dirs": {d: dir_status(d, boot, until) for d in dirs},
        "scopes": scopes(scope_dir),
    }


# --- snapshot, stop, checkpoints --------------------------------------------------------------------------------------
def snapshot(db: str, out: str) -> dict:
    """A consistent copy of a live metrics store as one file (no -wal), replaced atomically"""
    tmp = out + ".tmp"
    for path in (tmp, tmp + "-journal"):
        if os.path.exists(path):
            os.remove(path)
    source = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    target = sqlite3.connect(tmp)
    try:
        # All pages in one step: one read transaction, so a concurrent writer neither blocks nor tears the copy
        source.backup(target, pages=-1)
        target.execute("PRAGMA journal_mode=DELETE")
        target.commit()
    finally:
        target.close()
        source.close()
    os.replace(tmp, out)
    return {"bytes": os.path.getsize(out)}


def stop(pid: int, sig: str, group: bool) -> dict:
    if pid <= 0:
        return {"sent": False}
    number = int(sig) if sig.isdigit() else getattr(signal, sig if sig.startswith("SIG") else f"SIG{sig}")
    try:
        if group:
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                # The group leader may have exited and been reaped while workers remain in process group `pid`
                pgid = pid
            if pgid <= 1 or pgid == os.getpgid(0):
                return {"sent": False}
            os.killpg(pgid, number)
        else:
            os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        return {"sent": False}
    return {"sent": True}


def ckpts(directory: str, pattern: str = "*.ckpt", directories: bool = False) -> dict:
    """The files of the checkpoint entries below `directory` by the adapter's rule (the server makes the entries): the
    files whose name matches `pattern`, or with `directories` every file below a directory whose name matches it"""
    found = []
    for root, _, files in os.walk(directory):
        below = os.path.relpath(root, directory).split(os.sep)
        in_entry = directories and any(fnmatch.fnmatchcase(part, pattern) for part in below if part != ".")
        for name in files:
            if in_entry or (not directories and fnmatch.fnmatchcase(name, pattern)):
                path = os.path.join(root, name)
                try:
                    st = os.stat(path)
                except FileNotFoundError:
                    continue
                found.append({"rel": os.path.relpath(path, directory), "bytes": st.st_size, "mtime": st.st_mtime})
    return {"ckpts": sorted(found, key=lambda c: c["mtime"])}


# --- idle watchdog --------------------------------------------------------------------------------------------------
WATCHDOG = "watchdog.json"
POLLED = ".expmgr-polled"
BUSY = ".expmgr-busy"
CRON_MARK = "# expmgr-watchdog"
WATCHDOG_PID = ".expmgr-watchdog.pid"


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8"):
        os.utime(path)


def should_shut_down(
    now: float, busy: bool, last_busy: float, last_poll: float, idle_min: float, poll_hours: float
) -> bool:
    """Whether the host is idle: no training of expmgr for `idle_min` minutes and no poll for `poll_hours` hours"""
    return not busy and now - last_busy >= idle_min * 60 and now - last_poll >= poll_hours * 3600


def _busy(workdir: str) -> bool:
    """Whether a training launched below `workdir` runs (its launch record, its process alive in this boot)"""
    boot = boot_id()
    experiments = os.path.join(workdir, "experiments")
    for root, _, files in os.walk(experiments):
        if RECORD in files and dir_status(root, boot)["alive"]:
            return True
    return False


def watchdog(workdir: str) -> dict:
    """One check: shut the host down if it is idle (the config's command); nothing without a config"""
    config = _read_json(os.path.join(workdir, WATCHDOG))
    if not config:
        return {"shutdown": False, "configured": False}
    installed = _mtime(os.path.join(workdir, WATCHDOG)) or time.time()
    busy = _busy(workdir)
    if busy:
        _touch(os.path.join(workdir, BUSY))
    last_busy = _mtime(os.path.join(workdir, BUSY)) or installed
    last_poll = max(_mtime(os.path.join(workdir, POLLED)) or 0.0, installed)
    now = time.time()
    if not should_shut_down(now, busy, last_busy, last_poll, config["idle_min"], config["poll_hours"]):
        return {"shutdown": False, "configured": True}
    with open(os.path.join(workdir, "watchdog.log"), "a", encoding="utf-8") as fp:
        fp.write(
            f"{time.ctime(now)}: idle since {time.ctime(last_busy)}, last poll {time.ctime(last_poll)}: {config['command']}\n"
        )
    subprocess.run(config["command"], check=False, timeout=120)
    return {"shutdown": True, "configured": True}


def _command_line(pid: int) -> str:
    """The command line of a running process ("" if it is gone): /proc on Linux, else ps"""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fp:
            return fp.read().replace(b"\0", b" ").decode(errors="replace")
    except FileNotFoundError:
        if os.path.isdir("/proc/self"):
            return ""
    except OSError:
        pass
    ps = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return ps.stdout.strip()


def _watchdog_loop(workdir: str) -> int | None:
    """The pid of this workdir's watchdog loop if it runs: the pid file's process, if its command line is that loop's
    (a pid the system reused for another process is not)"""
    pid = _read_json(os.path.join(workdir, WATCHDOG_PID))
    if not (isinstance(pid, int) and _pid_alive(pid)):
        return None
    line = _command_line(pid)
    return pid if "watchdog" in line and "--loop" in line and workdir in line else None


def _crontab_set(mark: str, line: str | None) -> None:
    """Replace the crontab line ending in `mark` by `line` (None: remove it); the other lines are kept, and a crontab
    without such a line is not written when there is nothing to add"""
    listed = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    current = listed.stdout.splitlines() if listed.returncode == 0 else []
    kept = [entry for entry in current if not entry.endswith(mark)]
    if line is None and len(kept) == len(current):
        return
    subprocess.run(["crontab", "-"], input="\n".join([*kept, *([line] if line else [])]) + "\n", text=True, check=True)


def watchdog_install(workdir: str, idle_min: float | None, poll_hours: float, command: list[str]) -> dict:
    """Write the watchdog's config and make it run every minute: a crontab line, or a detached loop where there is no
    crontab (e.g. in a container). None turns it off: the config, the crontab line and the loop go"""
    path = os.path.join(workdir, WATCHDOG)
    mark = f"{CRON_MARK} {workdir}"
    has_cron = shutil.which("crontab") is not None
    if idle_min is None:
        if os.path.exists(path):
            os.remove(path)
        if has_cron:
            _crontab_set(mark, None)
        loop = _watchdog_loop(workdir)
        if loop is not None:
            os.kill(loop, signal.SIGTERM)
        if os.path.exists(os.path.join(workdir, WATCHDOG_PID)):
            os.remove(os.path.join(workdir, WATCHDOG_PID))
        return {"installed": None}
    os.makedirs(workdir, exist_ok=True)
    _write_json(path, {"idle_min": idle_min, "poll_hours": poll_hours, "command": command})
    if has_cron:
        _crontab_set(
            mark,
            f"* * * * * {sys.executable} {os.path.abspath(__file__)} watchdog --workdir {workdir} >/dev/null 2>&1 {mark}",
        )
        return {"installed": "cron"}
    if _watchdog_loop(workdir) is None:
        loop = subprocess.Popen([sys.executable, os.path.abspath(__file__), "watchdog", "--workdir", workdir, "--loop"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)  # fmt: skip
        _write_json(os.path.join(workdir, WATCHDOG_PID), loop.pid)
    return {"installed": "loop"}


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="remote.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("launch")
    p.add_argument("--cwd", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--env-stdin", action="store_true", help="read the training's variables as a JSON object on stdin")
    p.add_argument("argv", nargs=argparse.REMAINDER)
    p = sub.add_parser("_supervise")
    p.add_argument("--log", required=True)
    p.add_argument("--fd", type=int, required=True)
    p.add_argument("argv", nargs=argparse.REMAINDER)
    p = sub.add_parser("step")
    p.add_argument("--lock", action="append", default=[], help="a file: one step that names it runs at a time")
    p.add_argument("--unfinished", action="append", default=[], nargs=2, metavar=("DIR", "PATTERN"),
                   help="files the command writes: deleted if it fails or is cut short")  # fmt: skip
    p.add_argument("argv", nargs=argparse.REMAINDER)
    p = sub.add_parser("status")
    p.add_argument("--dir", action="append", default=[], dest="dirs")
    p.add_argument("--disk", help="the directory whose file system's free space is reported (default the first --dir)")
    p.add_argument("--polled", help="a file whose mtime marks this poll (the idle watchdog reads it)")
    p.add_argument("--scopes", help="the directory of the minted credentials: report their scopes and expiry")
    p = sub.add_parser("snapshot")
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("stop")
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--signal", default="TERM")
    p.add_argument("--group", action="store_true", help="signal the process group of pid")
    p = sub.add_parser("ckpts")
    p.add_argument("--dir", required=True)
    p.add_argument("--pattern", default="*.ckpt", help="the name of an entry (`*` and `?`)")
    p.add_argument("--directories", action="store_true", help="entries are directories: list the files in them")
    p = sub.add_parser("watchdog")
    p.add_argument("--workdir", required=True)
    p.add_argument("--loop", action="store_true", help="check every minute while the config exists (no cron)")
    p = sub.add_parser("watchdog-install")
    p.add_argument("--workdir", required=True)
    p.add_argument("--idle-min", type=float, help="minutes without a training; leave out to turn the watchdog off")
    p.add_argument("--poll-hours", type=float, default=2.0)
    p.add_argument("--command-json", default='["sudo", "shutdown", "-h", "now"]', help="the shutdown command (argv)")
    ns = parser.parse_args(args)

    argv = getattr(ns, "argv", [])
    if argv and argv[0] == "--":
        argv = argv[1:]
    if ns.command in ("launch", "_supervise", "step") and not argv:
        parser.error("no command after --")
    if ns.command == "step":
        return step(argv, ns.lock, ns.unfinished)
    if ns.command == "_supervise":
        return supervise(ns.log, ns.fd, argv)
    if ns.command == "launch":
        env = json.load(sys.stdin) if ns.env_stdin else None
        if env is not None and not (isinstance(env, dict) and all(isinstance(v, str) for v in env.values())):
            parser.error("--env-stdin: a JSON object of strings on stdin")
        result = launch(ns.cwd, ns.log, argv, env)
    elif ns.command == "status":
        result = status(ns.dirs, ns.disk, ns.polled, ns.scopes)
    elif ns.command == "watchdog":
        result = watchdog(ns.workdir)
        while ns.loop and result["configured"] and not result["shutdown"]:
            time.sleep(60)
            result = watchdog(ns.workdir)
    elif ns.command == "watchdog-install":
        result = watchdog_install(ns.workdir, ns.idle_min, ns.poll_hours, json.loads(ns.command_json))
    elif ns.command == "snapshot":
        result = snapshot(ns.db, ns.out)
    elif ns.command == "stop":
        result = stop(ns.pid, ns.signal, ns.group)
    else:
        result = ckpts(ns.dir, ns.pattern, ns.directories)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
