"""
The remote agent of expmgr: what the server runs on a host over SSH to start, watch and stop trainings and jobs there.
Standard library only, so it runs with the host's `python3` before any venv exists. Every command prints one JSON
object on stdout.

    python3 remote.py launch --cwd C --log D/run.log [--env-stdin] -- argv...   {pid, pgid, boot_id, started}
    python3 remote.py status [--disk W] --dir D...                {boot_id, disk_free, gpus[], dirs{D: {...}}}
    python3 remote.py snapshot --db SRC --out DST                  {bytes}
    python3 remote.py stop --pid P --signal TERM [--group]         {sent}
    python3 remote.py ckpts --dir D [--pattern P] [--directories]  {ckpts[{rel, bytes, mtime}]}

A launch is detached (a new session, so it survives the SSH connection) and runs under a small supervisor that waits
for it and writes its exit code to `D/.exit`, D being the directory of the log; `D/.expmgr-launch.json` records the
launch (without the values of the variables `--env-stdin` read: `{"NAME": "value", ...}` on stdin, set for the training
over the host's environment and kept off the command line, where `ps` shows them). So `status --dir D` tells "still running" from "exited with code N" from "lost" (no `.exit`, the process gone:
killed with SIGKILL, or the host rebooted, which the boot id shows).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

RECORD = ".expmgr-launch.json"
EXIT = ".exit"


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


def dir_status(directory: str, boot: str | None) -> dict:
    record = _read_json(os.path.join(directory, RECORD))
    ended = _read_json(os.path.join(directory, EXIT))
    alive = (
        bool(record)
        and ended is None
        and same_boot(record.get("boot_id"), boot)
        and _pid_alive(int(record.get("pid") or 0))
    )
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
    }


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


def status(dirs: list[str], disk: str | None) -> dict:
    boot = boot_id()
    return {
        "boot_id": boot,
        "disk_free": shutil.disk_usage(disk or (dirs[0] if dirs and os.path.isdir(dirs[0]) else ".")).free,
        "gpus": gpus(),
        "dirs": {d: dir_status(d, boot) for d in dirs},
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
    p = sub.add_parser("status")
    p.add_argument("--dir", action="append", default=[], dest="dirs")
    p.add_argument("--disk", help="the directory whose file system's free space is reported (default the first --dir)")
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
    ns = parser.parse_args(args)

    argv = getattr(ns, "argv", [])
    if argv and argv[0] == "--":
        argv = argv[1:]
    if ns.command in ("launch", "_supervise") and not argv:
        parser.error("no command after --")
    if ns.command == "_supervise":
        return supervise(ns.log, ns.fd, argv)
    if ns.command == "launch":
        env = json.load(sys.stdin) if ns.env_stdin else None
        if env is not None and not (isinstance(env, dict) and all(isinstance(v, str) for v in env.values())):
            parser.error("--env-stdin: a JSON object of strings on stdin")
        result = launch(ns.cwd, ns.log, argv, env)
    elif ns.command == "status":
        result = status(ns.dirs, ns.disk)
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
