"""
The job side of expmgr's job contract: a job started by expmgr reports its progress and its result through files
that the server reads (the environment names them; outside of expmgr both calls do nothing).

    from expmgr import job
    job.progress(done, total, unit="frames")
    job.result({"ledger": path})

Cancel: the job's process gets SIGTERM and its process group SIGKILL `kill_after_s` later. A job that stops at a safe
point on SIGTERM exits with CANCELLED (3). On Windows the SIGTERM is a console break: handle SIGBREAK there as well.
"""

import json
import os

CANCELLED = 3


def _write(path: str, value) -> None:
    # Atomic: the server never reads half a file
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(value, fp)
    os.replace(tmp, path)


def progress(
    done: int | float,
    total: int | float | None = None,
    unit: str = "items",
    phase: str | None = None,
    message: str | None = None,
    safe_to_cancel: bool | None = None,
) -> None:
    """Report how far the job is (the server adds the rate and the time left)"""
    path = os.environ.get("EXPMGR_PROGRESS")
    if not path:
        return
    value = {"done": done, "total": total, "unit": unit}
    for key, v in (("phase", phase), ("message", message), ("safe_to_cancel", safe_to_cancel)):
        if v is not None:
            value[key] = v
    _write(path, value)


def result(value: dict) -> None:
    """The job's result (JSON), stored with the job when it ends"""
    path = os.environ.get("EXPMGR_RESULT")
    if path:
        _write(path, value)
