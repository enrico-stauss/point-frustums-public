"""
The progress and the cancel of a streaming build (point_frustums.dataloaders.build_streaming) started as an expmgr job:
the progress file expmgr reads, and the SIGTERM handling that defers the exit to a safe point.
"""

import json
import os
import time
from typing import Optional

from loguru import logger

# The exit code after SIGTERM (as for a cancelled expmgr job)
EXIT_TERMINATED = 3


class JobProgress:
    """
    The progress of a build started as an expmgr job, written to the file named by EXPMGR_PROGRESS (if set) in the
    format of expmgr.job.progress (not imported: point_frustums does not depend on expmgr). The unit is the archive
    bytes read over all parts of this run, so that expmgr's rate (time since the start / done) includes the optimize
    time and its ETA holds across parts. The total assumes that the parts still to fetch are as large as the current one
    (the nuScenes parts are similar), so it is exact during the last part.
    """

    def __init__(self, n_parts: int, min_interval_s: float = 2.0):
        self.path = os.environ.get("EXPMGR_PROGRESS")
        self.parts_left = n_parts
        self.min_interval_s = min_interval_s
        self.finished_bytes = 0  # Of the parts fetched before the current one
        self.current_bytes, self.current_total = 0, None
        self.phase, self.safe_to_cancel = None, True
        self.t_written = 0.0

    def start(self, label: str) -> None:
        self.current_bytes, self.current_total = 0, None
        self.update(f"{label}: download", safe_to_cancel=True)

    def fetched(self, n_bytes: int, total: Optional[int]) -> None:
        self.current_bytes, self.current_total = n_bytes, total
        if time.time() - self.t_written >= self.min_interval_s:
            self.write()

    def part_done(self) -> None:
        self.finished_bytes += self.current_total or self.current_bytes
        self.current_bytes, self.current_total = 0, None
        self.parts_left -= 1

    def update(self, phase: str, safe_to_cancel: bool) -> None:
        self.phase, self.safe_to_cancel = phase, safe_to_cancel
        self.write()

    def value(self) -> dict:
        total = None
        if self.current_total is not None:
            total = self.finished_bytes + self.current_total * max(self.parts_left, 1)
        elif self.parts_left <= 0:
            total = self.finished_bytes
        return {
            "done": self.finished_bytes + self.current_bytes,
            "total": total,
            "unit": "bytes",
            "phase": self.phase,
            "safe_to_cancel": self.safe_to_cancel,
        }

    def write(self) -> None:
        if not self.path:
            return
        self.t_written = time.time()
        # Atomic, the server never reads half a file; a failure must not stop the build
        try:
            tmp = f"{self.path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.value(), f)
            os.replace(tmp, self.path)
        except OSError as err:
            logger.warning(f"Could not write the progress to {self.path}: {err}")


class Termination:
    """
    The SIGTERM handler of a build: exit at once (EXIT_TERMINATED) unless deferred, then exit when the deferred block
    ends. Optimizing and writing the state of a part is deferred, as an interruption there needs a restore.
    """

    def __init__(self):
        self.deferred = False
        self.requested = False

    def handle(self, signum, frame):  # pylint: disable=unused-argument
        if not self.deferred:
            logger.warning("Terminated")
            raise SystemExit(EXIT_TERMINATED)
        if not self.requested:
            logger.warning("Terminating once the current part is done")
        self.requested = True

    def __enter__(self):
        self.deferred = True
        return self

    def __exit__(self, *exc):
        self.deferred = False
        if self.requested and exc[0] is None:
            logger.warning("Terminated after the part was done")
            raise SystemExit(EXIT_TERMINATED)
