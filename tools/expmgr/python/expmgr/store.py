"""
The metrics store of one run: a single SQLite file (WAL mode) written by the training process and read concurrently by
the expmgr server. The schema is shared with the Rust reader (tools/expmgr/src/metrics.rs); raise SCHEMA_VERSION in both
on a change that an older reader or writer would misread: it then refuses the store instead. `meta` keeps its shape and
the meaning of `schema_version`, `status`, `exit_code` and `config` in every version, since an older server still reads
them to tell how a run ended.

Tables
- meta(key, value): JSON values (status, config, schedule, ...: see record.py)
- tags(id, name): scalar tag names
- scalars(tag_id, step, wall_time, value)
- progress(wall_time, step, epoch, phase, batch, batches): heartbeats (throttled), the basis of speed and ETA;
  the epoch is -1 in a training without epochs
- events(wall_time, kind, step, epoch, data): fit/epoch/validation boundaries and exceptions
- images(id, tag, step, wall_time, mime, data)
- pointclouds(id, tag, step, epoch, wall_time, source, sample, n_points, meta, points, boxes): `points` is a zlib
  compressed array of N records [x, y, z: int16 in cm, one uint8 per channel, pad to an even size] (see
  pointcloud.py), `meta` JSON (`channels`: their names, default ["intensity"]; `region`: the annotated region, null =
  everything; `dataset`: the dataset id; `code`: {worktree, version} of the job that rendered it), `boxes` JSON with box corners
- artifacts(id, media_type, key, step, wall_time, meta, data): see artifacts.py; an id is never used twice
"""

import json
import os
import sqlite3
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any

from . import artifacts

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS scalars (tag_id INTEGER NOT NULL, step INTEGER NOT NULL, wall_time REAL NOT NULL,
                                    value REAL);
CREATE INDEX IF NOT EXISTS scalars_tag_step ON scalars (tag_id, step);
CREATE TABLE IF NOT EXISTS progress (wall_time REAL NOT NULL, step INTEGER NOT NULL, epoch INTEGER NOT NULL,
                                     phase TEXT NOT NULL, batch INTEGER, batches INTEGER);
CREATE INDEX IF NOT EXISTS progress_time ON progress (wall_time);
CREATE TABLE IF NOT EXISTS events (wall_time REAL NOT NULL, kind TEXT NOT NULL, step INTEGER, epoch INTEGER,
                                   data TEXT);
CREATE TABLE IF NOT EXISTS images (id INTEGER PRIMARY KEY, tag TEXT NOT NULL, step INTEGER NOT NULL,
                                   wall_time REAL NOT NULL, mime TEXT NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS pointclouds (id INTEGER PRIMARY KEY, tag TEXT NOT NULL, step INTEGER NOT NULL,
                                        epoch INTEGER, wall_time REAL NOT NULL, source TEXT NOT NULL, sample TEXT,
                                        n_points INTEGER NOT NULL, meta TEXT NOT NULL, points BLOB NOT NULL,
                                        boxes TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS pointclouds_tag_step ON pointclouds (tag, step);
CREATE TABLE IF NOT EXISTS artifacts (id INTEGER PRIMARY KEY AUTOINCREMENT, media_type TEXT NOT NULL, key TEXT NOT NULL,
                                      step INTEGER NOT NULL, wall_time REAL NOT NULL, meta TEXT NOT NULL,
                                      data BLOB NOT NULL);
"""


def _checkpoint_on_close(db: sqlite3.Connection, on: bool) -> None:
    if hasattr(db, "setconfig"):  # from Python 3.12 on
        db.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, not on)


def refuse_newer(db: sqlite3.Connection, path: str) -> None:
    """Raise if a newer expmgr wrote the store. One without a version (old, or just being created) passes."""
    # If it is refused, closing the connection must not move a `-wal` left behind into the file either
    _checkpoint_on_close(db, False)
    if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'").fetchone():
        row = db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row and json.loads(row[0]) > SCHEMA_VERSION:
            raise RuntimeError(
                f"the metrics store {path} has schema version {row[0]}, but this expmgr writes version "
                f"{SCHEMA_VERSION}: use the newer expmgr that wrote it, or move the file away to start a new store"
            )
    _checkpoint_on_close(db, True)


class MetricsStore:
    """
    Buffered writer. Scalars and heartbeats are buffered and committed at most every `flush_secs` (and on flush()),
    everything else is committed immediately. Thread-safe (the DataLoader does not write, but callbacks may run from
    other threads in some strategies). An existing store of a newer expmgr is refused and left as it is.
    """

    def __init__(self, path: str, flush_secs: float = 5.0):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.flush_secs = flush_secs
        self._artifact_bytes, self._artifacts_bytes = artifacts.limits()
        self._skip_said = False
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        try:
            refuse_newer(self._db, path)
        except BaseException:
            self._db.close()
            raise
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        self._tags: dict[str, int] = dict((name, i) for i, name in self._db.execute("SELECT id, name FROM tags"))
        self._scalars: list[tuple] = []
        self._progress: list[tuple] = []
        self._last_flush = time.time()
        self.set_meta("schema_version", SCHEMA_VERSION)
        self._db.commit()

    # --- meta -------------------------------------------------------------------------------------------------------
    def set_meta(self, key: str, value: Any, commit: bool = True):
        with self._lock:
            self._db.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, default=str)),
            )
            if commit:
                self._db.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def define_metrics(self, better: Mapping[str, str]):
        """
        Which direction of a scalar is better, so that a comparison can mark its best value.

        :param better: per tag "max" or "min"; tags defined before stay
        :raise ValueError: for another direction
        """
        wrong = {tag: direction for tag, direction in better.items() if direction not in ("max", "min")}
        if wrong:
            raise ValueError(f'expmgr: define_metrics takes "max" or "min" per tag, not {wrong}')
        self.set_meta("metrics_better", {**self.get_meta("metrics_better", {}), **better})

    # --- scalars and heartbeats (buffered) ------------------------------------------------------------------------
    def delete_meta(self, key: str):
        with self._lock:
            self._db.execute("DELETE FROM meta WHERE key = ?", (key,))
            self._db.commit()

    def truncate_after(self, step: int) -> dict[str, int]:
        """Delete what was logged after `step` (a training resumed from the checkpoint of that step logs it again);
        events stay. Returns the deleted rows per table."""
        self.flush()
        deleted = {}
        with self._lock:
            for table in ("scalars", "progress", "images", "pointclouds", "artifacts"):
                deleted[table] = self._db.execute(f"DELETE FROM {table} WHERE step > ?", (step,)).rowcount
            self._db.commit()
        return deleted

    def _tag_id(self, name: str) -> int:
        tag_id = self._tags.get(name)
        if tag_id is None:
            tag_id = self._db.execute("INSERT INTO tags (name) VALUES (?)", (name,)).lastrowid
            self._db.commit()  # else this process keeps the write lock until its next flush, and a job cannot write
            self._tags[name] = tag_id
        return tag_id

    def add_scalars(self, values: dict[str, float], step: int, wall_time: float | None = None):
        wall_time = time.time() if wall_time is None else wall_time
        with self._lock:
            for name, value in values.items():
                self._scalars.append((self._tag_id(name), int(step), wall_time, _finite_or_none(value)))
        self._maybe_flush()

    def add_progress(self, step: int, epoch: int, phase: str, batch: int | None, batches: int | None,
                     wall_time: float | None = None):  # fmt: skip
        with self._lock:
            self._progress.append((time.time() if wall_time is None else wall_time, step, epoch, phase, batch, batches))
        self._maybe_flush()

    def _maybe_flush(self):
        if time.time() - self._last_flush >= self.flush_secs:
            self.flush()

    def flush(self):
        with self._lock:
            if self._scalars:
                self._db.executemany("INSERT INTO scalars VALUES (?, ?, ?, ?)", self._scalars)
            if self._progress:
                self._db.executemany("INSERT INTO progress VALUES (?, ?, ?, ?, ?, ?)", self._progress)
            self._db.commit()
            self._scalars, self._progress = [], []
            self._last_flush = time.time()

    # --- unbuffered -----------------------------------------------------------------------------------------------
    def add_event(self, kind: str, step: int | None = None, epoch: int | None = None, data: Any = None):
        self.flush()  # Keep the order of heartbeats and events
        with self._lock:
            self._db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                (time.time(), kind, step, epoch, None if data is None else json.dumps(data, default=str)),
            )
            self._db.commit()

    def add_image(self, tag: str, step: int, data: bytes, mime: str = "image/png", wall_time: float | None = None):
        with self._lock:
            self._db.execute(
                "INSERT INTO images (tag, step, wall_time, mime, data) VALUES (?, ?, ?, ?, ?)",
                (tag, int(step), time.time() if wall_time is None else wall_time, mime, data),
            )
            self._db.commit()

    def add_pointcloud(self, tag: str, step: int, epoch: int | None, source: str, sample: str | None, n_points: int,
                       meta: dict, points: bytes, boxes: dict):  # fmt: skip
        # The code of the job that writes the frame (set by the server), whichever analysis code runs in it
        if code := os.environ.get("EXPMGR_CODE"):
            meta = {**meta, "code": json.loads(code)}
        with self._lock:
            self._db.execute(
                "INSERT INTO pointclouds (tag, step, epoch, wall_time, source, sample, n_points, meta, points, boxes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (tag, int(step), epoch, time.time(), source, sample, n_points, json.dumps(meta), points,
                 json.dumps(boxes, separators=(",", ":"))),
            )  # fmt: skip
            self._db.commit()

    def add_artifact(self, media_type: str, step: int, key: str, meta: dict | None = None, data: Any = b"") -> bool:
        """
        Store an artifact (see `Run.log_artifact` for the arguments).

        :return: False if it was left out for its size, which is recorded and said once
        """
        media_type, step, key, meta_json, data = artifacts.encode(media_type, step, key, meta, data)
        size = len(meta_json) + len(data)
        reason = ""
        if len(meta_json) > artifacts.META_BYTES:
            reason = f"its meta has {len(meta_json)} bytes, over {artifacts.META_BYTES}"
        elif size > self._artifact_bytes:
            reason = f"it has {size / 1e6:.1f} MB, over {self._artifact_bytes / 1e6:g} MB (EXPMGR_ARTIFACT_MB)"
        with self._lock:
            # The size of all and the new row in one statement: a job and the training may write at once
            if (
                not reason
                and not self._db.execute(
                    "INSERT INTO artifacts (media_type, key, step, wall_time, meta, data) SELECT ?, ?, ?, ?, ?, ? "
                    "WHERE ? + (SELECT COALESCE(SUM(length(meta) + length(data)), 0) FROM artifacts) <= ?",
                    (media_type, key, step, time.time(), meta_json, data, size, self._artifacts_bytes),
                ).rowcount
            ):
                reason = f"the run's artifacts would pass {self._artifacts_bytes / 1e6:g} MB (EXPMGR_ARTIFACTS_MB)"
            if reason:
                skipped = {
                    "count": 1,
                    "media_type": media_type,
                    "key": key,
                    "step": step,
                    "bytes": size,
                    "reason": reason,
                }
                self._db.execute(
                    "INSERT INTO meta (key, value) VALUES ('artifacts_skipped', ?) ON CONFLICT(key) DO UPDATE SET value = "
                    "json_set(excluded.value, '$.count', json_extract(meta.value, '$.count') + 1)",
                    (json.dumps(skipped),),
                )
            self._db.commit()
        if reason and not self._skip_said:
            self._skip_said = True
            print(f"expmgr: left out the artifact {key!r} ({media_type}) of step {step}: {reason}. Later ones are only "
                  "counted, on the run's Views tab", file=sys.stderr)  # fmt: skip
        return not reason

    def close(self):
        self.flush()
        with self._lock:
            self._db.close()


def _finite_or_none(value) -> float | None:
    value = float(value)
    return value if value == value and value not in (float("inf"), float("-inf")) else None
