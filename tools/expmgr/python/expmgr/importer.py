"""
Import TensorBoard runs (<logs>/<run>/lightning_logs/version_*) into metrics stores, so that runs from before expmgr
and runs that only logged to TensorBoard (e.g. started outside of it) can be shown and compared. The versions of a
resumed run are merged: each version replaces what earlier versions logged from its first step onwards.

    python -m expmgr.importer --logs training_logs --out training_logs/expmgr/imported [--run NAME ...] [--if-changed]
        [--val-tag TAG ...]

Each run is written to a temporary file that atomically replaces <out>/<run>/metrics.db.

This is a core, generic feature: TensorBoard events (scalars, images; heartbeats from Lightning's `epoch` scalar) of
any Lightning run become a metrics store, also outside of this repository. Two lookups are point-frustums conventions
and degrade to nothing elsewhere: the steps per epoch for the ETA (`steps_per_epoch`, from the litdata index of
`data.init_args.streaming_data_root`; None without one) and the validation ends (the first of the tags `Loss/sum/val`,
`Metric/NDS/val`). Separate from it is the server's legacy discovery, which is specific to this repository: which
directories of training_logs it imports into which group, and the `code-*` worktrees and queue scripts of those runs.
"""

import argparse
import contextlib
import glob
import json
import math
import os
import sqlite3
import sys
import time

import yaml

from .store import MetricsStore, refuse_newer

MAX_IMAGES_PER_TAG = 30
# Scalars logged once per validation (expmgr passes the tags of the manifest's [[summary]])
VAL_TAGS = ("Loss/sum/val", "Metric/NDS/val")


def find_runs(logs: str) -> dict[str, list[str]]:
    """Run name -> version directories (in the order of their number)"""
    runs = {}
    for run_dir in sorted(glob.glob(os.path.join(logs, "*"))):
        events = glob.glob(os.path.join(run_dir, "lightning_logs", "version_*", "events.out.tfevents.*"))
        if events:
            versions = sorted({os.path.dirname(e) for e in events}, key=lambda d: int(d.rsplit("_", 1)[-1]))
            runs[os.path.basename(run_dir)] = versions
    return runs


def newest_event(versions: list[str]) -> float:
    return max(os.path.getmtime(e) for v in versions for e in glob.glob(os.path.join(v, "events.out.tfevents.*")))


def read_config(versions: list[str]) -> tuple[str | None, dict]:
    for version in reversed(versions):
        path = os.path.join(version, "config.yaml")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fp:
                text = fp.read()
            return text, (yaml.safe_load(text) or {})
    return None, {}


def steps_per_epoch(config: dict, repo: str) -> int | None:
    """Optimizer steps per epoch from the training dataset size (litdata index), batch size and trainer limits"""
    data = (config.get("data") or {}).get("init_args") or {}
    trainer = config.get("trainer") or {}
    root = data.get("streaming_data_root")
    if not root or not data.get("batch_size"):
        return None
    try:
        with open(os.path.join(repo, root, "train", "index.json"), encoding="utf-8") as fp:
            n_samples = sum(chunk["chunk_size"] for chunk in json.load(fp)["chunks"])
    except (OSError, KeyError, TypeError, ValueError):
        return None
    batches = (n_samples // data["batch_size"]) if data.get("drop_last") else math.ceil(n_samples / data["batch_size"])
    limit = trainer.get("limit_train_batches")
    if isinstance(limit, int) and not isinstance(limit, bool):
        batches = min(batches, limit)
    elif isinstance(limit, float):
        batches = int(batches * limit)
    return math.ceil(batches / int(trainer.get("accumulate_grad_batches") or 1))


def import_run(name: str, versions: list[str], out_dir: str, repo: str, val_tags=VAL_TAGS) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # pylint: disable=C0415

    final = os.path.join(out_dir, name, "metrics.db")
    if os.path.exists(final):
        # Replacing the import of a newer expmgr would lose the frames rendered into it, whose table may differ
        with contextlib.closing(sqlite3.connect(final)) as db:
            refuse_newer(db, final)
    accs = []
    for version in versions:
        acc = EventAccumulator(version, size_guidance={"scalars": 0, "images": MAX_IMAGES_PER_TAG, "tensors": 1})
        acc.Reload()
        accs.append(acc)
    starts = [min((acc.Scalars(t)[0].step for t in acc.Tags()["scalars"] if acc.Scalars(t)), default=None)
              for acc in accs]  # fmt: skip
    tags = sorted(set().union(*(acc.Tags()["scalars"] for acc in accs)))

    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    tmp = f"{final}.{os.getpid()}.tmp"  # per process: a concurrent import of the same run must not share it
    for path in (tmp, tmp + "-wal", tmp + "-shm"):
        if os.path.exists(path):
            os.remove(path)
    store = MetricsStore(tmp, flush_secs=1e9)
    n_scalars = 0
    merged_by_tag = {}
    for tag in tags:
        merged = {}
        for acc, start in zip(accs, starts):
            if start is not None:
                merged = {s: e for s, e in merged.items() if s < start}
            if tag in acc.Tags()["scalars"]:
                merged.update({e.step: e for e in acc.Scalars(tag)})
        merged_by_tag[tag] = merged
        for step in sorted(merged):
            event = merged[step]
            store.add_scalars({tag: event.value}, step=step, wall_time=event.wall_time)
            n_scalars += 1
    # Heartbeats from the epoch counter that Lightning logs with every metrics write
    epochs = merged_by_tag.get("epoch", {})
    for step in sorted(epochs):
        event = epochs[step]
        store.add_progress(step, int(event.value), "train", None, None, wall_time=event.wall_time)
    # Validation ends: the wall time of the first of the validation tags the run has, at each of its steps
    val_tag = next((t for t in val_tags if t in merged_by_tag), None)
    if val_tag:
        for step in sorted(merged_by_tag[val_tag]):
            event = merged_by_tag[val_tag][step]
            store._db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)",  # pylint: disable=protected-access
                              (event.wall_time, "val_end", step, None, None))  # fmt: skip
    for vi, acc in enumerate(accs):
        for tag in acc.Tags()["images"]:
            for event in acc.Images(tag):
                store.add_image(tag, event.step, event.encoded_image_string, wall_time=event.wall_time)
    text, config = read_config(versions)
    trainer = config.get("trainer") or {}
    spe = steps_per_epoch(config, repo)
    max_epochs = trainer.get("max_epochs")
    store.set_meta("imported", {"source": os.path.dirname(os.path.dirname(versions[0])), "versions": versions,
                                "at": time.time(), "newest_event": newest_event(versions)})  # fmt: skip
    if text is not None:
        store.set_meta("config", text)
    store.set_meta(
        "schedule",
        {
            "max_epochs": max_epochs,
            "num_training_batches": spe,
            "estimated_stepping_batches": spe * max_epochs if spe and max_epochs else None,
            "check_val_every_n_epoch": int(trainer.get("check_val_every_n_epoch") or 1),
            "log_every_n_steps": int(trainer.get("log_every_n_steps") or 50),
            "start_step": 0,
        },
    )
    store.set_meta("status", "imported")
    store.flush()
    # What jobs made from checkpoints exists only in the store: keep it
    if os.path.exists(final):
        db = store._db  # pylint: disable=protected-access
        db.execute("ATTACH DATABASE ? AS previous", (final,))
        for table in ("pointclouds", "artifacts"):
            try:
                db.execute(f"INSERT INTO {table} SELECT * FROM previous.{table}")
                db.commit()
            except Exception:  # pylint: disable=broad-except
                pass
        db.execute("DETACH DATABASE previous")
    # A self-contained file (rollback journal, no -wal): readers of the replaced file may leave a -wal/-shm next to
    # it, which SQLite ignores for a database in rollback mode
    store._db.execute("PRAGMA journal_mode=DELETE")  # pylint: disable=protected-access
    store.close()
    _replace(tmp, final)
    for path in (tmp + "-wal", tmp + "-shm"):
        if os.path.exists(path):
            os.remove(path)
    return {"run": name, "scalars": n_scalars, "tags": len(tags), "versions": len(versions)}


def _replace(src: str, dst: str, attempts: int = 50) -> None:
    """os.replace; on Windows it fails while another process has `dst` open (a reader of the store, a virus scanner),
    so it is tried again for a few seconds"""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if sys.platform != "win32" or attempt == attempts - 1:
                raise
            time.sleep(0.1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", default=None, help="Root for relative data paths (default: parent of --logs)")
    parser.add_argument("--run", action="append", default=None)
    parser.add_argument("--if-changed", action="store_true", help="Skip runs whose import is newer than their events")
    parser.add_argument("--skip", action="append", default=[], help="Runs not to import (removed from expmgr)")
    parser.add_argument("--val-tag", action="append", default=None,
                        help=f"A scalar logged once per validation; the first the run has marks the validation ends "
                             f"(repeatable; default: {', '.join(VAL_TAGS)})")  # fmt: skip
    args = parser.parse_args(argv)
    repo = args.repo or os.path.dirname(os.path.abspath(args.logs))
    runs = find_runs(args.logs)
    selected = [r for r in (args.run or list(runs)) if r not in set(args.skip)]
    results = []
    for name in selected:
        if name not in runs:
            results.append({"run": name, "error": "no event files"})
            continue
        final = os.path.join(args.out, name, "metrics.db")
        if args.if_changed and os.path.exists(final) and os.path.getmtime(final) >= newest_event(runs[name]):
            results.append({"run": name, "skipped": True})
            continue
        try:
            results.append(import_run(name, runs[name], args.out, repo, args.val_tag or VAL_TAGS))
        except Exception as error:  # pylint: disable=broad-except
            results.append({"run": name, "error": repr(error)})
    print(json.dumps(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
