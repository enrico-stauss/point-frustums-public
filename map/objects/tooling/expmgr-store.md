---
type: object
cluster: tooling
universe: live
status: verified
description: expmgr's per-run metrics store (one SQLite file, one writer) and the Python side that writes it (launcher, logger, callback)
verified: 2026-12-14 @ 4c7b44b
entity: tools/expmgr/python/expmgr/store.py
---

# expmgr store

Each run writes one `metrics.db` (SQLite, WAL): scalars, heartbeats, events, images, point clouds, and meta such as status and schedule. The training process writes it; the server only reads it.

## Why this shape

A file per run keeps runs portable (copy the run dir, keep the history) and keeps the server out of the training loop. One writer (global rank 0) avoids lock contention and double records under DDP.

## Shape

- Writer: `MetricsStore` in `store.py`, framework-free (no torch import); `SCHEMA_VERSION` shared with the Rust reader.
- Lightning side: `SQLiteLogger` and `ExpmgrCallback` in `lightning.py`; `launch.py` wraps the project's LightningCLI, redirects outputs into `EXPMGR_RUN_DIR`, applies `EXPMGR_RESUME` and saves config.yaml into the first logger's version directory whatever that logger is (`SaveConfigToLoggerDir`, also used by `point_frustums/__main__.py` when expmgr is importable; Lightning's `Trainer.log_dir` is the version directory only for TensorBoard/CSV first). Installable on its own: `tools/expmgr/python/pyproject.toml` (no dependencies; the store needs no torch).
- Reader: `src/metrics.rs` (progress, ETA, events, scalars per request).
- Data record: at train start the callback writes meta `datasets` (id, stream, uri, split fingerprints, weight, and per cataloged split the `chunks` read as `[[name, sha256], ...]`) from the local litdata streams named in the config's `data` block (`rundata.py`, no project code); a cataloged split's fingerprint is the chunk-hash fingerprint (`sha256:`, equal across copies), else the sha1 of its `index.json`; a data module that reads a selection names its chunks by `selected_chunks()`. A resume keeps the first record and logs `datasets_changed`. `src/datasets.rs` resolves it against the dataset snapshots per request (nothing stored).
- A remote run is planned to mirror its store into the same local `run/` (snapshot, then rsync); checkpoints come home by policy or on request.

Citations: `tools/expmgr/python/expmgr/store.py:24` (schema version), `:47` (MetricsStore), `tools/expmgr/python/expmgr/lightning.py:26` (logger), `:98` (callback), `tools/expmgr/src/metrics.rs`

## Connected to

- **owned-by:** [expmgr](expmgr.md)
- **joins:** [point-frustums-runtime](../model/point-frustums-runtime.md) (logged tag names), [nuscenes-data](../data/nuscenes-data.md) (the stream directory `streaming_data_root` and its `dataset.json`), [expmgr-lifecycle](expmgr-lifecycle.md) (finalize reads the run's record)

## If you change this

- **Hits:** every chart and the progress/ETA of running trainings; old runs if the schema changes incompatibly (bump `SCHEMA_VERSION`).
- **Does not hit:** training numerics.

## Surfaces

| Surface | Role |
|---|---|
| training process | writes |
| server, UI, CLI | read |

## See

- Source: `tools/expmgr/python/expmgr/store.py` docstring
