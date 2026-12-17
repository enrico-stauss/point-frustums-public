---
type: object
cluster: tooling
universe: live
status: verified
description: Experiment manager (Rust axum server, web UI, CLI, Python SQLite logger) in tools/expmgr
verified: 2026-12-14 @ expmgr-callback-slim
entity: tools/expmgr/README.md
---

# expmgr

The experiment manager: creates one git worktree and branch per experiment, queues and runs trainings one at a time, logs metrics to SQLite, and renders point clouds, object ledgers and duels in a web UI. It is the live way to run experiments.

## Why this shape

Experiments must record exactly the code and config that ran, never share the GPU by accident, and stay mergeable: hence a worktree per experiment, a snapshot commit at start, everything an experiment adds under its own `experiments/<group>/<name>/` path, and a single queue.

## Shape

- Code in `tools/expmgr/` on `main`: `src/` (Rust server: `api/` HTTP routes, `app/` lifecycle and scheduler, one module per area, `git.rs` worktrees and snapshots, `auth.rs` device pairing), `web/` (plain JS UI: ES modules in `web/js`, one per page), `python/expmgr/` (`lightning.py` logger and callback, `launch.py`, `importer.py`, `pointcloud.py` frame encoding, `configdocs.py`, `remote.py` stdlib agent run on a remote host over SSH).
- Lightning side, generic: `ExpmgrLogger` (scalars, hparams, media API `log_image` / `log_pointcloud`) and `ExpmgrCallback` (heartbeats, fit/epoch/validation events, ETA schedule), both configurable in `trainer.logger` / `trainer.callbacks`, appended by `launch.py` if absent (point-frustums' base config lists `ExpmgrLogger` as its only logger; expmgr is a dependency of point-frustums, `tools/expmgr/python` as an editable uv source). expmgr extracts no frames during training: the project pushes them through the logger (point-frustums: `LogFrames`). `EXPMGR_VAL_SAMPLES` / `EXPMGR_TRAIN_PC_EVERY` / `EXPMGR_MAX_POINTS` are deprecated and ignored (one stderr note). The checkpoint render and the ledger are the project's jobs: `point_frustums/analysis/` (`render.py` builds its frames with `logging.frames.build_frame`, `ledger.py`, `cameras.py`), declared in `expmgr.toml` as `[[jobs]]` with `produces = "frames/v1"` / `"ledger/v1"`; the render and ledger routes, buttons and CLI start them by that type (`tools/expmgr/src/app/analysis.rs`). The camera images come through `[[file_roots]]` (`Manifest::root_file`); the core names no dataset there.
- The point cloud frame type (`pointcloud.py`, `log_pointcloud`, `web/viewer.js`) is dataset-neutral: a byte per named channel (meta `channels`, default and in old frames `["intensity"]`; the viewer colours by any of them), an optional annotated region (meta `region`, e.g. `{"kind": "azimuth_range", "min_deg", "max_deg"}`; points and boxes outside are dimmed and the outside sector hatched) and the dataset id (meta `dataset`). One channel keeps the 8-byte records of before.
- The Data page (`web/js/data.js`, `web/js/chunks.js`) shows the dataset descriptors (`src/datasets.rs` passes a copy's fields through; the per-chunk lists stay in the descriptor): the terms, per stream a **Groups** card (per catalog group, one build run named by the parts it covered: those parts with their labels, chunks and samples, group-wise Sync…/Remove…, and per copy one fixed-length bar with one stripe per chunk, a stretch per split as wide as its share, underlined in the split's neon colour (one legend per card); a click on a stretch or underline toggles that group×split in the selection, a legend entry the split in every group (in the open group's header: in that group only); below, the parts no copy holds; without a catalog a Parts card), a click on a group opens its chunk view over the page (one box per chunk and copy per split; present, missing, conflict), a selection (the other chunks fade) and a pane at the bottom with its details, its objects per class and the actions **Sync to** / **Remove from** with the copies to tick (asks twice for the last copy; an absent copy is a sync target; a chunk with a pending job is striped and left out of new actions; the buttons say "Starting…" until the jobs exist). The server refuses a job request like a queued or running one (also while its check runs) and describes once after a run of jobs on the same copies, and **Build** / **Add parts**. These start the project's jobs `data.sync`, `data.remove`, `nuscenes.build` by kind, named in one place (`DATA_JOBS` in `chunks.js`, temporary until the manifest names them, see [temporary](../../temporary.md)); one job per split, with the chunk names, never an empty list.
- `importer.py` (TensorBoard events to a metrics store) is core and generic; only the discovery of legacy runs in `training_logs/` is specific to this repo.
- Ids `<group>/<name>`; branch `exp/<group>/<name>`; `training_logs/experiments/<group>/<name>/{code,run}`; config at `experiments/<group>/<name>/config.yaml` inside the worktree. One baseline per group.
- Server port 8770. Trainings and jobs run detached; a restarted server adopts them, and finishes or undoes launches, stops and rebases it was in the middle of. Use the CLI with JSON output for agent work.
- State: `training_logs/expmgr/` (central DB, extension cache, imported legacy runs).
- Events: every status change of an experiment or job and the queue's hold are rows of `events` (SQLite triggers); agents wait on `expmgr watch --until KINDS` (one JSON line, then exit) through a watcher subagent, see [agents in the loop](../../decisions/2026-12-14-expmgr-agents-in-the-loop.md).

## Parts

| Card | What |
|---|---|
| [expmgr-lifecycle](expmgr-lifecycle.md) | statuses, queue tick, finalize, resume/restart, restart recovery |
| [expmgr-executor](expmgr-executor.md) | where processes run; the seam for remote hosts and framework adapters |
| [expmgr-jobs-locks](expmgr-jobs-locks.md) | detached jobs, slots, locks on data Locations, disk check |
| [expmgr-store](expmgr-store.md) | the per-run metrics store and the Python side that writes it |

For people: `tools/expmgr/docs/architecture.md` (layers, state chart, restart story, growth path).

## Connected to

- **joins:** [configs](../data/configs.md) (validation with `--print_config`, config diff vs baseline), [training-logs](training-logs.md) (worktrees, imported runs), [point-frustums-runtime](../model/point-frustums-runtime.md) (logged tag names, checkpoints for ledgers and renders).
- **looks-like-but-is-not:** the older status dashboard `training_logs/dashboard/` (port 8765, gitignored), which expmgr supersedes.
- **decided:** expmgr owns the media types (frame, image, camera view, ledger), their writers and views; producers live in the project ([decision](../../decisions/2026-12-15-media-types-and-canonical-sample.md)).

## If you change this

- **Rules:** [code-quality](../../processes/code-quality.md), section expmgr.
- **Hits:** the queue and every running experiment's monitoring; imported legacy runs depend on their `training_logs/code-*` worktrees to render. Renders and ledgers run `point_frustums.analysis` from the experiment's own code: an experiment whose worktree predates the move (no `point_frustums/analysis`, no `point_frustums/logging`) cannot build them (ModuleNotFoundError in the job log). Frames during training appear only for experiments whose config lists the project's frame callback.
- **Does not hit:** training numerics (it only adds a logger and a callback; neither reads the model or the batch).

## Surfaces

| Surface | Role |
|---|---|
| user (browser, phone) | runs and compares experiments |
| agents | `expmgr` CLI: `new`, `config-diff`, `rebase`, `validate`, `start`, `scalars`, `log` |

## See

- Source: `tools/expmgr/README.md` (sections "Workflow", "For agents", "CLI")
- Process: [code-quality](../../processes/code-quality.md)
- Decision: [expmgr for all experiments](../../decisions/2026-12-05-experiments-through-expmgr.md), [expmgr architecture](../../decisions/2026-12-13-expmgr-architecture.md), [framework-agnostic](../../decisions/2026-12-14-expmgr-framework-agnostic.md), [remote checkpoints](../../decisions/2026-12-14-expmgr-remote-checkpoints-come-home.md)
