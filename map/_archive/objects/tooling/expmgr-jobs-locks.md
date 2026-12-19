---
type: object
cluster: tooling
universe: live
status: verified
description: expmgr's detached jobs (manifest [[jobs]], incl. the render and ledger producers), their slots, the locks on data Locations and the disk check
verified: 2026-12-14 @ 4c7b44b
entity: tools/expmgr/src/jobs.rs
---

# expmgr jobs and locks

Jobs are commands expmgr runs detached like trainings: the manifest's `[[jobs]]` (builds, dataset syncs, the analysis of a checkpoint) and the built-in `datasets.describe`. The render and ledger routes start the job that `produces` their data type (`frames/v1`, `ledger/v1`). Locks keep a job from writing what a training or another job uses.

## Why this shape

Data preparation and analysis must not corrupt a running training's inputs, and must survive server restarts like trainings do. Declaring Locations (`/path`, `s3://…`, `ssh://alias/path`) keeps expmgr ignorant of any dataset while still enforcing who may write what.

## Shape

- Slots per (executor, slot), counted from the DB; a job holds its slot until its process is gone.
- Contract with the process: `EXPMGR_PROGRESS`, `EXPMGR_RESULT`, `out`/`out.partial`, SIGTERM to stop at a safe point, SIGKILL of the group after `kill_after_s`.
- Locks L1-L4 and the disk check are listed at the top of `locks.rs`; a job held by a lock or another job's disk reservation waits, an impossible one (cannot fit even alone, or invalid location) fails.
- An optional `check` (dry run) runs before the start and on request; its refreshed `reads`/`writes`/`disk` are persisted before re-gating and spawning under `job_gate_lock`.

Citations: `tools/expmgr/src/jobs.rs:1` (contract), `:523` (jobs tick), `:662` (start), `:712` (finish), `tools/expmgr/src/locks.rs:1` (rules), `:402` (queue gate), `tools/expmgr/src/datasets.rs:1` (descriptors)

## Connected to

- **owned-by:** [expmgr](expmgr.md)
- **joins:** [expmgr-executor](expmgr-executor.md), [expmgr-lifecycle](expmgr-lifecycle.md), [nuscenes-data](../data/nuscenes-data.md) (the project's dataset jobs)

## If you change this

- **Hits:** the queue (L4 gate), every job kind in `expmgr.toml`.
- **Does not hit:** experiments without jobs.

## Surfaces

| Surface | Role |
|---|---|
| user, agents | run, check, cancel jobs; the Data page |

## See

- Source: `tools/expmgr/README.md` "Jobs", `tools/expmgr/docs/architecture.md` §6
