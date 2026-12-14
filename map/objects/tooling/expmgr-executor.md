---
type: object
cluster: tooling
universe: live
status: verified
description: expmgr's executor seam (where processes run) and the local executor; remote and framework adapters are planned behind it
verified: 2026-12-14 @ 4c7b44b
entity: tools/expmgr/src/executor/mod.rs
---

# expmgr executor

The `Executor` trait: the only way expmgr starts, polls, signals and adopts processes (trainings and jobs). `LocalExecutor` runs them on this machine; an `ssh-host` executor for rented VMs is planned behind the same trait.

## Why this shape

Placement must be a launch property, not part of the experiment (decision [expmgr architecture](../../decisions/2026-12-13-expmgr-architecture.md), A1/A2): the same experiment runs on the laptop or a VM by choosing another executor. Handles are opaque JSON stored in the DB, so a restarted server re-adopts processes of any executor.

## Shape

- Methods: `spawn`, `launch`, `adopt` (by the run's log since a time), `poll` → `Alive | Gone{exit} | Unreachable`, `signal`, `signal_main`, `checkpoints`.
- Local: a waiter shell starts the process in its own group, writes `<log>.pid` and atomically `<log>.exit`; a handle is pid + boot id + start time, and a pid of another boot is never alive (boot ids compared with a tolerance).
- Not yet behind a seam: the training's command line and config resolution (`App::resolve_config`, LightningCLI); package 7 moves them into a framework adapter. The goal is framework-agnostic, with JAX as the yardstick (decision [expmgr framework-agnostic](../../decisions/2026-12-14-expmgr-framework-agnostic.md)).

Citations: `tools/expmgr/src/executor/mod.rs:96` (trait), `:80` (RunState), `tools/expmgr/src/executor/local.rs:21` (waiter), `:43` (boot id), `:131` (adopt), `tools/expmgr/src/app/mod.rs:211` (resolve_config)

## Connected to

- **owned-by:** [expmgr](expmgr.md)
- **joins:** [expmgr-lifecycle](expmgr-lifecycle.md), [expmgr-jobs-locks](expmgr-jobs-locks.md)

## If you change this

- **Hits:** adoption after restarts of every training and job; the planned remote executor (its plan in `training_logs/code-expmgr-remote/PLAN.md` §9 fixes the trait's next shape).
- **Does not hit:** what a training computes.

## Surfaces

| Surface | Role |
|---|---|
| none directly | used by the lifecycle and the job runner |

## See

- Source: `tools/expmgr/docs/architecture.md` §2 and §7
