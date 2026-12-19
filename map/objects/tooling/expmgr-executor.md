---
type: object
cluster: tooling
universe: live
status: verified
description: expmgr's executor seam (where processes run) with the local executor, and the framework adapter (what a training is); remote executors are planned behind it
verified: 2026-12-15 @ expmgr-adapters
entity: tools/expmgr/src/executor/mod.rs
---

# expmgr executor

The `Executor` trait: the only way expmgr starts, polls, signals and adopts processes (trainings and jobs). `LocalExecutor` runs them on this machine; an `ssh-host` executor for rented VMs is planned behind the same trait.

## Why this shape

Placement must be a launch property, not part of the experiment (decision [expmgr architecture](../../decisions/2026-12-13-expmgr-architecture.md), A1/A2): the same experiment runs on the laptop or a VM by choosing another executor. Handles are opaque JSON stored in the DB, so a restarted server re-adopts processes of any executor.

## Shape

- Methods: `spawn`, `launch`, `adopt` (by the run's log since a time), `poll` → `Alive | Gone{exit} | Unreachable`, `signal`, `signal_main`, `checkpoints` (by the adapter's rule).
- Local: a double-forked waiter shell (`detach_waiter`, avoiding shell `&` so SIGINT/SIGQUIT stay at `SIG_DFL`) runs the process in the foreground of its own session/group, writes `<log>.waiter`, `<log>.pid` and atomically `<log>.exit`; a handle is pid + boot id + start time, and a pid of another boot is never alive (boot ids compared with a tolerance).
- Framework adapter (`[adapter]` of `expmgr.toml`, `src/adapter.rs`): the training's argv, the config resolver (optional; without one a config is stored as given), output-dir keys (`output_keys`) and repo-relative path keys (`path_keys`), checkpoint entries (file or directory, completeness marker, step, newest rule), how a resume passes a checkpoint (path or step), the stop signal, and the declared mappings of members (multi-process env) and placements (hardware overlay). `kind = "lightning-cli"` (default: today's behaviour) or `"argv"`; the numpy loop test proves a project needs neither torch nor Lightning. The goal is framework-agnostic, with JAX as the yardstick (decision [expmgr framework-agnostic](../../decisions/2026-12-14-expmgr-framework-agnostic.md)).
- Left outside the adapter: `procs.rs` recognises outside trainings by `expmgr.launch` / `--print_config`; the checkpoint jobs (`jobs.rs`) accept `.ckpt` files only; the TensorBoard import reads `lightning_logs`; `configdocs` reads LightningCLI configs.

Citations: `tools/expmgr/src/executor/mod.rs:99` (trait), `:80` (RunState), `tools/expmgr/src/executor/local.rs:21` (waiter), `:47` (boot id), `:111` (detach), `:205` (adopt), `tools/expmgr/src/adapter.rs:27` (Adapter), `:141` (defaults), `tools/expmgr/src/app/mod.rs:219` (resolve_config)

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
