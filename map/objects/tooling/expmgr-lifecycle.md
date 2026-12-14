---
type: object
cluster: tooling
universe: live
status: verified
description: expmgr's experiment lifecycle, queue and restart recovery (statuses, transitions, intents reconciled at startup)
verified: 2026-12-14 @ 4c7b44b
entity: tools/expmgr/src/app/lifecycle.rs
---

# expmgr lifecycle

How an expmgr experiment moves from creation to its end: the statuses, the scheduler tick that starts the queue head, and `recover`, which finishes what a server restart cut short. The state chart is in `tools/expmgr/docs/architecture.md` §3.

## Why this shape

The server restarts often while trainings run for days. So trainings run detached and every multi-step change records its intent in the DB before the side effect; startup reconciles each intent (rule R1 of [code-quality](../../processes/code-quality.md)). One monitoring path: the tick polls every active training, whoever launched it.

## Shape

- Statuses: `creating, draft, queued, preparing, running, stopping, finished, failed, stopped, interrupted, error`, plus `imported` for read-only TensorBoard rows. Editable: draft, queued, error; active: preparing, running, stopping.
- Tick: finalize gone trainings, escalate stops by age, then start the queue head if nothing is active, the queue is not on hold, no outside training runs and no job writes what it reads.
- `finalize` derives the end status from the strongest evidence: the run's own record, then the exit code, then absence.
- Resume refuses when the worktree differs from the run's snapshot; Restart keeps the old run as `run.<status>-<time>`.
- Interrupted trainings found at startup hold the queue until the user resumes or releases them.
- Each status change is an event (`experiment.<status>`, a trigger on `experiments.status`): a new status is a new event kind for listeners.

Citations: `tools/expmgr/src/app/queue.rs:23` (tick), `tools/expmgr/src/app/lifecycle.rs:55` (recover), `:124` (launch), `:243` (finalize), `:294` (stop), `:329` (restart), `:373` (resume), `tools/expmgr/src/app/rebase.rs:243` (rebase recovery), `tools/expmgr/src/settings.rs:127` (one server per state dir)

## Connected to

- **owned-by:** [expmgr](expmgr.md)
- **joins:** [expmgr-executor](expmgr-executor.md) (spawn, poll, signal, adopt), [expmgr-jobs-locks](expmgr-jobs-locks.md) (the queue gate), [expmgr-store](expmgr-store.md) (the run's record read by finalize)

## If you change this

- **Hits:** every running and queued experiment; restart safety. A new window between two writes needs a lifecycle test that restarts the server inside it (R8).
- **Does not hit:** the training process itself.

## Surfaces

| Surface | Role |
|---|---|
| user, agents | start, stop, resume, restart, queue hold (UI, CLI, API) |

## See

- Source: `tools/expmgr/docs/architecture.md` §3-4, `tools/expmgr/README.md` "Crash, reboot and resume"
