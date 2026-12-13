---
type: object
cluster: tooling
universe: leftover
status: verified
description: Experiment manager (Rust axum server, web UI, CLI, Python SQLite logger); on branch expmgr, not on main
verified: 2026-12-08 @ expmgr cbd72a9
entity: tools/expmgr/README.md (branch expmgr)
---

# expmgr

The experiment manager: creates one git worktree and branch per experiment, queues and runs trainings one at a time, logs metrics to SQLite, and renders point clouds, object ledgers and duels in a web UI. Universe `leftover` only because it is not merged yet: it is the live way to run experiments.

## Why this shape

Experiments must record exactly the code and config that ran, never share the GPU by accident, and stay mergeable: hence a worktree per experiment, a snapshot commit at start, everything an experiment adds under its own `experiments/<group>/<name>/` path, and a single queue.

## Shape

- Branch `expmgr`, worktree `training_logs/code-expmgr`, code in `tools/expmgr/`: `src/` (Rust server: `api/` HTTP routes, `app/` lifecycle and scheduler, one module per area, `git.rs` worktrees and snapshots, `auth.rs` device pairing), `web/` (plain JS UI: ES modules in `web/js`, one per page), `python/expmgr/` (`lightning.py` logger and callback, `launch.py`, `importer.py`, `ledger.py`, `render.py`, `configdocs.py`).
- Ids `<group>/<name>`; branch `exp/<group>/<name>`; `training_logs/experiments/<group>/<name>/{code,run}`; config at `experiments/<group>/<name>/config.yaml` inside the worktree. One baseline per group.
- Server port 8770; restarting it kills running render/ledger jobs (trainings are detached and survive). Use the CLI with JSON output for agent work.
- State: `training_logs/expmgr/` (central DB, extension cache, imported legacy runs).

## Connected to

- **joins:** [configs](../data/configs.md) (validation with `--print_config`, config diff vs baseline), [training-logs](training-logs.md) (worktrees, imported runs), [point-frustums-runtime](../model/point-frustums-runtime.md) (logged tag names, checkpoints for ledgers and renders).
- **looks-like-but-is-not:** the older status dashboard `training_logs/dashboard/` (port 8765, gitignored), which expmgr supersedes.

## If you change this

- **Hits:** the queue and every running experiment's monitoring; imported legacy runs depend on their `training_logs/code-*` worktrees to render.
- **Does not hit:** training numerics (it only adds a logger and a callback).

## Surfaces

| Surface | Role |
|---|---|
| user (browser, phone) | runs and compares experiments |
| agents | `expmgr` CLI: `new`, `config-diff`, `rebase`, `validate`, `start`, `scalars`, `log` |

## See

- Source: `tools/expmgr/README.md` on branch `expmgr` (sections "Workflow", "For agents", "CLI")
- Decision: [expmgr for all experiments](../../decisions/2026-12-05-experiments-through-expmgr.md)
