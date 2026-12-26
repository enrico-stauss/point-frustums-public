---
type: decision
status: active
date: 2026-12-26
description: Python runs through uv, with one shared main .venv and a worktree's own only where the change needs other packages
related: [../processes/run-python.md, ../processes/test-and-build.md, 2026-12-10-worktree-per-larger-change.md]
superseded_by:
---

# Python goes through uv, with one main environment and overrides per worktree

## Decision

The user, 2026-12-26: agents use uv for Python, with one main environment and per-worktree overrides where necessary. The commands are in [run-python](../processes/run-python.md).

## Why

Dozens of worktrees are open at once, and most changes need no other packages. The shared `.venv` is ready at once, and an override touches only the worktree or the command that needs it. The kernels do not stand in the way: they are built into the worktree, not into the environment.

## Rejected

- An own `.venv` in every worktree (uv's default): cheap on disk, but a set-up step for each worktree that most never need.
- `UV_PROJECT_ENVIRONMENT` pointing every worktree at the main `.venv`: one forgotten `--no-sync` changes the environment under a running training. uv's docs advise against sharing a path between projects.

## Consequences

Agents pass `--no-project --python 3.14` and never sync the main `.venv`. Local expmgr runs stay on the main `.venv`, so an experiment with another torch needs a change there first.

## Reopen when

uv offers shared environments with overrides itself, or expmgr runs an experiment in its worktree's own `.venv`.
