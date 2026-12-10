---
type: object
cluster: tooling
universe: live
status: verified
description: training_logs/ - gitignored run outputs and the git worktrees of branches and experiments
verified: 2026-12-08 @ 582357e
entity: .gitignore
---

# training_logs and worktrees

`training_logs/` (gitignored, `.gitignore`) holds every run's output and most checked-out code: worktrees of feature branches and of expmgr experiments. Do not crawl it; open the one path a record names.

## Why this shape

Runs must be reproducible from the code that ran, while several branches are in flight and trainings run for days. A worktree per branch or experiment keeps the main checkout (with the user's uncommitted configs) untouched.

## Shape

- `training_logs/code-<topic>/`: worktrees of feature branches, or legacy pinned code that queue scripts ran (e.g. `code-cmp-share` detached at the logging commit). expmgr needs the legacy ones to render imported runs.
- `training_logs/experiments/<group>/<name>/{code,run}`: expmgr experiments (worktree on `exp/<group>/<name>`, run directory).
- `training_logs/<run-name>/`: legacy TensorBoard runs (e.g. `cmp-max`, `cmp-tfe`, `ot-baseline`), imported read-only into expmgr.
- Analysis directories next to them: `ot-screen/`, `nms-eval/`, `fpn-eval/`, `layer-usage/`, `object-errors/`, `norm-stats/`, `attention-probe/`. Findings cite their outputs.
- `training_logs/configs-*/`: legacy shell-queue configs and scripts; superseded by expmgr.
- Unmerged work (2026-12-08): the stacked chain `tests-assignment-kernels` -> `ot-quality-mass-k` -> `nms-half-diagonal` -> `encoder-pooling`; `muon` and `lr-final-div` off `nms-half-diagonal`; `tfe-rope`, `camera-fusion`, `object-insertion`, `lidar-statistics`, `expmgr`. Run `git worktree list` for the live state; merge order is in the [cleanup decision](../../decisions/2026-12-05-cleanup-and-merge-plan.md).

## Connected to

- **joins:** [expmgr](expmgr.md), [test-and-build](../../processes/test-and-build.md) (a new worktree has no compiled `_C*.so`).

## If you change this

- **Hits:** deleting a `code-*` worktree breaks rendering of imported runs that ran from it; deleting a run directory loses checkpoints that findings cite. Ask first, always.
- **Does not hit:** the repo (nothing in git points into `training_logs/`).

## Surfaces

| Surface | Role |
|---|---|
| expmgr, analysis scripts, the user | read and write |

## See

- `git worktree list`
