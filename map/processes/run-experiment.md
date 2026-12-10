---
type: process
universe: live
status: verified
description: Run an experiment through expmgr - fork, edit in its worktree, validate, queue, read results
verified: 2026-12-08 @ expmgr cbd72a9
consumes: [../objects/tooling/expmgr.md, ../objects/data/configs.md]
produces: [../findings/CONTEXT.md]
---

# run-experiment

An idea becomes a queued, reproducible training whose result lands in a finding.

## Input → Movement → Output

Input: a question (ideally an open [uncertainty](../uncertainties/_index.md)) and the user's go. Movement: create the experiment from a parent, change code and config in its worktree only, validate, queue. Output: a run under `training_logs/experiments/<group>/<name>/run` and a finding.

## Why this shape

One worktree and branch per experiment records exactly what ran and keeps experiments mergeable; one queue keeps two trainings off the GPU.

## Steps

1. Propose first: which uncertainty it addresses, parent, diff, expected cost. Wait for the user's go.
2. `expmgr new <group>/<name> --from <parent> [--base <ref>] --wait`. A series keeps its group baseline; a better result starts a new group with it as baseline.
3. Change code only in that worktree (`expmgr show <id>` gives the path); config via `expmgr config` / `expmgr set-config`.
4. `expmgr config-diff <id>` (against the group baseline) and `expmgr validate <id>`. One intended change per experiment; name any confound in an uncertainty.
5. `expmgr start <id>` (queues it). Do not stop or reorder experiments you did not start.
6. Read results with `expmgr scalars <id> --tags Metric/NDS/val,...`; failures with `expmgr log <id>`. Write the finding.

## If you change this

- **Hits:** the queue other agents and the user rely on.
- **Does not hit:** legacy runs (imported read-only).

## Surfaces

| Surface | Role |
|---|---|
| user | approves, queues, watches in the UI |
| agents | CLI |

## See

- Objects: [expmgr](../objects/tooling/expmgr.md)
- Source: `tools/expmgr/README.md` on branch `expmgr`
