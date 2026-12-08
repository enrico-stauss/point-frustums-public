---
type: decision
status: active
date: 2026-12-05
description: All experiments run through expmgr, one worktree per experiment; shell queues and the old dashboard are retired
related: [../objects/tooling/expmgr.md, ../processes/run-experiment.md, 2026-12-03-training-dashboard-rebuild.md]
superseded_by:
---

# Experiments go through expmgr

## Decision

Create, queue and read experiments with expmgr (`<group>/<name>` ids, branch `exp/<group>/<name>`, worktree per experiment, snapshot commit at start). The shell queue scripts (`training_logs/configs-*/run_*.sh`) were migrated on 2026-12-05 and are not used anymore. SQLite logging runs alongside TensorBoard.

## Why

Reproducibility (the branch records what ran), one queue so trainings never share the GPU, and mergeable experiment branches (groups).

## Rejected

- Shell queues: no record of the code, easy to double-book the GPU.
- Public exposure of the server or a tunnel service: access stays on the local network and a VPN, devices paired with one-time codes.

## Consequences

Agents use the CLI; trainings started outside expmgr block its queue.

## Reopen when

expmgr is merged into `main` (then its card moves to universe live).
