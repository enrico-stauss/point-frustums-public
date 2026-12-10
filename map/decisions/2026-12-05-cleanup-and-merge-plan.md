---
type: decision
status: active
date: 2026-12-05
description: Merge order of the unmerged branches; every PR and deletion needs the user's approval; configs wait for the series end
related: [../objects/tooling/training-logs.md, ../objects/data/configs.md]
superseded_by:
---

# Cleanup and merge plan

## Decision

- Stacked chain, rebase-merged in order: `tests-assignment-kernels` -> `ot-quality-mass-k` (#26) -> `nms-half-diagonal` (#27, with the logging change and the max fix) -> `encoder-pooling` (#28, draft). `muon` (#29) and `lr-final-div` (#30) branch off `nms-half-diagonal`; `lidar-statistics` (#31) and `expmgr` (#32) on `main`. PointPillars PR after its run starts.
- PRs, branch and worktree deletions only after the user's explicit approval. Agents never merge.
- The uncommitted `configs/*.yaml` edits in the main checkout stay until the cmp series ends; then the user commits or reverts them, possibly as a new config from the series' results. After the series: `log_every_n_steps` 10. Done 2026-12-10: the edits were reverted (nothing in them that the experiment configs don't hold) and the defaults became the next series' baseline.
- `training_logs/code-cmp-*` worktrees stay until their code is merged (expmgr renders imported runs from them).

## Why

The user wants a controlled, reviewed cleanup.

## Rejected

- Merging as branches finish.

## Consequences

Offer the cleanup when the series ends; ask before each step.

## Reopen when

The series ends.
