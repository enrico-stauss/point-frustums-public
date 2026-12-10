---
type: decision
status: active
date: 2026-12-10
description: Agents open a worktree and branch for every larger change on their own, one topic per worktree
related: [../processes/start-a-change.md, 2026-12-05-cleanup-and-merge-plan.md]
superseded_by:
---

# Every larger change starts in its own worktree, opened without asking

## Decision

The user asked (2026-12-10) that agents open worktrees for larger changes automatically. A change that is more than a
small fix, or that will become its own PR, gets its own branch in `training_logs/code-<topic>` before the first edit,
without asking first; one topic per worktree. Steps: [start-a-change](../processes/start-a-change.md).

## Why

Mixed, uncommitted changes in one worktree cannot go to their own PRs without splitting hunks by hand. On 2026-12-10
the insertion point marking lay in the expmgr worktree next to expmgr's ledger progress; it had to be carved out as
a patch (`training_logs/insertion-effect/insertion-marking.patch`) to keep it out of PR #32.

## Rejected

- Asking before each worktree: slows every task for a step that is cheap and fully reversible.
- Working in the main checkout or a neighbouring branch's worktree: mixes topics and risks the user's uncommitted
  configs.

## Consequences

Committing, opening PRs, merging and deleting worktrees still need the user's go (hard rules in
[AGENTS.md](../../AGENTS.md)). Only creating the worktree and branch is automatic.

## Reopen when

The number of worktrees becomes a burden, or the user asks to confirm each one again.
