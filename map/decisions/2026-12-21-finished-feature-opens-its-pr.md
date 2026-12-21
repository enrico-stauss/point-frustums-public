---
type: decision
status: active
date: 2026-12-21
description: An agent that finishes a feature commits, pushes and opens its PR without asking; merging stays with the user
related: [../processes/start-a-change.md, ../processes/code-quality.md, 2026-12-10-worktree-per-larger-change.md]
superseded_by:
---

# A finished feature opens its PR without asking

## Decision

The user asked (2026-12-21, at the expmgr 5-P3b PR #158) that an agent which implements a feature opens the PR on its
own once it judges the feature complete: its tests and checks pass and it meets [code-quality](../processes/code-quality.md).
It commits, pushes, opens the PR (no attribution trailer) and then reports it with the PR link. Steps:
[start-a-change](../processes/start-a-change.md).

## Why

The PR is where the user reviews a feature. Asking "shall I open the PR?" after a finished feature only added a round
trip; the answer was always yes.

## Rejected

- Asking before every PR (the rule until now): a wait with no decision in it.
- Draft PRs while the work goes on: the PR opens when the agent calls the feature done, not before.

## Consequences

Merging stays with the user, as does deleting worktrees and branches. Commits outside a finished feature (small fixes,
map edits, experiments) still need the user's ask, and so do their PRs. After opening, the usual PR steps follow:
CI green on all jobs, the board and the merge plan updated.

## Reopen when

A PR opens on work the user did not consider finished, or the user asks to confirm each PR again.
