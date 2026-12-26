---
type: process
universe: live
status: verified
description: Start a larger code change in its own worktree and branch, without asking - one topic per worktree
verified: 2026-12-10 @ 5f93e0f
consumes: [../objects/tooling/training-logs.md]
produces: []
---

# start-a-change

A larger change gets its own branch in its own worktree before the first edit.

## Input → Movement → Output

Input: a task that changes more than a line or two, or that will become its own PR. Movement: create a worktree and
branch for exactly this topic, from the right base, and do all edits, tests and commits there. Output: one branch per
topic that can become one reviewable PR, while the main checkout and every other worktree stay untouched.

## Why this shape

The main checkout stays on `main`, and several branches and trainings are in flight at once.
Unrelated edits in one worktree cannot be committed to their own PRs without splitting hunks by hand (on 2026-12-10
the insertion point marking sat uncommitted in the expmgr worktree, mixed with expmgr's own changes, and had to be
carved out as a patch).

## Steps

1. Size it. A larger change: a new feature or option, more than one file or a few lines, anything that changes
   training, evaluation or tooling behaviour, or anything that will become its own PR. Open the worktree for it
   **without asking**. A small fix to an existing unmerged branch goes into that branch's worktree. Experiments are
   the exception: expmgr creates their worktrees ([run-experiment](run-experiment.md)).
2. Check what exists: `git worktree list`. Reuse a worktree only if it is on the branch of this very topic.
3. Pick the base: `main`, unless the change needs code that is only on an unmerged branch; then that branch, and say
   so (the PR is stacked on it). If it needs two unmerged branches, do not mix them: wait for one to merge, or keep
   the change as a patch and record where it lives.
4. Create it: `git worktree add training_logs/code-<topic> -b <topic> <base>` from the repo root. `<topic>` is short
   and kebab-case, e.g. `ledger-progress`.
5. Make it runnable: copy the gitignored `.data-root.yaml` from the main checkout into the worktree root (the
   dataloaders read the data roots from there), and provide `point_frustums/_C*.so` as in
   [test-and-build](test-and-build.md).
6. Work, test and commit only in that worktree. Run Python from it through uv ([run-python](run-python.md)) with
   `PYTHONPATH=$PWD`, so the worktree's package is imported and not the main checkout's. Before each commit, check the change against
   [code-quality](code-quality.md). A feature: once you judge it complete (tests and checks pass, code-quality met),
   commit, push and open its PR without asking, then report it. Anything else: commit only when asked, open a PR only
   after the user's go. Never merge.
7. Tell the user the worktree path and branch in the first reply that touches it. Remove the worktree and branch
   only after the user's go, once the PR is merged or dropped.

## If you change this

- **Hits:** the review flow (one PR per topic), expmgr (imported runs render from `code-*` worktrees).
- **Does not hit:** the main checkout, the experiment worktrees.

## Surfaces

| Surface | Role |
|---|---|
| agents | create and work in the worktree |
| the user | merges; approves removal, and commits and PRs that are not a finished feature |

## See

- Process: [code-quality](code-quality.md) (the checks before a commit)
- Objects: [training_logs and worktrees](../objects/tooling/training-logs.md)
- Decision: [a worktree per larger change](../decisions/2026-12-10-worktree-per-larger-change.md)
- Decision: [a finished feature opens its PR](../decisions/2026-12-21-finished-feature-opens-its-pr.md)
