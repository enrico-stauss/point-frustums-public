---
type: decision
status: active
date: 2026-12-19
description: The merge plan carries a copyable squash commit message for every PR where a squash merge makes sense
related: [2026-12-05-cleanup-and-merge-plan.md, ../processes/code-quality.md]
superseded_by:
---

# The merge plan gives a copyable commit message for each PR that may be squash-merged

## Decision

The user, 2026-12-19 (PR #154): every step of the merge plan whose PR could sensibly be squash-merged holds a commit
message ready to copy into GitHub's squash dialog. Agents still never merge; the user picks the merge method.

When a squash makes sense: one topic, and its branch carries commits that are not worth keeping on their own (review
fix-ups, a rebase fix, a map update for the same change). Not for a PR that other open branches are stacked on (a
squash rewrites its commits, and the stack above must be replayed), nor for a PR whose commits are separate steps
meant to stay apart (say so in the step instead).

The message:

- Subject: imperative, one line, what the change does as a whole.
- Written from the committer's point of view, with no PR number and no project item, in subject or body (the user,
  2026-12-22; until then the subject ended with the PR number). GitHub's dialog fills in a subject with the number:
  replace it.
- Body: a blank line, then what changed and why, as on main (short paragraphs or `- ` bullets, wrapped at about
  100 characters), then the key result and how it was tested. It describes the final state of the PR, not the
  review history, and names nothing that the squash drops.
- No co-author and no AI attribution (hard rule 1 of AGENTS.md, which holds for every commit).
- On the page, in a block with a copy button, and kept current when the PR gets new commits.

## Why

GitHub's default squash message concatenates the branch's commit subjects, including review fix-ups; writing a good
message at merge time means re-reading the whole PR.

## Rejected

- The message only in the PR description: the description is written for reviewers (sizes, test runs, map notes),
  not as history.

## Consequences

Updating the merge plan when a PR opens or gets new commits includes writing or revising its squash message.

## Reopen when

The user switches to rebase merges only, or GitHub's squash message is taken from the PR description.
