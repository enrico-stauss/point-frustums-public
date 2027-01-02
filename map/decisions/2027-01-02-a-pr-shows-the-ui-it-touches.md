---
type: decision
status: active
date: 2027-01-02
description: A PR that touches something with a relevant UI contains screenshots of that part of the UI
related: [../processes/code-quality.md, 2026-12-21-feedback-goes-on-the-pr.md]
superseded_by:
---

# A PR shows the UI it touches

## Decision

The user asked (2027-01-02) that whenever a PR touches something that has a relevant UI, the PR contains screenshots that
show this part of the UI. When, what and how: [code-quality](../processes/code-quality.md#screenshots-in-a-pr).

"Touches" includes a change behind the page: a new state or field that it shows. If the UI for a feature is missing, the PR
says so.

## Why

The plugins for machines behind hosts came as three PRs without a UI, which one of them said in its last line: the user
had to ask whether there was one. With pictures a reviewer sees what a change does without building it, and a missing UI is noticed.

## Rejected

- **Pictures committed to the repository:** they stay in its history for good and are outdated by the next change.
  `gh pr create --attach` uploads them to the PR.
- **Only a preview server:** it shows more, but it is gone after the merge and reachable only in the user's network.

## Consequences

The repository is public, so the pictures come from a server with invented hosts and projects, never from the live one.

## Reopen when

`gh` can no longer upload pictures, or CI takes them for every PR.
