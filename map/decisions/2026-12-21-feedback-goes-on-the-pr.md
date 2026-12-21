---
type: decision
status: active
date: 2026-12-21
description: Feedback on a PR is posted on the PR as a review, not written out in the chat
related: [../processes/code-quality.md, 2026-12-21-finished-feature-opens-its-pr.md]
superseded_by:
---

# Feedback on a PR goes on the PR

## Decision

The user asked (2026-12-21) that an agent asked for feedback on a PR posts it on the PR directly, as one review with
inline comments where a finding has a line, instead of spelling it out in the chat. The chat gets a short note with the
number of findings, the most severe one and the link. Steps: [code-quality](../processes/code-quality.md), Reviewing a PR.

## Why

The user already attaches their own feedback to PRs (#155-#158), and the authoring agent works through it from there. A
review written into the chat has to be copied to the PR by hand, is lost with the conversation, and makes long replies.

## Rejected

- The review in the chat with a copy on the PR: two places to keep in sync, and the chat copy is the verbose part.

## Consequences

Reviews are public to whoever can read the PR. Replies to a review (what was fixed, what was not and why) also go on the
PR, as they already do.

## Reopen when

The user asks for a review in the chat, or a PR cannot take comments (a closed or foreign one).
