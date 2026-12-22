---
type: process
universe: live
status: verified
description: Keep a long agent session cheap - fewer turns by batching calls, and small tool results
verified: 2026-12-22 @ 8443bf3
consumes: []
produces: []
---

# token-efficiency

Do the same work in fewer turns, with less text per tool result.

## Input → Movement → Output

Input: a task that takes more than a few tool calls, or a brief for a subagent. Movement: plan the calls so that independent ones share a turn, and cut each result to what the next step needs. Output: the same result and the same checks, with less context read again.

## Why this shape

Every turn reads the whole context again. In one long session (the Colab host work, PR #162; 381 turns, 418 calls) that was 83 M tokens of cache reads, about 218 k per turn, against 0.38 M tokens of output. By price, cache reads were about 58 % of the cost, cache writes 29 % and output 13 %. 364 of the 381 turns made a single call. The long command prefixes that stand out in a transcript are a small part of it (about 1 %).

## Steps

1. **Batch independent calls.** Before each call, ask what else is already known to be needed, and send it in the same turn: parallel tool calls, or one command that prints several labelled sections. In particular:
   - read all files a change touches before the first edit;
   - make related edits in one go, but never two parallel edits to one file;
   - chain build, tests and the filter on their output, and stop the chain at the first failure.

   Calls that depend on an earlier answer stay separate. Estimated saving: 7-14 %.
2. **Print only what the next step needs.** Use `grep -n` with context or a line range instead of a whole file; cut logs to results and errors, and keep the full log in a file. Do not show the same file again; note the lines and signatures the first time (one file was shown 11 times). Never cut the error text or the exit status of a failure. Estimated saving: 5 %.

A brief for a subagent links this card and names the reads that can go together.

Being told is not enough for step 1: in the follow-up work of the same session, with these steps known, the mean result fell from 3.2 k to 1.7 k characters, but 154 of 159 turns still made a single call. The two parts were different work, so this is an indication, not a controlled comparison.

**Not adopted:** a sourced env file that shortens repeated paths. It would save about 1 % and hides which worktree a command runs in.

## If you change this

- **Hits:** how agents and subagents work in this repo, and what a session costs.
- **Does not hit:** the checks. Saving tokens is never a reason to skip a test, a check or a read that is needed ([code-quality](code-quality.md)).

## Surfaces

| Surface | Role |
|---|---|
| agents | follow the steps, and link this card in a subagent's brief |

## See

- Process: [start-a-change](start-a-change.md), [code-quality](code-quality.md)
