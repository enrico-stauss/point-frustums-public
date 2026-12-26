---
type: process
universe: live
status: verified
description: Use GitHub from an agent shell - where gh is, reading PRs, checks and CI logs, opening a PR, what stays with the user
verified: 2026-12-26 @ ebe9c26
consumes: [start-a-change.md, code-quality.md]
produces: []
---

# use-github

Read and write PRs, reviews and CI results of this repo from an agent's shell.

## Input → Movement → Output

Input: a branch to open as a PR, or a PR, review or CI run to read. Movement: use the harness's own GitHub tools if it has them, else `gh` by its full path. Output: the PR, review or answer, with its link in the reply to the user.

## Why this shape

`gh` is installed and logged in, but not on the PATH of an agent's shell, so a bare `gh` fails with "command not found". Agents took that for a missing tool and searched for it or gave up.

## Steps

1. **Pick the tool.** If the harness has PR and CI tools (T3 Code: `pull_request_*`, `ci_logs`, `ci_rerun`), use those. For everything else: `/opt/homebrew/bin/gh`. Do not install it or log in again. If it reports that it is not logged in, ask the user. Never print the token.
2. **Mind the audience.** The repo is public, and everything is posted under the user's account: no credentials, host addresses, personal details or private links in a PR, review, comment or issue, and no AI attribution (hard rule 1). `@name` notifies that person, so put decorators and the like in backticks.
3. **Read** (from any worktree; `gh` finds the repo by its remote):

   | To see | `/opt/homebrew/bin/gh ...` |
   |---|---|
   | open PRs, one PR, its diff | `pr list`, `pr view <n>`, `pr diff <n>` |
   | the conversation and reviews | `pr view <n> --comments` |
   | the inline review comments (not in the above) | `api "repos/{owner}/{repo}/pulls/<n>/comments"` |
   | CI of a PR (exit code 8: still pending) | `pr checks <n>` |
   | why a run failed | `run view <run-id>` for its jobs and annotations, then `run view <run-id> --log-failed` |

4. **Open a PR.** When you may: hard rule 2. `git push -u origin <branch>` (plain `git`, over SSH), then `/opt/homebrew/bin/gh pr create --base main --head <branch> --title "..." --body-file <file>`. Use a body file, not `--body "..."`: the shell runs backticks inside double quotes. What the description must say: [code-quality](code-quality.md).
5. **Review a PR**: [code-quality](code-quality.md), Reviewing a PR.
6. **Report CI as it is.** "CI pending" until `pr checks` shows every job as passed. A failed job gets its cause read before anything is run again.
7. **Leave to the user:** merging, closing PRs, deleting branches, repository settings.

`gh` ends some answers with a hint to wait with `gh event listen`. It delivered no event here when a PR was merged (2026-12-15); use the harness's PR watch, or poll.

## If you change this

- **Hits:** how every agent opens, reads and reviews PRs.
- **Does not hit:** when a PR may be opened ([start-a-change](start-a-change.md)) and what it must meet ([code-quality](code-quality.md)).

## Surfaces

| Surface | Role |
|---|---|
| agents | read PRs and CI, open PRs, post reviews |
| the user | merges, closes, deletes branches; renews the `gh` login |

## See

- Process: [start-a-change](start-a-change.md), [code-quality](code-quality.md), [test-and-build](test-and-build.md) (the CI jobs)
- Decision: [a finished feature opens its PR](../decisions/2026-12-21-finished-feature-opens-its-pr.md), [feedback goes on the PR](../decisions/2026-12-21-feedback-goes-on-the-pr.md)
