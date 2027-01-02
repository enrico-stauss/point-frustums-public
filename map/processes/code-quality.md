---
type: process
universe: live
status: verified
description: Keep code small, readable and restart-safe - the checks before a commit, and the extra rules for expmgr
verified: 2026-12-13 @ 06322dc
consumes: [start-a-change.md]
produces: []
---

# code-quality

Check a change against these rules before committing it; a rule that cannot be met is named in the PR description with the reason.

## Input → Movement → Output

Input: a change in a worktree, ready to commit. Movement: check it against the rules for all code, and for `tools/expmgr` also against the expmgr rules; fix what fails or name it in the PR. Output: a PR whose size follows from its feature, with a test for each behaviour change.

## Why this shape

The line count of expmgr grew fast with its features, and the quality review of 2026-12-13 (`training_logs/code-expmgr-quality/REVIEW.md`, 49 findings) traced most bugs to a few habits: several copies of one loop drifting apart, multi-step changes without a restart story, partial updates that replaced state, and refusals without the next step. The fix sweep of 2026-12-19 (PRs #129-#152) found most remaining bugs on paths the daily setup (one Mac, MPS, one process, default config, ordinary inputs) never runs: degenerate inputs, config keys without effect, DDP and CUDA, and untrusted web input. Each rule below names the findings or PRs it would have prevented, so it can be dropped once it prevents nothing.

## Steps

### All code

1. **Size.** A file over ~800 lines or a function over ~80 (Rust, Python, JS) is split in the same PR that grows it past that, by responsibility, with no behaviour change in the split commit.
2. **Reuse before writing.** Search for an existing helper first. A second copy of a logic block becomes one shared function in the same PR (S2: five directory walks, S4: five reads of a run record, S8).
3. **Delete in the same PR.** Code a change makes unused (paths, options, fallbacks, compatibility shims) goes with it. A deprecation carries a removal condition (S7). Anything kept temporary by intent (a fallback, a shim, a deferred step) gets a line in
   [temporary](../temporary.md) with its removal condition, and a `TEMPORARY: see map/temporary.md` comment at the spot,
   in the same PR.
4. **No speculative generality, as little abstraction as the code needs.** No option, trait or parameter without a current caller. The interfaces decided in `training_logs/plans-2026-12/ARCHITECTURE.md` are the only allowed shapes ahead of need. Prefer direct, concrete code: a function, class or layer exists because it has more than one caller or names a real concept of the domain, not to wrap a single call; a change that leaves an abstraction with one trivial use inlines it.
5. **The standard library and existing dependencies first.** A new dependency needs one sentence in the PR on why.
6. **Readable first.** Names say what a thing is; a function does one thing at one level of abstraction; comments state intent (why it is so, what must hold, what was ruled out) and never restate what the code does; three plain lines beat a clever one-liner; lines with logic stay under ~120 characters (Y2).
7. **Size in the PR.** The PR description states lines added and removed; growth needs a feature behind it. A plan names its expected size, and a PR past ~1.5x of it stops and explains before it goes on.
8. **Tests.** Every behaviour change ships a test that fails without it; every bug fix ships the test that reproduces the bug. Where that is not possible yet (no web tests), the PR says so. A Python test has a short docstring that starts with "Ensure that" and names the behaviour it expects (`"""Ensure that a resumed run keeps its first dataset record."""`).
9. **Errors explain the fix** in one sentence: what was refused, for which id, and the next command (Y1, B9).
10. **Docs move with code.** A change to a mapped object updates its card, and a changed CLI command or route updates the README, in the same PR.
11. **Degenerate inputs.** An op, loss, metric or assignment change gets a test with an empty batch, zero mass or no candidates, and NaN/Inf where they can arrive; float32 keys, sums and angles are checked at their limits (#132, #137, #144, #146, #150).
12. **A config key has an effect.** A new or changed key gets a test that a non-default value changes the behaviour; values are passed on, not dropped, and paths are resolved against a stated base (#131, #133, #136, #148). An exception is caught only by its type, and an unexpected one is raised again (#148).
13. **Name the paths you did not run.** The PR says which of DDP, CUDA and a device move (`.to()`, buffers vs plain attributes) the change touches and which were run; an untested one gets a CPU test that imitates it (`ddp_spawn` on gloo, a mock runtime) or is named as untested (#136, #143, #144).
14. **Screenshots of the UI it touches.** A PR that touches something with a relevant UI shows that part of the UI in its description: see [Screenshots in a PR](#screenshots-in-a-pr).

### expmgr (`tools/expmgr`)

1. **Intent, act, reconcile.** A multi-step change of process or git state writes what it is about to do to the DB before the side effect, and `recover` (`tools/expmgr/src/app/mod.rs`) finishes or undoes each intent at startup. An in-memory task that outlives a request needs its restart story in the PR (B5, B6, B7, B10).
2. **A test restarts the server in each new window.** A change to the scheduler, executor, jobs or rebase gets a test over the `Local` transport that restarts the server between two of its writes (see the `*_cut_short_by_a_restart_*` tests in `tools/expmgr/tests/lifecycle.rs`).
3. **One server per state dir.** Tests and agents run their own `--state` and port (a rehearsal: a copy of the state, port 8771, queue held); never the live state at `training_logs/expmgr` while it serves (B2).
4. **Updates merge, never replace.** A PATCH changes only the keys it names; server-owned keys (`resume_from`) cannot be set or dropped by clients; the UI sends only what it edits (B1).
5. **Periodic loops isolate items.** A tick logs one item's error and goes on with the others (B4, B11).
6. **Status from the strongest evidence:** the process's exit code, then the run's own record, then absence. A message suggests an action only if the evidence supports it (B9).
7. **No blocking calls on async threads** (processes, SQLite, directory walks): `spawn_blocking` or `tokio::process` (D2).
8. **One path per concern:** one monitor path, one checkpoint walker (`files::walk`), one config resolver. Before adding a loop over the same things, find the existing one (D1, S2, S3).
9. **Migrations** are additive, run in one transaction, and are tested on a database of the schema before them (B17, T7). A change that an older binary would misread raises `SCHEMA_VERSION` (`tools/expmgr/src/db/version.rs`, the rule is there; a test pins the schema to it).
10. **UI, CLI and API parity.** A new action lands in all three, or the PR names the gap; `every_ui_action_has_a_command` in `tools/expmgr/src/cli.rs` lists them (D3, T9).
11. **No project knowledge in the core.** No dataset, model or framework names in `src/` or `python/expmgr/` outside adapters (A4 of ARCHITECTURE.md; the open leaks are D4).
12. **Argv only.** Commands are argv vectors; paths are never interpolated into shell strings.
13. **Untrusted input stays contained.** A path from a request resolves inside the repo or the state dir, or is refused; every field the UI shows from a run, a config or a dataset is escaped (`esc`, `textContent`), and a link is checked before it becomes an `href` (#134, #151).
14. **Web:** no function over ~80 lines; a redraw never discards what the user typed (`morph` in `web/js/core.js`, B14); a page change is checked with `dev/ui_check.py` against a rehearsal server, with no JavaScript errors.

## Screenshots in a PR

**When.** The PR changes a page, a dialog, a chart or a view (expmgr's web UI, a view in `.expmgr/views/`), or it changes
behind them what they show: a state, a field of the API, an error text a page prints. If a feature has no UI yet though
a user would look for it there, the PR says so and names what comes later. A PR that no page shows needs none.

**What.** Each state that the PR adds or changes, on a desktop (about 1440 px wide) and on a phone (about 390 px), with
data as a user has it. Look at each picture before it goes up, and fix what is cut off or overlaps. For a change of
something there before, also the state before it. A later push that changes the look replaces the pictures.

**How.** Take them with `tools/expmgr/dev/browser.py` against a server of its own (`--state`, `--repo`; never the live
one). Put each into the body file as a markdown image with its local path
(`./hosts-phone.png`) and a text that says what it shows, and upload them with the PR:

```sh
gh pr create --base main --head <branch> --title "..." --body-file pr.md --attach ./hosts-desktop.png --attach ./hosts-phone.png
gh pr edit <n> --body-file pr.md --attach ./hosts-desktop.png     # a PR that is open already
```

`gh` puts the address of the upload in the place of each path. Do not commit the pictures.

**The repository is public**, and so is each picture: no account, address, host name, project id, home directory or
token of anybody. Use invented hosts and projects, and crop what is beside the point.

## Reviewing a PR

Asked for feedback on a PR, post it on the PR itself: one review (`gh pr review <n> --comment --body-file ...`), with
inline comments where a finding has a line. The chat gets one or two lines: how many findings, the most severe one,
and the link. The findings are not repeated in the chat. The PR then holds the review next to the code it concerns,
and the author (agent or user) works through it there. Missing screenshots of a UI it touches are a finding ([decision](../decisions/2026-12-21-feedback-goes-on-the-pr.md)).

`gh pr view <n> --comments` leaves out the inline comments: read them with `gh api "repos/{owner}/{repo}/pulls/<n>/comments"`.
`gh pr checks <n>` exits with 8 while checks are pending; `gh run view <run-id> --log-failed` shows why a job failed.

## If you change this

- **Hits:** every PR's checklist, and the code review instructions that cite these rules.
- **Does not hit:** code already merged; rules apply to the next change that touches it.

## Surfaces

| Surface | Role |
|---|---|
| agents | check a change before committing; name unmet rules in the PR; post reviews on the PR |
| the user | decides on exceptions in review |

## See

- Process: [start-a-change](start-a-change.md), [test-and-build](test-and-build.md)
- Decision: [feedback goes on the PR](../decisions/2026-12-21-feedback-goes-on-the-pr.md), [a PR shows the UI it touches](../decisions/2027-01-02-a-pr-shows-the-ui-it-touches.md)
- Objects: [expmgr](../objects/tooling/expmgr.md)
- Source: `training_logs/code-expmgr-quality/REVIEW.md` (findings by id), `training_logs/plans-2026-12/ARCHITECTURE.md`
