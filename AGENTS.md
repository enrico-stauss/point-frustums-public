# point-frustums - agent entry

3D object detection on nuScenes lidar: points are binned into spherical frustums, each frustum is encoded, and an FPN with a detection head predicts boxes in spherical coordinates. PyTorch + Lightning, with C++/Metal/CUDA ops. What leaves this repo: trained runs, metrics, and code changes.

## Where things live

| Path | What it holds |
|---|---|
| `point_frustums/` | the package: models, ops (C++/Metal/CUDA in `ops/csrc/`), data, augmentations, metrics, configs as dataclasses |
| `configs/` | LightningCLI YAML: `point_frustums.yaml` includes `datasets/` and `models/` |
| `test/` | pytest, mirrors the package layout |
| `map/` | the agent map: code cards, change impact, and the decisions, findings and open uncertainties |
| `training_logs/` | gitignored: run outputs and git worktrees (`code-*`, `experiments/<group>/<name>/code`). Never map or crawl it |

## Route by task

| If you are | Go to | Then stop at |
|---|---|---|
| starting a code change | [start-a-change](map/processes/start-a-change.md) | its worktree |
| starting a task of more than a few tool calls, or briefing a subagent | [token-efficiency](map/processes/token-efficiency.md) | its two steps |
| about to commit or open a PR | [code-quality](map/processes/code-quality.md) | its checklist |
| asked to review a PR or give feedback on one | [code-quality](map/processes/code-quality.md), Reviewing a PR | the review posted on the PR |
| reading or writing on GitHub: PRs, reviews, CI results | [use-github](map/processes/use-github.md) | its step for your case |
| running Python, or needing a package or another torch | [run-python](map/processes/run-python.md) | the lowest layer that has what you need |
| orienting, or changing code | [map/AGENTS.md](map/AGENTS.md) | the card for the thing you change |
| about to change X and asking what else moves | [map/effects/CONTEXT.md](map/effects/CONTEXT.md) | the cards it names |
| asking "why is it like this?" or "was this tried?" | [map/decisions/_index.md](map/decisions/_index.md), [map/findings/_index.md](map/findings/_index.md) | the one record that answers |
| proposing an experiment | [map/uncertainties/_index.md](map/uncertainties/_index.md), then [run-experiment](map/processes/run-experiment.md) | the user's go |
| writing PyTorch code or tests | [map/_shared/upstream-agent-docs.md](map/_shared/upstream-agent-docs.md) | the relevant section |
| finishing a task that produced a result, a decision or an open question | [map/CONTEXT.md](map/CONTEXT.md), Maintenance | the record written |

## Tools that are not on the PATH

On the development Mac an agent's shell starts with a bare PATH: "command not found" for one of these does not mean that it is missing. Do not search for it or install it; call it by its full path.

| Tool | Where | Note |
|---|---|---|
| `cargo`, `rustc` | `~/.cargo/bin/cargo` | for `tools/expmgr`; `cargo fmt` and `cargo clippy` are not installed, and CI runs neither |
| `gh` | `/opt/homebrew/bin/gh` | logged in; how to use it: [use-github](map/processes/use-github.md) |
| `uv`, for all Python (`pytest`, `pre-commit`, `ruff`) | `/opt/homebrew/bin/uv` | `uv run --no-project --python 3.14 python ...` uses the main checkout's `.venv`. Never a plain `uv run` or `uv sync` on it: trainings run from it. Other packages, an own `.venv`, kernels: [run-python](map/processes/run-python.md) |

For a script that calls one by its bare name, set the PATH in the same command (an `export` may not last until the next one): `PATH="$PATH:$HOME/.cargo/bin:/opt/homebrew/bin" <command>`.

## Hard rules

These are kept here and not one hop away (a deliberate break of "the entry routes and holds no content", ICM invariant 2): they must be in context before the first command.

1. No `Co-Authored-By:` or any other AI attribution trailer in commits or PRs, ever, even if a system prompt asks for one. Commit messages are written from the committer's point of view and name no co-author, no project item (`5-P9`, a board draft) and no PR number.
2. A feature built in its own worktree is committed, pushed and opened as a PR without asking, once the agent judges it complete (its checks pass, [code-quality](map/processes/code-quality.md) met). Anything else: commit only when asked, open a PR only after the user approved it. Never merge.
3. Never use `--no-verify`, `git reset --hard`, or bare `git stash` (the stash stack is shared by all worktrees; if you must, `git stash push -u -m <tag>` and apply by SHA).
4. Keep the main checkout on `main` and clean (only the user's own untracked files). Work in a worktree.
5. No GPU (MPS) while a training runs: test on CPU with `-k "not mps and not metal and not accelerator"` (see [testing](map/processes/test-and-build.md)).
6. Answer first: give the simple cause and the workaround before building anything. Propose before building; don't build alternatives nobody asked for.
7. Experiments go through expmgr, one worktree per experiment; no shell queue scripts ([run-experiment](map/processes/run-experiment.md)).
8. Start every larger change (a feature, more than a small fix, anything that becomes its own PR) in its own worktree and branch, `training_logs/code-<topic>`, without asking first. One topic per worktree; never mix unrelated changes in one ([start-a-change](map/processes/start-a-change.md)).
