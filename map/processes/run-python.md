---
type: process
universe: live
status: verified
description: Run Python through uv - one shared main .venv, extra packages for one command, a worktree's own .venv, and what each means for the compiled kernels
verified: 2026-12-26 @ ebe9c26
consumes: [start-a-change.md]
produces: []
---

# run-python

Run Python, tests and tools through uv, in the main checkout's `.venv` unless the change needs other packages.

## Input → Movement → Output

Input: a command to run in a worktree. Movement: take the lowest layer below that has the packages it needs. Output: the command runs the worktree's code, and the main `.venv` stays as it was.

## Why this shape

Trainings and expmgr run from the main `.venv`, often for days. A plain `uv run` or `uv sync` is not read-only: it brings an environment in line with the current directory's project. Pointed at the main `.venv` from a worktree, it would make `point_frustums` and `expmgr` load from that worktree and, without `--group ndk`, remove `nuscenes-devkit` (dry run, 2026-12-26).

## Steps

`uv` is `/opt/homebrew/bin/uv` (not on the PATH). Run from the worktree's root.

1. **The main `.venv` (default).** `PYTHONPATH=$PWD /opt/homebrew/bin/uv run --no-project --python 3.14 python -P -m pytest ...`. All three parts matter:
   - `--no-project`: no lock, no sync, no build. uv takes the nearest `.venv` upwards: the worktree's own if it has one, else the main one.
   - `--python 3.14`: without it a `.python-version` in a parent directory can make uv skip the `.venv` and run the system's Python 3.9, with no warning.
   - `PYTHONPATH=$PWD`: the `.venv` maps `point_frustums` and `expmgr` to the main checkout. To run a changed `tools/expmgr/python`, add it: `PYTHONPATH=$PWD:$PWD/tools/expmgr/python`.

   A worktree outside the main checkout (e.g. `~/.t3/worktrees`) has no `.venv` above it. Name the main one instead of `3.14`: `--python "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv"`.
2. **Extra or other packages for one command.** Add `--with`, e.g. `--with 'moto[s3,server]>=5.1'` for `test/e2e`. uv lays them over the `.venv` for this call only, and a version given here wins. Start tools as `python -P -m <tool>`: a bare `pytest` runs in the main `.venv` and does not see the extra packages.
3. **The worktree's own `.venv`**, when the change edits `pyproject.toml` or `uv.lock`, or needs another torch for more than one command: `/opt/homebrew/bin/uv sync --frozen --no-install-project --group ndk --python /opt/homebrew/opt/python@3.14/bin/python3.14`. After an edit of the dependencies, run `uv lock` first. Step 1 then picks this `.venv` by itself. It shows as 1.2 GB, but takes about 40 MB once the packages are in uv's cache.
4. **The main `.venv` itself** is changed only on the user's go, and never while a training or an expmgr job runs. No `pip install`: it has no pip.

## Compiled kernels

The layers work for kernel builds too, because the build goes into the worktree (`point_frustums/_C*.so`) and not into a `.venv`: each worktree has its own kernels, also with the shared `.venv`.

- **C++ (CPU):** `/opt/homebrew/bin/uv run --no-project --python 3.14 python setup.py build_ext --inplace`, with the same `--with` as the run, if any. Built this way in all three layers, `test/ops` passes on CPU.
- **Another torch needs a rebuild.** The extension belongs to the torch it was built with, and nothing checks that: a build for 2.15 also imported under 2.14. The CPU op tests passed there, but PyTorch does not promise it.
- **Metal:** nothing to build. The kernels are compiled at runtime from the worktree's sources (`point_frustums/ops/metal.py`).
- **CUDA:** not on the Mac; see [test-and-build](test-and-build.md).
- **Local expmgr runs always use the main `.venv`,** and expmgr's cache of built extensions is keyed by `ops/csrc` and `setup.py`, not by the torch version. An experiment cannot bring its own torch on the Mac, and a new torch in the main `.venv` needs `training_logs/expmgr/ext/` emptied (on the user's go). Remote hosts get an environment per `uv.lock`.

## If you change this

- **Hits:** every agent's test loop, and the packages under running trainings (step 4).
- **Does not hit:** CI, which builds its own environment ([test-and-build](test-and-build.md)).

## Surfaces

| Surface | Role |
|---|---|
| agents | steps 1-3 |
| the user | agrees to changes of the main `.venv` |

## See

- Process: [test-and-build](test-and-build.md), [start-a-change](start-a-change.md)
- Decision: [Python goes through uv](../decisions/2026-12-26-python-through-uv.md)
- uv: [running commands](https://docs.astral.sh/uv/concepts/projects/run/), [syncing](https://docs.astral.sh/uv/concepts/projects/sync/)
