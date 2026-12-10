---
type: process
universe: live
status: verified
description: Build the extension and run the tests on CPU from a worktree, without touching the GPU
verified: 2026-12-08 @ 582357e
consumes: [../objects/ops/segment-attention.md, ../objects/ops/box-iou-nms.md]
produces: []
---

# test-and-build

A code change in a worktree is checked by the pytest suite on CPU.

## Input → Movement → Output

Input: a worktree with a change. Movement: make sure the compiled extension `point_frustums/_C*.so` exists for its `ops/csrc`, then run pytest on CPU with the device cases deselected. Output: a pass, or failures to fix.

## Why this shape

Trainings run on MPS for days; a test on MPS competes for the GPU and memory. Device-specific cases carry `mps` / `metal` in their ids, so `-k` deselects them.

## Steps

1. Python is the main checkout's `.venv` (Python 3.14). From a worktree, import that worktree's package: `PYTHONPATH=$PWD <repo>/.venv/bin/python -P -m pytest test -k "not mps and not metal"` (verified 2026-12-08 on `test/geometry`).
2. A fresh worktree has no `_C*.so`. If `point_frustums/ops/csrc` and `setup.py` are unchanged, copy it from a worktree at the same csrc state (expmgr keeps a cache in `training_logs/expmgr/ext/`); else build in place with `python setup.py build_ext --inplace` (the command expmgr runs, `tools/expmgr/src/app.rs:1051` on branch `expmgr`). CUDA builds only with `FORCE_CUDA=1` or a CUDA device.
3. Lint: `pre-commit run --files <changed files>` (ruff check, ruff format, pycln; line length 120). Never skip hooks.
4. MPS/Metal tests run only when no training is running and the user agrees.

## If you change this

- **Hits:** every agent's verification loop.
- **Does not hit:** expmgr's own tests (`cargo test`, `python -m pytest python/tests` in `tools/expmgr`).

## Surfaces

| Surface | Role |
|---|---|
| agents, user | run it before every commit |

## See

- Objects: [segment-attention](../objects/ops/segment-attention.md), [box-iou-nms](../objects/ops/box-iou-nms.md)
- Upstream conventions: [upstream-agent-docs](../_shared/upstream-agent-docs.md)
