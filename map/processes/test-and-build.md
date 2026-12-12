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

1. Python is the main checkout's `.venv` (Python 3.14). From a worktree, import that worktree's package: `PYTHONPATH=$PWD <repo>/.venv/bin/python -P -m pytest test -k "not mps and not metal and not accelerator"` (verified 2026-12-12; `accelerator` catches `test_ledger`'s device test, which picks MPS when present).
2. A fresh worktree has no `_C*.so`. Without one, the editable install would load the main checkout's binary, which may be older than the worktree's `ops/csrc`; `point_frustums/__init__.py` (`_check_extension`) now refuses that at import (2026-12-12: a stale main-checkout binary made `test_nms_matches_reference[0.3-cpu]` fail). Copy `_C*.so` only from expmgr's cache entry for the same csrc state (`training_logs/expmgr/ext/`, keyed by the sources), never from the main checkout; else build in place with `python setup.py build_ext --inplace` (CPU compile, no GPU). CUDA builds only with `FORCE_CUDA=1` or a CUDA device.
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
