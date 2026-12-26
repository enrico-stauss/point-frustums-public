---
type: process
universe: live
status: verified
description: Build the extension and run the tests on CPU from a worktree, without touching the GPU; the same checks in GitHub Actions CI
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

1. Python runs through uv in the main checkout's `.venv` ([run-python](run-python.md)). From a worktree, import that worktree's package: `PYTHONPATH=$PWD /opt/homebrew/bin/uv run --no-project --python 3.14 python -P -m pytest test -k "not mps and not metal and not accelerator"` (verified 2026-12-12; `accelerator` catches `test_ledger`'s device test, which picks MPS when present).
2. A fresh worktree has no `_C*.so`. Without one, the editable install would load the main checkout's binary, which may be older than the worktree's `ops/csrc`; `point_frustums/__init__.py` (`_check_extension`) now refuses that at import (2026-12-12: a stale main-checkout binary made `test_nms_matches_reference[0.3-cpu]` fail). Copy `_C*.so` only from expmgr's cache entry for the same csrc state (`training_logs/expmgr/ext/`, keyed by the sources), never from the main checkout; else build in place with `/opt/homebrew/bin/uv run --no-project --python 3.14 python setup.py build_ext --inplace` (CPU compile, no GPU). With another torch than the main `.venv`'s, always build, never copy. CUDA builds only with `FORCE_CUDA=1` or a CUDA device.
3. Lint: `/opt/homebrew/bin/uv run --no-project --python 3.14 pre-commit run --files <changed files>` (ruff check, ruff format, pycln; line length 120). Never skip hooks.
4. MPS/Metal tests run only when no training is running and the user agrees.
5. Tests that need nuScenes v1.0-mini (the NDS cases, the incremental build) skip without it: they look the root up with `stored_data_root` (reads `.data-root.yaml`, never asks or writes), not `data_root_getter`. A new test that reads the raw dataset does the same.

## CI (GitHub Actions)

`.github/workflows/ci.yml` runs on every pull request and push to `main` (read-only token, no secrets; a new push to a PR cancels its running checks). Added 2026-12-13; the commands were checked on macOS, the jobs had not run on GitHub yet:

| Job | Runner | What |
|---|---|---|
| Lint | ubuntu | the pre-commit hooks on the files changed against the base (`main` does not pass them on all files yet) |
| CPU tests | ubuntu, macos-15 (arm64), windows | build the extension in place, `pytest test -k "not mps and not metal and not accelerator"`; Windows is `continue-on-error` (unsupported, shows what breaks) |
| CUDA build | ubuntu in `nvidia/cuda:13.2.1-devel` | `FORCE_CUDA=1` compile with the locked PyPI torch (CUDA 13.2) and an import; no GPU, no tests |
| expmgr | ubuntu, macos-15, windows | `cargo test --locked` (`EXPMGR_TEST_PYTHON` = the CI venv) and `pytest python/tests`; the web UI check (headless Chrome) and the Data page e2e on all three |

The environment (`.github/actions/python-env`): Python 3.14 via uv, `uv sync --frozen --no-install-project --group dev --group ndk` (the tests import the package from the checkout). On Linux torch and torchvision come from PyTorch's CPU index instead: `.github/scripts/torch_cpu.py` reads `uv.lock` and lists torch, torchvision and their Linux-only CUDA/triton dependencies for `--no-install-package`, then `uv pip install --no-deps` adds the CPU builds of the locked versions. `uv.lock` and `pyproject.toml` stay as they are, so a local `uv sync` is unchanged. Never `uv run` in a CI step after that: it would sync the PyPI torch back.

CI has no nuScenes data: a test that needs it must skip (step 5), and nothing may prompt (`data_root_getter` returns None without a terminal).

## If you change this

- **Hits:** every agent's verification loop.
- **Also hits:** CI (`.github/workflows/ci.yml`), which runs the same commands; a new test dependency goes into a `uv.lock` group that CI syncs (`dev`, `ndk`).
- **Does not hit:** expmgr's own tests locally (`cargo test`, `python -m pytest python/tests` in `tools/expmgr`); CI runs them as well.

## Surfaces

| Surface | Role |
|---|---|
| agents, user | run it before every commit |
| GitHub Actions | runs it on every pull request and push to `main` |

## See

- Objects: [segment-attention](../objects/ops/segment-attention.md), [box-iou-nms](../objects/ops/box-iou-nms.md)
- Upstream conventions: [upstream-agent-docs](../_shared/upstream-agent-docs.md)
