---
type: decision
status: active
date: 2026-12-19
description: Remove dead -DTORCH_DISABLE_PARALLEL_NATIVE from setup.py and enable OpenMP linking only PyTorch's libomp.dylib on macOS
related: [../processes/test-and-build.md]
superseded_by:
---

# Remove `-DTORCH_DISABLE_PARALLEL_NATIVE` from `setup.py` and enable OpenMP

## Decision

Remove `-DTORCH_DISABLE_PARALLEL_NATIVE` from `setup.py` on macOS (branch `fix-kernels-cpu-cuda-metal`, PR #139), pass `-O3` and OpenMP flags when building `point_frustums._C`, and on macOS link only against PyTorch's bundled `torch/lib/libomp.dylib` (emitting a warning and falling back to single-threaded if `omp.h` or PyTorch's `libomp.dylib` is missing).

## Why

- `-DTORCH_DISABLE_PARALLEL_NATIVE` was added in `629e68cc` as part of a macOS "leaked semaphore" workaround (`MACOS_SEMAPHORE_FIX.md`), but PyTorch's headers and runtime do not read that macro at all — it is a no-op.
- Without `-fopenmp` (Linux) or `-Xpreprocessor -fopenmp` (macOS), `_OPENMP` is undefined in extension translation units, causing `ATen/ParallelOpenMP.h` to compile `at::parallel_for` as a single-threaded loop. Enabling OpenMP speeds up all CPU ops by 2.5–6× with no algorithmic change.
- Linking a separate Homebrew `libomp.dylib` alongside PyTorch's bundled `libomp.dylib` risks loading two OpenMP runtimes in one process ("OMP: Error #15"). Using `omp.h` from Homebrew/`LIBOMP_PREFIX` while linking strictly against `torch/lib/libomp.dylib` shares PyTorch's thread pool and avoids duplicate runtimes.

## Rejected

- Keeping `-DTORCH_DISABLE_PARALLEL_NATIVE` for safety: dead macros mislead future contributors into thinking native parallelism is disabled or unsafe.
- Linking Homebrew's `libomp.dylib` as a fallback when PyTorch has none: risks OMP Error #15 if PyTorch statically links or loads a different OpenMP runtime.
- Silently building single-threaded when `omp.h` is missing: hides a multi-fold CPU slowdown; printing a build warning makes the fallback visible while keeping macOS CI green when Homebrew `libomp` is absent.

## Consequences

- Do not re-add `-DTORCH_DISABLE_PARALLEL_NATIVE` to `setup.py`.
- On macOS, enabling OpenMP in local builds requires `omp.h` (e.g. `brew install libomp` or `LIBOMP_PREFIX`) and PyTorch's bundled `libomp.dylib`; otherwise `setup.py` warns and builds single-threaded.
- On Linux, `-fopenmp` links the system `libgomp` while PyTorch wheels bundle their own `libgomp` under a hashed name; both runtimes may be loaded in the same process, in which case `torch.set_num_threads` may not control the extension's OpenMP thread pool.

## Reopen when

PyTorch stops bundling `libomp.dylib` on macOS, Apple Clang ships OpenMP headers natively, or Linux CPU thread-pool control via `torch.set_num_threads` becomes important enough to link PyTorch's bundled `libgomp` directly.
