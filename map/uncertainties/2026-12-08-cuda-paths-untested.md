---
type: uncertainty
status: resolved
date: 2026-12-08
revisit: 2027-01-31
description: CUDA kernels (IoU, NMS, segment attention) compile from shared headers but were never built or run on CUDA
related: [../objects/ops/box-iou-nms.md, ../objects/ops/segment-attention.md]
resolved_by: ../findings/2026-12-18-cuda-ops-tested-on-t4.md
---

# Do the CUDA paths work?

## Why it matters

Training on a CUDA machine (or publishing the repo) would run untested kernels.

## What we know

All development is on macOS (CPU + MPS). The ReadMes in `point_frustums/ops/csrc/` state the CUDA ports are untested; NMS early stop is per warp in CUDA, untested.

## How to resolve

On a CUDA machine: build with the CUDA extension, run `pytest test/ops` with `cuda` devices, compare against CPU.

## Resolution

Resolved 2026-12-18: the IoU, NMS and segment attention kernels pass their tests on a T4 ([finding](../findings/2026-12-18-cuda-ops-tested-on-t4.md)), the Sinkhorn kernels too ([finding](../findings/2026-12-18-sinkhorn-kernels-on-t4.md)). CUDA stays untested in CI; run the tests on a Colab GPU after a kernel change.
