---
type: decision
status: active
date: 2026-12-06
description: Object insertion synthesizes simple meshes ray-cast per sweep with z-buffer occlusion; no copy-paste; lidar-only runs
related: [../findings/2026-12-06-raw-lidar-format.md, ../uncertainties/2026-12-06-insertion-shortcut-learning.md]
superseded_by:
---

# Physically consistent object insertion

## Decision

- Only synthesis from simple parametric 3D models; no copy-paste and no aggregated shapes (domain gap accepted).
- Ray casting from the real 32-beam elevation grid per sweep, z-buffer occlusion in both directions, placement from the nuScenes map expansion, moving targets with per-sweep poses along lanes, velocity target = absolute velocity in the sensor frame.
- Config per class: rate (expected objects per sample) and distance-bin weights, aimed at sparse data and weak recall.
- Not combined with camera or radar fusion.

Branch `object-insertion` (off `muon`), worktree `training_logs/code-insertion`. Experiment `cmp/cmp-max-insert` (fork of cmp-max, config diff = only the augmentation) queued; `insert/muon-insert` is a leftover draft.

## Why

BEV copy-paste puts an object and the points behind it in the same frustum cell, which no sensor produces.

## Rejected

- Copy-paste from a train instance bank; re-exporting the dataset with ring and sweep columns (not needed: sweeps from timestamps, rays from the beam grid).

## Consequences

About 115 ms per sample on CPU.

## Reopen when

`cmp-max-insert` results are in.
