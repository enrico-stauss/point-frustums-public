---
type: decision
status: active
date: 2026-12-05
description: PointPillars reference run cmp/pointpillars - same cell count as l0, anchor head, cmp-max optimizer
related: [../uncertainties/2026-12-05-pointpillars-comparability.md]
superseded_by:
---

# PointPillars as an external reference

## Decision

`cmp/pointpillars`: 120x120 pillars of 0.853 m (+-51.2 m), the same cell count as the baseline l0; paper-style anchor head; ~2.35M parameters (baseline 2.44M); AdamW wd 0.01 and OneCycle peak 5e-3 as cmp-max. Code in its experiment worktree (`point_frustums/models/point_pillars.py`), base 45fb0d9.

## Why

A BEV reference at equal cell count and budget separates the frustum representation from the rest of the pipeline.

## Rejected

- None recorded.

## Consequences

About 11% of targets lie outside the grid, and the repo NDS has no range filter.

## Reopen when

The comparability question is settled.
