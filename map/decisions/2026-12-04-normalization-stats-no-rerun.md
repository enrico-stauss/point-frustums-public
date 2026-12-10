---
type: decision
status: active
date: 2026-12-04
description: Keep the mini-based lidar normalization; adopt the full-split values in the next baseline that changes anyway
related: [../findings/2026-12-04-lidar-normalization-stats.md]
superseded_by:
---

# No rerun for the lidar normalization stats

## Decision

Keep the current Normalize values for the running series; use the full trainval-train statistics in the next baseline that changes for other reasons.

## Why

Under the old values the decorated inputs are already about N(0, 1).

## Rejected

- A dedicated rerun with the new values.

## Consequences

Two decorator scales stay off (delta_r, delta_z std ~0.45) until then.

## Reopen when

A new group baseline is created.
