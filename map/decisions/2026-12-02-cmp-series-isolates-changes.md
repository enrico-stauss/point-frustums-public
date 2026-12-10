---
type: decision
status: active
date: 2026-12-02
description: The cmp series tests one change at a time against cmp-max and keeps that baseline; winners are combined later
related: [../processes/run-experiment.md, ../findings/2026-12-05-cmp-max-muon-beats-adamw.md]
superseded_by:
---

# One change per run against cmp-max

## Decision

Each cmp run isolates one change against `cmp/cmp-max`; the winners are later combined into one long final training (sharing combined with ub4 only if sharing helps). A group keeps its baseline even when a run beats it (cmp stays on cmp-max although Muon won, user 2026-12-05); a better result starts a new group with it as the baseline.

## Why

Clean attribution of each change at 12 epochs, single seed.

## Rejected

- Moving the baseline to each winner: it breaks comparability within the series.

## Consequences

Runs with more than one change (e.g. cmp-tfe-rope-muon) need an explicit uncertainty naming the confound.

## Reopen when

The series ends; then plan the combined run and the next group.
