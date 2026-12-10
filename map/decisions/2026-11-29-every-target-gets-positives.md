---
type: decision
status: active
date: 2026-11-29
description: Every target should get positives, also early in training - pursued through the assignment (quality-mass k), not a forced repair step
related: [2026-11-29-quality-mass-dynamic-k-for-cmp.md, ../findings/2026-11-29-ot-stage2-runs.md, ../findings/2026-11-29-quality-mass-k-screen.md, ../objects/model/target-assignment.md]
superseded_by:
---

# Every target gets positives, through the assignment and not through a repair

## Decision

The target assignment should give every target positives, including at random init. This is the user's goal. It is pursued by choosing an OT variant that misses few targets: quality-mass dynamic k. A repair step that forces at least one positive per target after the OT was tried and dropped by the user, along with the no-lidar filter.

## Why

A target without positives gets no gradient for its box, and that hits the small and distant objects first. The quality-mass screen showed this variant misses far fewer targets at random init: 0.9% vs 3.6% ([screen](../findings/2026-11-29-quality-mass-k-screen.md)).

## Rejected

- **A repair step** (at least one positive per target after the OT): dropped by the user in the stage-2 runs ([stage 2](../findings/2026-11-29-ot-stage2-runs.md)). The goal stays; this mechanism was not adopted.

## Consequences

Missed targets are a criterion when changing the assignment. Watch the "TargetAssignments/Missed Targets" metric, which is cumulative by design, whenever the pre-assignment or the OT changes. Pre-assignment and OT changes are on hold for now (user, December 2026).

## Reopen when

The missed-target share rises noticeably, e.g. with a new grid, a new FPN level split or insertion. Or the assignment work resumes.
