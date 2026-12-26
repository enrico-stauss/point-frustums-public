---
type: decision
status: active
date: 2026-12-25
description: A ledger holds one feature level per prediction; the project's model fills it in, expmgr only stores and shows it
related: [2026-12-15-media-types-and-canonical-sample.md, ../objects/tooling/expmgr.md, ../objects/model/point-frustums-runtime.md]
superseded_by:
---

# The model names the level of a prediction, expmgr shows it

## Decision

A ledger's detections carry one feature level each (`dets.level`), next to the names of the levels and a sentence on
what "comes from a level" means (meta `levels`). The model writes both: `detection_levels` and the `level` of
`get_detections`. expmgr receives the level and shows how the predictions spread over the levels in the Duel, without
knowing what a level is.

- PointFrustums: the pyramid level whose head predicted the box.
- PointPillars: one head reads all levels, so it is the level that adds most to the class score. The logit is a sum over
  the levels; each part counts relative to its mean over the frame.

## Why

What a level is depends on the architecture, which expmgr must not know (rule 11 of code-quality, expmgr).

## Rejected

- **A share per level for each prediction:** exact for PointPillars, but trivial for PointFrustums and one more shape
  for expmgr to know.

## Consequences

- The two models' levels answer different questions; the Duel prints each rule next to the run's name.
- For PointPillars one level per prediction hides the smaller parts: per class the largest part is nearly always the same
  level (all cars l1, 93 % of the buses l2), although l1 adds only 79 % to a car's score and l2 54 % to a bus's.
- Ledgers from before have no levels and must be built again, with code that has this change and still builds the model.

## Reopen when

The smaller parts matter for a choice about the PointPillars backbone; then the shares are stored, not the largest.
