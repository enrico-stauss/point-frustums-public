---
type: finding
status: current
basis: measured
date: 2026-11-28
description: With good predictions, positives per target far exceed the dynamic k (entropic mass spread, argmax decoding)
related: [../objects/model/target-assignment.md]
superseded_by:
---

# Positives per target can far exceed k

## Result

The plan's column mass is about k, but entropic OT spreads it over many predictions, and argmax decoding counts all of them. Within the receptive-field candidates the best predictions are always assigned.

## How it was measured

End-to-end test of the assignment (PR #25).

## Caveats

Qualitative.

## Implies

`limit_positives_to_k` (branch `ot-quality-mass-k`) caps this.
