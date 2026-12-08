---
type: finding
status: current
basis: measured
date: 2026-12-06
description: Object duel - Muon gains recall in every range bin; PointPillars finds cars from their own points, PF uses context
related: [2026-12-05-cmp-max-muon-beats-adamw.md, ../uncertainties/2026-12-05-pointpillars-comparability.md]
superseded_by:
---

# Duel: Muon everywhere, PointPillars vs context

## Result

- cmp-max-muon: +5.1 recall over cmp-max in every distance bin.
- PointPillars (epoch 2) finds cars from their own points (solo 37%, ghost 0%), while PointFrustums uses context (cars ghost 10%, solo 10%).

## How it was measured

expmgr ledgers (`<run>/ledgers/*.db`) with ghost / solo / void context probes; Duel tab.

## Caveats

PointPillars at epoch 2 only.

## Implies

Muon is a candidate for the combined final run.
