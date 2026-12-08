---
type: finding
status: current
basis: user-assessment
date: 2026-12-08
description: User's assessment - velocity and orientation are learned, slowly; the TFE is better on distant objects; aggregate mAVE hides it
related: [../uncertainties/2026-12-08-velocity-orientation-per-range.md, 2026-12-02-tfe-no-gain-over-max.md]
superseded_by:
---

# Velocity and orientation are learned slowly (user's assessment)

## Result

This is the user's assessment, not a metric: velocity and orientation are learned, slowly. Rendered point clouds show it, and the per-range duel shows the TFE doing better on distant objects. Aggregate mAVE hides this.

Measured context (2026-12-02): moving AVE 2.6-2.8 for all encoders vs 3.2 for a zero-velocity baseline; flip-insensitive AOE ~0.65-0.74 rad, flat across points in box.

## How it was measured

Visual inspection of renders, and the expmgr duel by range.

## Caveats

No per-range velocity or orientation metric backs it yet.

## Implies

Do not conclude "velocity is not learned" from aggregate mAVE; measure by range.
