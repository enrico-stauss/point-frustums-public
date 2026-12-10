---
type: finding
status: current
basis: measured
date: 2026-12-05
description: ub4 alone helps (NDS 0.1165); adding lb2 hurts (0.099), mostly through traffic cones losing fine localization
related: [../uncertainties/2026-12-01-head-sharing-and-coarse-levels.md]
superseded_by:
---

# Upper bound 4 helps, lower bound 2 hurts small objects

## Result

- Final NDS / mAP: cmp-max-ub4 0.1165 / 0.0513, cmp-max 0.105 / 0.0525, cmp-max-ub4-lb2 0.099 / 0.048.
- ub4-lb2 AP by match distance (val): -24% at 0.5 m, -17% at 1 m, -5% at 2 and 4 m. On train frames it is better at 2/4 m but still worse at 0.5 m: precise localization is a resolution limit, plus a larger train/val gap.
- Small objects pushed off l0 lose precision (cones' l0 share 93% -> 65%); cones carry ~86% of the mAP drop (AP 0.150 -> 0.113); bus and trailer gain.
- Duel: ub4-lb2 is -2.8 recall vs cmp-max and -1.8 vs ub4 (-7.5 within 10 m).

## How it was measured

800 val + 800 unaugmented train frames, final checkpoints; scripts in a session scratchpad (not kept). Duel via expmgr ledgers.

## Caveats

Single seed.

## Implies

Keep ub4, drop lb2 (or apply the lower bound only to large objects).
