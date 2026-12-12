---
type: decision
status: active
date: 2026-12-09
description: "Next series baseline: Muon, square 0.75 deg cells (56x480 over 79-121 deg, since 2026-12-11; was 32x480 beam-aligned), ub 4 / lb 1.6; runs: PointPillars, TFE (rope-muon spec), max pooling"
related: [../findings/2026-12-11-polar-rows-duel.md, ../findings/2026-12-09-beam-geometry-vs-grid.md, ../findings/2026-12-09-ground-tilt-in-lidar-frame.md, ../findings/2026-12-08-cmp-series-change-effects.md, ../findings/2026-12-05-cmp-max-muon-beats-adamw.md, ../findings/2026-12-05-ub4-lb2-localization.md, 2026-12-02-cmp-series-isolates-changes.md, ../uncertainties/2026-12-08-tfe-rope-muon-confounded.md]
superseded_by:
---

# The next series starts from Muon, a finer azimuth grid and ub 4 / lb 1.6

## Decision

The user's direction (2026-12-09), with the agent's validation. The user agreed to beam-aligned rows instead of 60 rows (2026-12-09). Active since 2026-12-10: the repo default configs are this baseline ([configs](../objects/data/configs.md)). The user decided (2026-12-10): no tilt correction while training in the LIDAR_TOP frame ([ground tilt](../findings/2026-12-09-ground-tilt-in-lidar-frame.md)), and no RoPE-off control run. The user changed the grid (2026-12-11) after the [duel of 32 vs 40 rows](../findings/2026-12-11-polar-rows-duel.md): square 0.75° cells, 56 x 480 over 79–121°, with l1 to l3 halving both axes.

| Part | User's suggestion | Validation | Proposal |
|---|---|---|---|
| Optimizer | Muon | The only cmp change that lowered every error component and the val loss ([change effects](../findings/2026-12-08-cmp-series-change-effects.md)). cmp-tfe-rope-muon also progresses faster per step (user's observation, 2026-12-09). | Muon, lr 5e-3, OneCycle as cmp-max-muon |
| Grid | about 480x60 | The azimuth has spare resolution (0.33° step per sweep). The polar axis does not: 60 rows of 0.667° split every beam across two rows ([beam geometry](../findings/2026-12-09-beam-geometry-vs-grid.md)). | ~~32 x 480 beam-aligned~~ (2026-12-09). **Since 2026-12-11: 56 x 480** over 79–121°, square 0.75° cells. The [duel](../findings/2026-12-11-polar-rows-duel.md) showed 40 non-aligned rows beat 32 aligned ones (recall +1.2 pts, +3.5 at 20–30 m, AP at 1 m +9%) at equal mAP. 79–121° keeps both outer beams (loses 0.07% of keyframe points). 26.9k cells at l0 |
| Unequal deltas | question | The code takes `delta_pol` and `delta_azi` separately, as do the decorators and the output encoding. The FPN strides are per axis (`downsampling_horizontal` / `downsampling_vertical` per layer), and the receptive fields are computed per axis. The one catch: the pre-assignment compares target and receptive-field sizes in pixels, so with 1.333° x 0.75° cells (aspect 1.78) its "longer / shorter edge" mixes the axes in pixel units. | On 56 x 480 the cells are square: l0 keeps full resolution, l1 to l3 halve both axes (56x480, 28x240, 14x120, 7x60; user, 2026-12-11). The 32-row variant downsampled only horizontally at l1 |
| Level bounds | ub 4, lb 1.6 | ub 4 helped alone (mATE −0.057). lb 2 hurt, mostly cones pushed off l0 ([ub4/lb2](../findings/2026-12-05-ub4-lb2-localization.md)). lb 1.6 is untested and lies between 0.8 and 2.0. The ratios mean the same on any grid because both sides are in pixels, but the new cell aspect changes which edge counts as the shorter one. | ub 4, lb 1.6. CPU check (2026-12-10, 600 val frames, `training_logs/next-series/`): on the new grid lb 1.6 takes l0 from 10% of the cones and 13% of the pedestrians, as lb 2.0 did on the cmp grid. They are all close (cones within 10 m, median 5.3 m) and keep l1 and l2; the new l1 cells (1.34 x 1.5 deg) have about half the area of the cmp grid's (2 x 2 deg). The user kept 1.6. On 56 x 480 (2026-12-11) lb 1.6 keeps the small classes as intended (cones 88%, pedestrians 86% on l0) but moves vehicles up (cars 89% → 69% on l0); lb 1.4 gives 91/90/76% ([duel finding](../findings/2026-12-11-polar-rows-duel.md)). The user keeps 1.6 (2026-12-11): it was chosen with finer grids in mind |

Planned runs, under one baseline config:

1. **PointPillars** at about the same cell count, with Muon, as the reference: 128 x 128 pillars of 0.80 m over ±51.2 m (the count must divide by 8 for the strides 1/2/4/8; 16,384 cells vs 15,360). For an honest comparison, both models also get an NDS with the official per-class range filter (PointPillars cannot see the ~11% of targets beyond its grid).
2. **TFE** with the cmp-tfe-rope-muon spec: 64 channels, 4 heads, 3 encoders, RoPE with unchanged wavelengths. The lateral positions spread over at most the frustum width; the longest lateral wavelength (0.5 m) stays unambiguous up to 38 m at 0.75° (29 m at the cmp grid's 1°).
3. **Max pooling**: the baseline of the group.

## Why

- Muon gave the largest gain of the cmp series.
- The extra resolution is spent where the sensor has it, in azimuth.
- Square 0.75° cells: finer polar rows found more objects than beam-aligned ones ([duel](../findings/2026-12-11-polar-rows-duel.md)); the 79–121° window recovers the 2 beams the cmp grid cut.
- ub 4 helped. lb 2 overshot, and 1.6 aims between the two.

## Rejected

- **32 x 480 beam-aligned** (the first choice, 2026-12-09): lower recall and worse localization than 40 non-aligned rows.
- **60 x 480 over 80–120°** (0.667° rows): cuts the outer beams; cells not square.
- **l1 halving only the azimuth on 56 rows**: cells of 0.75° x 1.5° from l1 up, about twice the cost at l1-l3.
- **Keeping 80–120° polar**: it cuts the top and the bottom beam.

## Consequences

- The new group needs a new config: `discretize` with `n_splits_pol: 56`, `fov_pol_deg: [79.0, 121.0]` and `n_splits_azi: 480`; the FPN with l1 to l3 halving both axes; ub/lb.
- The lidar normalization stays the same.
- Insertion ray-casts on the real beam grid, so it is unaffected.
- The cmp results are not directly comparable to the new group.
- The cmp-tfe-rope-muon confound (RoPE + width + Muon) carries over, unless the TFE run adds a RoPE-off control.

## Reopen when

- The first epochs show l0 at 56 x 480 costs much more time per step than expected.
- A seed replicate shows the 32-vs-40-row gap is training noise.
