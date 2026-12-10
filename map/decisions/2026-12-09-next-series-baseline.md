---
type: decision
status: proposed
date: 2026-12-09
description: "Next series baseline: Muon, a finer azimuth grid with beam-aligned polar rows (proposed 32x480 instead of 60x480), ub 4 / lb 1.6; runs: PointPillars, TFE (rope-muon spec), max pooling"
related: [../findings/2026-12-09-beam-geometry-vs-grid.md, ../findings/2026-12-09-ground-tilt-in-lidar-frame.md, ../findings/2026-12-08-cmp-series-change-effects.md, ../findings/2026-12-05-cmp-max-muon-beats-adamw.md, ../findings/2026-12-05-ub4-lb2-localization.md, 2026-12-02-cmp-series-isolates-changes.md, ../uncertainties/2026-12-08-tfe-rope-muon-confounded.md]
superseded_by:
---

# The next series starts from Muon, a finer azimuth grid and ub 4 / lb 1.6

## Decision

The user's direction (2026-12-09), with the agent's validation. The user agreed to beam-aligned rows instead of 60 rows (2026-12-09). It becomes `active` once the baseline config exists. The lidar mount tilt ([ground tilt](../findings/2026-12-09-ground-tilt-in-lidar-frame.md)) is an open question for this baseline.

| Part | User's suggestion | Validation | Proposal |
|---|---|---|---|
| Optimizer | Muon | The only cmp change that lowered every error component and the val loss ([change effects](../findings/2026-12-08-cmp-series-change-effects.md)). cmp-tfe-rope-muon also progresses faster per step (user's observation, 2026-12-09). | Muon, lr 5e-3, OneCycle as cmp-max-muon |
| Grid | about 480x60 | The azimuth has spare resolution (0.33° step per sweep). The polar axis does not: 60 rows of 0.667° split every beam across two rows ([beam geometry](../findings/2026-12-09-beam-geometry-vs-grid.md)). | **32 x 480**: polar 78.5–121.5° in 1.344° rows (each beam within 0.16° of its row centre, one beam per row; the 2 beams cut today, 3.3% of the keyframe points, come back), azimuth 0.75°. About 15k cells (now 14.4k, 60x480 would be 28.8k) |
| Unequal deltas | question | The code takes `delta_pol` and `delta_azi` separately, as do the decorators and the output encoding. The FPN strides are per axis (`downsampling_horizontal` / `downsampling_vertical` per layer), and the receptive fields are computed per axis. The one catch: the pre-assignment compares target and receptive-field sizes in pixels, so with 1.333° x 0.75° cells (aspect 1.78) its "longer / shorter edge" mixes the axes in pixel units. | Downsample only horizontally at l1. Cells are then about 1.33° x 1.5° from l1 up, close to square, and the maps are 32x480, 32x240, 16x120, 8x60. Leave the pixel-unit bounds alone (no pre-assignment changes for now) |
| Level bounds | ub 4, lb 1.6 | ub 4 helped alone (mATE −0.057). lb 2 hurt, mostly cones pushed off l0 ([ub4/lb2](../findings/2026-12-05-ub4-lb2-localization.md)). lb 1.6 is untested and lies between 0.8 and 2.0. The ratios mean the same on any grid because both sides are in pixels, but the new cell aspect changes which edge counts as the shorter one. | ub 4, lb 1.6, after a CPU check of the per-class level shares on the new grid (lb 0.8 / 1.6 / 2.0, cones in particular) |

Planned runs, under one baseline config:

1. **PointPillars** at about the same cell count (about 124 x 124 pillars of 0.83 m over ±51.2 m) and with Muon, as the reference.
2. **TFE** with the cmp-tfe-rope-muon spec: 64 channels, 4 heads, 3 encoders, RoPE. Check the lateral wavelengths against the 0.75° frustum width (about 0.8 m at 60 m).
3. **Max pooling**: the baseline of the group.

## Why

- Muon gave the largest gain of the cmp series.
- The extra resolution is spent where the sensor has it, in azimuth.
- The beam-aligned polar rows recover 2 beams and stop the splitting of beams across rows, at about the same cost per sample.
- ub 4 helped. lb 2 overshot, and 1.6 aims between the two.

## Rejected

- **60 x 480** (0.667° rows): every beam lands on a row edge and is split, adding no vertical information for twice the cells. Rejected unless the user prefers it after the beam finding.
- **Keeping 80–120° polar**: it cuts the top and the bottom beam.

## Consequences

- The new group needs a new config: `discretize` with `n_splits_pol: 32`, `fov_pol_deg: [78.5, 121.5]` and `n_splits_azi: 480`; the FPN with l1 downsampling only horizontally; ub/lb.
- The lidar normalization stays the same.
- Insertion ray-casts on the real beam grid, so it is unaffected.
- The cmp results are not directly comparable to the new group.
- The cmp-tfe-rope-muon confound (RoPE + width + Muon) carries over, unless the TFE run adds a RoPE-off control.

## Reopen when

- The level-share check shows lb 1.6 still pushes small classes off l0.
- The first epochs show the new grid costs much more time per step than its 15k cells suggest.
- The user picks 60 rows.
