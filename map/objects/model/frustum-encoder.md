---
type: object
cluster: model
universe: live
status: verified
description: FrustumEncoder - points to a frustum featuremap; PointNet-like symmetric pooling or the TFE
verified: 2026-12-29 @ tfe-neighbor-attention
entity: point_frustums/models/backbones/frustum_encoder.py
---

# Frustum encoder

`FrustumEncoder` bins each point cloud into azimuth x polar frustums and encodes every frustum into one feature vector, giving a pseudo-image for the FPN. With `transformer_frustum_encoder` set, the per-frustum encoder is the TFE (`TransformerFrustumEncoder`).

## Why this shape

A spherical grid matches how the lidar samples, so a frustum is never half empty by construction and the output looks like a range image (dense 2D convolutions, circular in azimuth). The encoder must be permutation invariant over a variable number of points: either symmetric functions (max / mean / std over the frustum) or attention over the points with a pooling cross attention.

## Shape

- Config: `discretize` (`n_splits_azi`, `n_splits_pol`, FOVs), `decorate` (per-point features relative to the frustum: `distance_to_mean`, `relative_angle`, `distance_to_mean_local`, `distance_to_min`), `vectorize` (per-point MLP of the symmetric functions, not built without them), `symmetrize` (list of `max`/`mean`/`std`, empty for the TFE alone), `reduce` (MLP after pooling), optional TFE.
- Symmetric functions: `symmetrize_max` (scatter `amax` onto a zero init, so negative maxima clip to 0 on `main`), `symmetrize_mean`, `symmetrize_std`.
- TFE: self attention via the segment-attention op, with one `(rows, cols)` window per encoder block in `attention_windows` (odd positive sizes, default `[[1, 1]]`; `(1, 1)` attends within the frustum only, larger windows attend to the rectangular neighborhood on the grid, e.g. `[[1, 1], [1, 3], [1, 5]]`), then a cross attention with `n_queries` learned queries per frustum row (`segment_softmax_pooling`), or symmetric functions instead (`pooling`). More than one query multiplies the output channels; each then has a learned depth preference (`query_depth_scale`, a logit bias in the distance to the closest point), so that surfaces at different depths stay apart.
- Rotary encoding of the TFE (`rope`): may use the frame of the frustum (`longitudinal`/`lateral`) when every block is `(1, 1)`, but not with any larger window in `attention_windows`: all blocks share one `rope` whose axes must mean the same in every frustum and be periodic in azimuth. A wavelength of one frustum does not tell in which frustum a point is; for a window of width 2k + 1 along an angle, the longest one must span at least 2 (k + 1) frustums. The readout sees the own frustum only.
- Radial anchor: `forward_with_radial` also returns one distance per frustum (m, 0 where empty): the attention-weighted depth of query 0 with row queries (differentiable), the closest point otherwise. `compute_radial_map` gives the closest point without the encoder.

Citations: `point_frustums/models/backbones/frustum_encoder.py::FrustumEncoder`, `TransformerFrustumEncoder` (TFE), `_encoder_block` (self attention), `_pool` (pooling), `symmetrize_max` and `frustum_max` (max with zero init), `point_frustums/config_dataclasses/point_frustums.py::ConfigDiscretize`, `ConfigTransformerFrustumEncoder`.

## Connected to

- **joins:** [segment-attention](../ops/segment-attention.md); input normalization from [augmentations](../data/augmentations.md) (`Normalize`); decorator `std` values come from the lidar statistics.
- **looks-like-but-is-not:** the FPN neck ([fpn-neck-head](fpn-neck-head.md)) also works on the grid, but never sees points.

## If you change this

- **Hits:** the featuremap shape (`n_splits_*`) for the neck, the head and the receptive-field pre-mapping in [target-assignment](target-assignment.md); the `discretize` block in every experiment config; checkpoints (state dict keys).
- **Hits, with a radial anchor:** the depth blocks of [fpn-neck-head](fpn-neck-head.md) and the center encoding in [point-frustums-runtime](point-frustums-runtime.md).
- **Does not hit:** the rest of the box encoding, which only depends on the featuremap geometry.

## Surfaces

| Surface | Role |
|---|---|
| `training_logs/attention-probe/probe.py` | reads TFE attention of trained runs (outside the repo) |

## See

- Findings: [max vs mean+std](../../findings/2026-12-01-encoder-capacity-max-vs-meanstd.md), [TFE no gain](../../findings/2026-12-02-tfe-no-gain-over-max.md), [frustum geometry](../../findings/2026-12-08-frustum-geometry.md), [neighbor attention on a T4](../../findings/2026-12-25-neighbor-attention-on-t4.md), [neighbor attention without gain](../../findings/2026-12-28-neighbor-attention-no-gain.md)
