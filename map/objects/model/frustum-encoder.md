---
type: object
cluster: model
universe: live
status: verified
description: FrustumEncoder - points to a frustum featuremap; PointNet-like symmetric pooling or the TFE
verified: 2026-12-08 @ 582357e
entity: point_frustums/models/backbones/frustum_encoder.py
---

# Frustum encoder

`FrustumEncoder` bins each point cloud into azimuth x polar frustums and encodes every frustum into one feature vector, giving a pseudo-image for the FPN. With `transformer_frustum_encoder` set, the per-frustum encoder is the TFE (`TransformerFrustumEncoder`).

## Why this shape

A spherical grid matches how the lidar samples, so a frustum is never half empty by construction and the output looks like a range image (dense 2D convolutions, circular in azimuth). The encoder must be permutation invariant over a variable number of points: either symmetric functions (max / mean / std over the frustum) or attention over the points with a pooling cross attention.

## Shape

- Config: `discretize` (`n_splits_azi`, `n_splits_pol`, FOVs), `decorate` (per-point features relative to the frustum: `distance_to_mean`, `relative_angle`, `distance_to_mean_local`, `distance_to_min`), `vectorize` (per-point MLP), `symmetrize` (list of `max`/`mean`/`std`), `reduce` (MLP after pooling), optional TFE.
- Symmetric functions: `symmetrize_max` (scatter `amax` onto a zero init, so negative maxima clip to 0 on `main`), `symmetrize_mean`, `symmetrize_std`.
- TFE: self attention within each frustum via the segment-attention op, then a cross attention with one learned query per frustum row (`segment_softmax_pooling`).

Citations: `point_frustums/models/backbones/frustum_encoder.py:473` (FrustumEncoder), `:133` (TFE), `:296` (self attention), `:347` (pooling), `:21` and `:45` (max with zero init), `point_frustums/config_dataclasses/point_frustums.py:104` (ConfigDiscretize), `:179` (ConfigTransformerFrustumEncoder).

## Connected to

- **owns:** decorators, symmetric functions, TFE.
- **owned-by:** `PointFrustumsBackbone` (`point_frustums/models/backbones/__init__.py:6`).
- **joins:** [segment-attention](../ops/segment-attention.md); input normalization from [augmentations](../data/augmentations.md) (`Normalize`); decorator `std` values come from the lidar statistics.
- **looks-like-but-is-not:** the FPN neck ([fpn-neck-head](fpn-neck-head.md)) also works on the grid, but never sees points.

## If you change this

- **Hits:** the featuremap shape (`n_splits_*`) for the neck, the head and the receptive-field pre-mapping in [target-assignment](target-assignment.md); the `discretize` block in every experiment config; checkpoints (state dict keys).
- **Does not hit:** the box encoding in [point-frustums-runtime](point-frustums-runtime.md), which only depends on the featuremap geometry.

## Surfaces

| Surface | Role |
|---|---|
| `test/models/backbones/` | tests (symmetric functions, decorators, TFE) |
| `training_logs/attention-probe/probe.py` | reads TFE attention of trained runs (outside the repo) |

## See

- Source: `point_frustums/models/backbones/frustum_encoder.py`
- Findings: [max vs mean+std](../../findings/2026-12-01-encoder-capacity-max-vs-meanstd.md), [TFE no gain](../../findings/2026-12-02-tfe-no-gain-over-max.md), [frustum geometry](../../findings/2026-12-08-frustum-geometry.md)
