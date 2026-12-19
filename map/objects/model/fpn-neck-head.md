---
type: object
cluster: model
universe: live
status: verified
description: Spherical FPN neck with circular azimuth padding, and the per-level detection head
verified: 2026-12-08 @ 582357e
entity: point_frustums/models/necks/spherical_coos_fpn.py
---

# FPN neck and head

`PointFrustumsNeck` runs an FPN on the frustum featuremap; `PointFrustumsHead` predicts classification and regression maps per FPN level.

## Why this shape

The azimuth axis is a closed circle, so convolutions pad circularly in azimuth (`Conv2dSpherical`) and objects across the +-180 deg seam stay contiguous. Levels exist so large objects get receptive fields that cover them; in practice most targets land on l0/l1 (see the finding on level usage).

## Shape

- FPN: `point_frustums/models/necks/spherical_coos_fpn.py::FPN`; bottleneck blocks `BottleneckRangeImage`; spherical conv and upsampling `point_frustums/ops/spherical_coos_convolutions.py::Conv2dSpherical`, `UpsampleSpherical`.
- Level config: `point_frustums/config_dataclasses/fpn.py::ConfigFPNLayer`. Repo default has l0-l4; the cmp series uses l0-l3 with strides 1/2/4/8.
- Head: `point_frustums/models/heads/__init__.py::PointFrustumsHead`; `share_weights` (default True; repo config `configs/models/point_frustums.yaml::share_weights` True; the cmp series ran with False).
- Ghost: `MapCameraFeatures`, `MapRadarFeatures` are empty stubs on `main` (`point_frustums/models/necks/__init__.py::MapCameraFeatures`, `MapRadarFeatures`); camera/radar fusion lives on branch `camera-fusion`.

## Connected to

- **joins:** [frustum-encoder](frustum-encoder.md) (input), [point-frustums-runtime](point-frustums-runtime.md) (receptive fields per level drive the assignment).
- **looks-like-but-is-not:** the stub fusion classes in the neck are not the fusion implementation.

## If you change this

- **Hits:** receptive fields and therefore which level a target can be assigned to ([target-assignment](target-assignment.md)); parameter count; checkpoints.
- **Does not hit:** the box encoding.

## See

- Finding: [FPN level usage](../../findings/2026-12-01-fpn-level-usage.md)
