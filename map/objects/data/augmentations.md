---
type: object
cluster: data
universe: live
status: verified
description: Multimodal augmentation framework (lidar/camera/radar/targets), Normalize, flips, rotations
verified: 2026-12-08 @ 582357e
entity: point_frustums/augmentations/augmentations.py
---

# Augmentations

An `Augmentation` implements `lidar`, `camera`, `radar` and `targets` so one transform stays physically consistent across modalities; `RandomAugmentation` adds a probability.

## Why this shape

Geometric augmentations must move points, boxes, velocities and camera extrinsics together; a per-modality method on one object makes that the default.

## Shape

- Base: `point_frustums/augmentations/augmentations.py::Augmentation`, `RandomAugmentation`.
- Geometric: `RandomFlipHorizontal` (`point_frustums/augmentations/augmentations_geometric.py::RandomFlipHorizontal`), `RandomRotate` (`RandomRotate`), `RandomScale` (`RandomScale`; scales xyz, radial, centers, wlh, velocities; angles invariant), `RandomTranslate` (`RandomTranslate`; Gaussian xyz shift of points and centers, recomputes mapped spherical channels).
- Other: `Normalize` (`point_frustums/augmentations/augmentations_other.py::Normalize`; mean/std from config), `SubsampleData` (`SubsampleData`), `KeepSweeps` (`KeepSweeps`), `RandomIntensity` (`RandomIntensity`; per-frame gain/shift and per-point Gaussian noise on raw intensity with clipping), `AssignFrustumsToTargets` (`AssignFrustumsToTargets`, needed by `points_in_box`).
- Synthetic object insertion is on branch `object-insertion`, not on `main`.

## Connected to

- **joins:** [nuscenes-data](nuscenes-data.md) (applied in the dataset), [frustum-encoder](../model/frustum-encoder.md) (expects normalized channels).
- **looks-like-but-is-not:** decorator `std` values in the encoder config, which scale per-frustum features, not the raw channels.

## If you change this

- **Hits:** `Normalize` mean/std changes the input distribution of every model; flips/rotations must keep velocity and orientation targets consistent.
- **Does not hit:** validation (augmentations other than Normalize are train-only in the configs).

## See

- Finding: [lidar normalization stats](../../findings/2026-12-04-lidar-normalization-stats.md)
