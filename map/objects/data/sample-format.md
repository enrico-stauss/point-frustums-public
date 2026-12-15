---
type: object
cluster: data
universe: live
status: verified
description: The canonical sample - Sample tuple, named point channels, Boxes/Targets dicts, class aliases - that every dataset adapter produces and every model, metric and logger reads
verified: 2026-12-15 @ 3d5f64f
entity: point_frustums/utils/custom_types.py
---

# Sample format (canonical)

The one shape a sample has between a dataset and everything downstream. Declared canonical on 2026-12-15
([decision](../../decisions/2026-12-15-media-types-and-canonical-sample.md)): a second dataset (KITTI) gets an adapter
into this format, not a format of its own.

## Why this shape

The model, the augmentations, NDS, the submission callback and the logging callbacks already read these dicts; the
nuScenes evaluator and the submission convert *from* them. Making them the contract keeps one converter per dataset
and per evaluator, instead of one per pair.

## Shape

- **Sample** (`point_frustums/dataloaders/nuscenes.py:97`): `lidar` ({sensor: points}), `camera`, `radar`, `targets`,
  `metadata`.
- **Points:** `[N, 8]` with the channels `x, y, z, intensity, timestamp, r, theta, phi` (stored compactly as
  `xyz` + `intensity_timestamp`, `:47`, restored by `expand_lidar` `:60`). Intensity is in [0, 255]; `timestamp` is the
  sweep's offset. A dataset without a channel fills it (single sweeps: timestamp 0).
- **Boxes / Targets** (`point_frustums/utils/custom_types.py:5`): dicts of tensors `class [N]` (index into the class
  aliases), `center [N, 3]`, `wlh [N, 3]`, `orientation [N, 3, 3]` (a rotation matrix; annotations are stored as
  quaternions and converted on load, `nuscenes.py:377`), `velocity [N, 3]`, `attribute [N]`; detections add `score`.
- **Classes:** `annotations.class_aliases` is the model's taxonomy (names, in index order) and
  `annotations.alias_to_class` maps a native class to an alias (`point_frustums/config_dataclasses/dataset.py:24`).
  A second dataset maps its native classes into the same aliases; unmapped classes are dropped.
- **Coordinate frame:** a dataset setting, `annotations.coos` (`EGO` or a sensor such as `LIDAR_TOP`); the mini stream
  is in EGO, the trainval stream in LIDAR_TOP.

### Decided, not built (with the second dataset)

- **Label scope** in `metadata`: the aliases this sample's dataset annotates, and the annotated region (KITTI: the
  front camera's field of view). The loss ignores detections outside the scope; evaluation scores only inside it.
- **One frame across datasets:** a ground-level vehicle frame, so that z means the same in every dataset.
- **Evaluation from the eval dataset:** its adapter names the matching rule and the metrics (nuScenes: 2 m centre
  distance, NDS; KITTI: 3D IoU, AP3D); metrics are logged as `val/<dataset>/<metric>` once there are two.

## Connected to

- **produced by:** [nuScenes data](nuscenes-data.md) (the only adapter today).
- **read by:** [augmentations](augmentations.md), the models, the NDS metric, the submission callback, the logging
  callbacks, expmgr's ledger producer.
- **looks-like-but-is-not:** expmgr's media types (point cloud frame, ledger): those are display and analysis formats
  that the project writes into, not the training sample.

## If you change this

- **Hits:** every reader above; a change of the point channels also hits the streamed format (a re-export) and the
  normalization statistics; a change of the class aliases changes the model's output layer.
- **Does not hit:** expmgr, as long as the writers it is given still receive names and boxes.

## Surfaces

| Surface | Role |
|---|---|
| `test/dataloaders/` | the dataset's output shape |

## See

- Decision: [media types and canonical sample](../../decisions/2026-12-15-media-types-and-canonical-sample.md)
- Source: `point_frustums/utils/custom_types.py`, `point_frustums/dataloaders/nuscenes.py`
