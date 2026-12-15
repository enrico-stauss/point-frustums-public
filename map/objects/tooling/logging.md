---
type: object
cluster: tooling
universe: live
status: verified
description: point_frustums/logging - frames, chart layout and model watching as callbacks, one writer per logger type (TensorBoard, wandb, expmgr)
verified: 2026-12-15 @ expmgr-frame-type
entity: point_frustums/logging/callbacks.py
---

# Logging (frames, layout, writers)

`point_frustums.logging` logs everything that is not a scalar: point cloud frames (`LogFrames`), the chart layout (`LogLayout`) and model watching (`WatchModel`). Scalars still go through `self.log` to every logger.

## Why this shape

Adding or removing a logger is a config change only: the models hold no `isinstance(logger, ...)`. A callback builds a logger-neutral payload once (one de-normalization per frame) and hands it to the writer of each configured logger; loggers without a writer are skipped.

## Shape

- Payloads: `point_frustums/logging/media.py:13` (`Frame`), `:53` (`Layout`), `:65` (`Watch`), `:75` (`TargetAssignment3D`).
- Frame extraction: `point_frustums/logging/frames.py:79` (`build_frame`: de-normalize with the `Normalize` log of the metadata, ground height by `coos`, subsample to `max_points`, top-k detections); `:28` (`dataset_id`: the id of the local stream's `dataset.json`, else `<name>/<version>` of the dataset config; the ledger's `dataset_identity` uses it too).
- A `Frame` names its logged point channels (`channels`, default `("intensity",)`), its annotated region (`region`, None: everything) and its dataset id; the expmgr writer passes region and dataset in the meta and names the channels only when they differ from the default, so an expmgr package from before the named channels (a live server not yet deployed) still takes the frames.
- Writers: `point_frustums/logging/writers.py:148` (`writer_for`: the `WRITERS` registry by logger class name, else any class with `log_pointcloud` gets the `ExpmgrWriter`); TensorBoard `:35` (BEV figure, custom scalars), wandb `:49` (imported lazily; kept, user's call 2026-12-12), expmgr `:111` (`log_pointcloud` with box groups `gt`/`det`, plus the BEV image).
- Callbacks: `point_frustums/logging/callbacks.py:17` (`LogFrames(train_every_n_steps, val_samples, max_points, ...)`, rank 0 only, a failing frame is skipped, at most 3 times), `:100` (`LogLayout`, at fit start), `:119` (`WatchModel`).
- The models provide the data: `frame_inputs(batch, i, outputs)` (`point_frustums/models/point_frustums.py:1094`, shared by PointPillars) and `loss_ids()` (`:146`); the metric groups come from `NuScenesDetectionScore.metric_groups()` (`point_frustums/metrics/detection/nds.py:320`).
- `point_frustums.analysis.render` (the render job of a checkpoint) builds its frames with `build_frame` and encodes the boxes with the expmgr writer's `_box_arrays`; the ledger job de-normalizes with `denormalized_points`.
- `logging.render_target_assignment` hands a `TargetAssignment3D` to `log_media`; only wandb takes it, without wandb nothing happens.
- `Logging.frequency_log_*` are deprecated and ignored (accepted for one release so old configs validate).

## Connected to

- **owned-by:** `trainer.callbacks` of [configs](../data/configs.md).
- **joins:** [point-frustums-runtime](../model/point-frustums-runtime.md), [nds-metric](../model/nds-metric.md), [expmgr](expmgr.md) (its `ExpmgrLogger` media API).
- **looks-like-but-is-not:** expmgr's own frame extraction in `ExpmgrCallback` (until it is removed, it logs frames a second time when `ExpmgrLogger` is also configured).

## If you change this

- **Hits:** the image tags (`Train Sample: <token>`, `Val Sample: <token>`) and the expmgr point cloud tags (`train`, `val/<index>`) the dashboards and the UI read; the `frame_inputs` contract of both models.
- **Does not hit:** scalar logging (`self.log`), checkpoints.

## Surfaces

| Surface | Role |
|---|---|
| `test/logging/` | frames, writers against fake loggers, a 2-step fit with TensorBoard, no logger and an expmgr-like logger |
| `test/models/training/test_optimal_transport_assignment.py` | `render_target_assignment` without a 3D logger |

## See

- Source: `point_frustums/logging/`
