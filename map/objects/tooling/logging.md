---
type: object
cluster: tooling
universe: live
status: verified
description: point_frustums/logging - frames, their frustums, chart layout and model watching as callbacks, one writer per logger type (TensorBoard, wandb, expmgr)
verified: 2026-12-30 @ frustum-view
entity: point_frustums/logging/callbacks.py
---

# Logging (frames, layout, writers)

`point_frustums.logging` logs everything that is not a scalar: point cloud frames (`LogFrames`), the chart layout (`LogLayout`) and model watching (`WatchModel`). Scalars still go through `self.log` to every logger.

## Why this shape

Adding or removing a logger is a config change only: the models hold no `isinstance(logger, ...)`. A callback builds a logger-neutral payload once (one de-normalization per frame) and hands it to the writer of each configured logger; loggers without a writer are skipped.

## Shape

- Payloads: `point_frustums/logging/media.py::Frame`, `Frustums`, `Layout`, `Watch`, `TargetAssignment3D`.
- Frame extraction: `point_frustums/logging/frames.py::build_frame` ( de-normalize with the `Normalize` log of the metadata, ground height by `coos`, subsample to `max_points`, top-k detections); `dataset_id` ( the id of the local stream's `dataset.json`, else `<name>/<version>` of the dataset config; the ledger's `dataset_identity` uses it too).
- A `Frame` names its logged point channels (`channels`, default `("intensity",)`), its annotated region (`region`, None: everything) and its dataset id; the expmgr writer passes region and dataset in the meta and names the channels only when they differ from the default, so an expmgr package from before the named channels (a live server not yet deployed) still takes the frames.
- Frustums: `point_frustums/logging/frustums.py::frustum_statistics` (five statistics and the count per frustum, from all points from 2 m on, binned by the model's encoder) and `log_frustums`, which writes them with the boxes and the cell of each detection as the artifact `point-frustums/frustums@v1` (layout in the module's docstring; meta: grid, statistics, cutoff, direction of the front). The view `.expmgr/views/frustums` shows it; why a view of this project: [decision](../../decisions/2026-12-30-frustums-as-a-project-view.md).
- Writers: `point_frustums/logging/writers.py::writer_for` ( the `WRITERS` registry by logger class name, else any class with `log_pointcloud` gets the `ExpmgrWriter`); TensorBoard `TensorBoardWriter` (BEV figure, custom scalars), wandb `WandbWriter` (imported lazily; kept, user's call 2026-12-12), expmgr `ExpmgrWriter` (`log_pointcloud` with box groups `gt`/`det` from `box_groups`, the BEV image, and the frustums if the model has them).
- Callbacks: `point_frustums/logging/callbacks.py::LogFrames` (`LogFrames(train_every_n_steps, val_samples, max_points, ...)`, rank 0 only, a failing frame is skipped, at most 3 times), `LogLayout` (`LogLayout`, at fit start), `WatchModel` (`WatchModel`).
- The models provide the data: `frame_inputs(batch, i, outputs)` (`point_frustums/models/point_frustums.py::frame_inputs`, shared by PointPillars) and `loss_ids()` (`loss_ids`); PointFrustums also has `frame_frustums(points, detections)` (`point_frustums/models/point_frustums.py::frame_frustums`; PointPillars has no frustums, so its frames log no artifact), which needs the `feature` index that `get_detections` returns; the metric groups come from `NuScenesDetectionScore.metric_groups()` (`point_frustums/metrics/detection/nds.py::metric_groups`).
- `point_frustums.analysis.render` (the render job of a checkpoint) builds its frames with `build_frame`, encodes the boxes with the expmgr writer's `box_groups` and logs the frustums as well; the ledger job de-normalizes with `denormalized_points`.
- `logging.render_target_assignment` hands a `TargetAssignment3D` to `log_media`; only wandb takes it, without wandb nothing happens.
- `Logging.frequency_log_*` are deprecated and ignored (accepted for one release so old configs validate).

## Connected to

- **joins:** [point-frustums-runtime](../model/point-frustums-runtime.md), [nds-metric](../model/nds-metric.md), [expmgr](expmgr.md) (its `ExpmgrLogger` media API).
- **looks-like-but-is-not:** `ExpmgrCallback` (progress and events only; it extracts no frames).

## If you change this

- **Hits:** the image tags (`Train Sample: <token>`, `Val Sample: <token>`) and the expmgr point cloud tags (`train`, `val/<index>`) the dashboards and the UI read; the `frame_inputs` contract of both models; the layout of the frustums artifact, which the view decodes by hand (`test/e2e/test_frustum_view.py` runs both ends).
- **Does not hit:** scalar logging (`self.log`), checkpoints.
