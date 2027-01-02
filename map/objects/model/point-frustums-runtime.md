---
type: object
cluster: model
universe: live
status: verified
description: PointFrustums LightningModule - box encoding in spherical coordinates, losses, detections, optimizer
verified: 2027-01-02 @ regularization
entity: point_frustums/models/point_frustums.py
---

# PointFrustums runtime

`PointFrustums` (a `LightningModule`) wraps `PointFrustumsModel` (backbone, neck, head) with the output encoding, target assignment, losses, postprocessing and the optimizer. The CLI entry `point-frustums` is a plain `LightningCLI` (`point_frustums/__main__.py`) whose config.yaml goes into the first logger's version directory through expmgr's `SaveConfigToLoggerDir` when expmgr is importable (Lightning's own callback otherwise; the same path with TensorBoard first).

## Why this shape

The thesis contribution is the output encoding in spherical coordinates: center, size, orientation and velocity are encoded relative to each feature vector's viewing direction, so the same head weights fit every azimuth. Keeping encode/decode, assignment and losses in one module keeps them consistent with the featuremap geometry registered at `setup`.

## Shape

- Encoding pairs: `_encode_center`/`_decode_center`, `_encode_wlh`, `_encode_orientation` (6D rotation), `_encode_velocity`.
- `PointFrustumsModel.radial_anchor`: `none` (default), `min` (closest point per frustum) or `tfe` (learned, from the encoder); the head then predicts the radial center relative to it. Empty frustums are filled from their neighbors (`radial_anchor_fill_steps`). The loss adds the anchor to the prediction, so `tfe` gets gradients from it.
- Assignment: `_assign_target_index_to_features` builds the problems of all samples in one pass (`_optimal_transport_problems`, with the receptive-field pre-mapping, and the cost in `_assignment_cost`), solves all in one Sinkhorn call and decodes each plan (`_match_transport_plan`); `points_in_box` alternative `_assign_points_in_box`.
- Losses: `get_losses`, vfl (`point_frustums/models/training/losses.py::vfl`). Detections: `get_detections`, scored with `score_vfl_factor`, then 3D NMS; `level` names the pyramid level of each (`detection_levels`: the names and what they mean; PointPillars: the backbone level that adds most to the class score, `point_frustums/models/point_pillars.py::dominant_level`, outside of the training only), and `feature` the index of the feature vector that predicted it, which `frame_frustums` turns into the angles of its cell.
- Optimizer & EMA: AdamW or Muon for the hidden weight matrices (`optimizer`, configurable `weight_decay`, default 0.01), with OneCycle or warmup (`configure_optimizers`, `_warmup_factor`). OneCycle spans `trainer.estimated_stepping_batches` (per-rank batches under DDP, `accumulate_grad_batches`, `limit_train_batches`, `max_steps`; `test/models/test_ddp_cpu.py`). Optional `ema_decay` (default 0.0; `point_frustums/models/training/ema.py::ModelEMA`) tracks shadow weights updated once per optimizer step, swaps them in for val/test/predict and `analysis/loading.py`, and stores them under `checkpoint["ema"]` without changing `state_dict` keys. `PointPillars` inherits `EMAMixin` and accepts the same `weight_decay` and `ema_decay` options.
- DDP logging: the validation losses use `sync_dist`; the per-step train logs are written by rank 0 only; the NDS and the assignment counters are torchmetrics, gathered in `compute()`.

- Logging: no logger-specific code; frames and the chart layout come from the callbacks of [logging](../tooling/logging.md), which read `frame_inputs`, `frame_frustums` and `loss_ids`.

Citations: `point_frustums/models/point_frustums.py::PointFrustums`, and the methods named above.

## Connected to

- **joins:** [target-assignment](target-assignment.md), [box-iou-nms](../ops/box-iou-nms.md), [nds-metric](nds-metric.md), [fpn-neck-head](fpn-neck-head.md).
- **looks-like-but-is-not:** `get_detections` does not feed the losses; the losses use the full featuremap.

## If you change this

- **Hits:** every checkpoint's meaning (encodings), the NDS (decode + NMS), the loss logs expmgr and the dashboards read (tag names like `Metric/NDS/val`, `Loss/sum/val`).
- **Does not hit:** the encoder or data pipeline.

## Surfaces

| Surface | Role |
|---|---|
| expmgr launcher and ledger | read logged tags and run `get_detections` on checkpoints |
