---
type: object
cluster: model
universe: live
status: verified
description: PointFrustums LightningModule - box encoding in spherical coordinates, losses, detections, optimizer
verified: 2026-12-12 @ logging-callbacks
entity: point_frustums/models/point_frustums.py
---

# PointFrustums runtime

`PointFrustums` (a `LightningModule`) wraps `PointFrustumsModel` (backbone, neck, head) with the output encoding, target assignment, losses, postprocessing and the optimizer. The CLI entry `point-frustums` is a plain `LightningCLI` (`point_frustums/__main__.py:19`) whose config.yaml goes into the first logger's version directory through expmgr's `SaveConfigToLoggerDir` when expmgr is importable (Lightning's own callback otherwise; the same path with TensorBoard first).

## Why this shape

The thesis contribution is the output encoding in spherical coordinates: center, size, orientation and velocity are encoded relative to each feature vector's viewing direction, so the same head weights fit every azimuth. Keeping encode/decode, assignment and losses in one module keeps them consistent with the featuremap geometry registered at `setup`.

## Shape

- Encoding pairs: `_encode_center`/`_decode_center` (`:351`/`:378`), `_encode_wlh`, `_encode_orientation` (6D rotation), `_encode_velocity` (`:434`).
- Assignment: `_assign_target_index_to_features` (`:469`) builds each sample's problem (`_optimal_transport_problem`, `:516`, with the receptive-field pre-mapping at `:540`), solves all in one Sinkhorn call (`:497`) and decodes each plan (`_match_transport_plan`, `:623`); `points_in_box` alternative at `:668`.
- Losses: `get_losses` (`:837`), vfl (`point_frustums/models/training/losses.py:5`). Detections: `get_detections` (`:986`), scored with `score_vfl_factor`, then 3D NMS.
- Optimizer: AdamW (wd 0.01) or Muon for the hidden weight matrices (`optimizer`), with OneCycle or warmup (`:1194`). OneCycle spans `trainer.estimated_stepping_batches` (per-rank batches under DDP, `accumulate_grad_batches`, `limit_train_batches`, `max_steps`; `test/models/test_ddp_cpu.py`).
- DDP logging: the validation losses use `sync_dist`; the per-step train logs are written by rank 0 only; the NDS and the assignment counters are torchmetrics, gathered in `compute()`.

- Logging: no logger-specific code; frames and the chart layout come from the callbacks of [logging](../tooling/logging.md), which read `frame_inputs` (`:1094`) and `loss_ids` (`:146`).

Citations: `point_frustums/models/point_frustums.py:59` (class), lines above.

## Connected to

- **owns:** encode/decode, losses, detection postprocessing, logging of the scalars (losses, assignment statistics).
- **owned-by:** the LightningCLI config `configs/models/point_frustums.yaml`.
- **joins:** [target-assignment](target-assignment.md), [box-iou-nms](../ops/box-iou-nms.md), [nds-metric](nds-metric.md), [fpn-neck-head](fpn-neck-head.md).
- **looks-like-but-is-not:** `get_detections` does not feed the losses; the losses use the full featuremap.

## If you change this

- **Hits:** every checkpoint's meaning (encodings), the NDS (decode + NMS), the loss logs expmgr and the dashboards read (tag names like `Metric/NDS/val`, `Loss/sum/val`).
- **Does not hit:** the encoder or data pipeline.

## Surfaces

| Surface | Role |
|---|---|
| `test/models/test_point_frustums.py`, `test/models/test_lr_schedule.py` | tests |
| expmgr launcher and ledger | read logged tags and run `get_detections` on checkpoints |

## See

- Source: `point_frustums/models/point_frustums.py`
