# effects - what a change hits

A catalog: if you are changing X, open these cards before you start. First-order only; the cards hold the detail. If this index and a card disagree, fix the card.

| Changing | Open | Watch for |
|---|---|---|
| frustum grid (`n_splits_*`, FOV) | [frustum-encoder](../objects/model/frustum-encoder.md), [fpn-neck-head](../objects/model/fpn-neck-head.md), [target-assignment](../objects/model/target-assignment.md) | receptive fields per level shift; every config's `discretize` block |
| encoder pooling, decorators, TFE | [frustum-encoder](../objects/model/frustum-encoder.md), [segment-attention](../objects/ops/segment-attention.md) | checkpoints stop loading; decorator `std` scales |
| `ops/csrc` or `setup.py` | [segment-attention](../objects/ops/segment-attention.md), [box-iou-nms](../objects/ops/box-iou-nms.md), [test-and-build](../processes/test-and-build.md) | extension rebuild; Metal headers shared with CPU/CUDA; CUDA untested |
| box encoding, losses, detections | [point-frustums-runtime](../objects/model/point-frustums-runtime.md), [nds-metric](../objects/model/nds-metric.md) | old checkpoints decode wrongly; NMS changes mAP directly |
| OT config or solver | [target-assignment](../objects/model/target-assignment.md), [sinkhorn](../objects/ops/sinkhorn.md) | positives count vs quality trade-off; float32 underflow |
| FPN levels, head sharing | [fpn-neck-head](../objects/model/fpn-neck-head.md), [target-assignment](../objects/model/target-assignment.md) | level eligibility set by RF bounds, not learned |
| sample format, class aliases, a second dataset | [sample-format](../objects/data/sample-format.md), [nuscenes-data](../objects/data/nuscenes-data.md), [nds-metric](../objects/model/nds-metric.md) | the label scope (classes and region a dataset annotates); evaluation rules come from the eval dataset; class indices differ per dataset |
| dataset, streaming format, sampling | [nuscenes-data](../objects/data/nuscenes-data.md), [augmentations](../objects/data/augmentations.md) | re-export of the stream needs raw data that is not on disk |
| normalization stats | [augmentations](../objects/data/augmentations.md), [configs](../objects/data/configs.md) | input distribution of every model; comparability |
| loggers, logged frames or chart layout | [logging](../objects/tooling/logging.md), [point-frustums-runtime](../objects/model/point-frustums-runtime.md) | image and point cloud tags the dashboards and expmgr read; `frame_inputs` of both models; the frame meta (`channels`, `region`, `dataset`) expmgr's viewer reads |
| repo configs | [configs](../objects/data/configs.md), [expmgr](../objects/tooling/expmgr.md) | the baseline of every new group; expmgr resolves overlays against the base commit |
| expmgr statuses, scheduler, recovery | [expmgr-lifecycle](../objects/tooling/expmgr-lifecycle.md) | a new step between two writes needs its restart story and a test that restarts inside it |
| expmgr executor trait, process handles | [expmgr-executor](../objects/tooling/expmgr-executor.md), [expmgr-lifecycle](../objects/tooling/expmgr-lifecycle.md) | adoption of running trainings and jobs after a restart; the planned remote executor |
| expmgr framework adapter, `[adapter]` in `expmgr.toml` | [expmgr-executor](../objects/tooling/expmgr-executor.md), [expmgr-lifecycle](../objects/tooling/expmgr-lifecycle.md) | every training's command line, config resolution and validation, which checkpoint a resume takes, the stop signal; its defaults are LightningCLI's (point-frustums sets none) |
| expmgr jobs, locks, `[[jobs]]` in `expmgr.toml` | [expmgr-jobs-locks](../objects/tooling/expmgr-jobs-locks.md) | the queue gate; a job writing what a running training reads |
| expmgr store schema, logger, launcher | [expmgr-store](../objects/tooling/expmgr-store.md), [point-frustums-runtime](../objects/model/point-frustums-runtime.md) | old runs' stores (`SCHEMA_VERSION`); progress and ETA of running trainings |
| chunk catalog (`<split>/catalog.json`), `stream_sync`, groups | [nuscenes-data](../objects/data/nuscenes-data.md) | every copy's catalog and the catalogs of schema 1 (upgraded on read); the chunk-hash fingerprint that describe, ledgers and run records share; litdata names its remote cache after `updated_at` |
| data module `selection`, split views (`sampling.split_view`) | [nuscenes-data](../objects/data/nuscenes-data.md), [expmgr-store](../objects/tooling/expmgr-store.md) | litdata ignores `index_path` for a local stream (the view links the chunks); the run's `datasets` record takes the selection from `selected_chunks()` |
| dataset descriptor fields (`dataset.json`: `chunks`, `catalog`, `terms`) or the data jobs (`nuscenes.build`, `data.sync`, `data.remove`) | [nuscenes-data](../objects/data/nuscenes-data.md), [expmgr-jobs-locks](../objects/tooling/expmgr-jobs-locks.md) | expmgr's Data page reads the fields and starts the jobs by kind and params; a job that deletes or writes chunks declares the copy in `writes` (lock L2) |
| stream layout (`<dir>/<split>/index.json`, `dataset.json`) or the `data` block's path args | [expmgr-store](../objects/tooling/expmgr-store.md), [nuscenes-data](../objects/data/nuscenes-data.md) | the run's `datasets` record: a stream no longer named by a path in `data` or without index.json is not recorded |
| expmgr central DB schema | [expmgr](../objects/tooling/expmgr.md) | additive migrations in one transaction, with a test from the schema before |
| expmgr statuses or the `events` triggers | [expmgr](../objects/tooling/expmgr.md), [expmgr-lifecycle](../objects/tooling/expmgr-lifecycle.md) | the event kinds agents wait on (`expmgr watch --until`); a renamed status silently stops a waiting watcher |
| `point_frustums/analysis` (render, ledger, cameras) or their `[[jobs]]` in `expmgr.toml` | [expmgr](../objects/tooling/expmgr.md), [expmgr-jobs-locks](../objects/tooling/expmgr-jobs-locks.md) | the Duel's ledgers (schema `expmgr.ledger/2`); the job params the routes send (`indices`, `split`, `frames`, `probes`) |
| anything in `training_logs/` | [training-logs](../objects/tooling/training-logs.md) | imported runs need their `code-*` worktrees |

## What points into the repo from outside

Nothing in the tree names these; they break silently.

- expmgr (`tools/expmgr`, configured by `expmgr.toml`): the extension cache keyed by the git hashes of `point_frustums/ops/csrc` and `setup.py`; the base config `configs/point_frustums.yaml`; the logged tag names (`Metric/NDS/val`, `Loss/sum/val`, `TargetAssignments/...`); outside trainings found by the manifest's `[external]` patterns.
- Analysis scripts under `training_logs/` (`ot-screen/`, `nms-eval/`, `fpn-eval/`, `layer-usage/`, `object-errors/`, `attention-probe/probe.py`): import `point_frustums` from a pinned worktree and call private methods of `PointFrustums` and the TFE.
- Imported legacy runs: render only with their `training_logs/code-*` worktree.
- expmgr's render and ledger run `python -m point_frustums.analysis.{render,ledger}` in the experiment's worktree (named in `expmgr.toml`); worktrees from before the move lack the module.
