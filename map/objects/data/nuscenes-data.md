---
type: object
cluster: data
universe: live
status: verified
description: NuScenes dataset, litdata streaming dataset, weighted sampling, the DataModule
verified: 2026-12-08 @ 582357e
entity: point_frustums/dataloaders/nuscenes.py
---

# nuScenes data

`NuScenes` (devkit-backed `Dataset`), `NuScenesStreamingDataset` (litdata, the optimized format used for trainval training), and `NuScenesDataModule` (`LightningDataModule`). Points carry `x, y, z, intensity, timestamp, r, theta, phi`; a batch keeps point clouds as a list (irregular sizes).

## Why this shape

Raw trainval lidar is too large to keep on disk, so it is converted part by part into a streamed litdata format (raw parts are deleted after export) and training reads that. The devkit path stays for mini and for evaluation. Weighted frame sampling counters class imbalance.

## Shape

- Dataset: `point_frustums/dataloaders/nuscenes.py:105`; streaming `:682`; collate `:713`; DataModule `:766`.
- Streaming build CLI: `python -m point_frustums.dataloaders.build_streaming` (`point_frustums/dataloaders/build_streaming.py:539`; resumable: per-part raw file lists, `*.prev` restore point, SIGTERM exit 3 at a safe point, pinned `build_config.yaml`, `--source-dir`); remote storage helpers `point_frustums/utils/storage.py`.
- Sampling: `point_frustums/dataloaders/sampling.py:34` (SamplingConfig), `:67` (frame weights from per-class target counts).
- Dataset config: `point_frustums/config_dataclasses/dataset.py:108`, YAML `configs/datasets/nuscenes.yaml`.
- Data roots are cached per machine in `.data-root.yaml` (gitignored); never commit it. Without a terminal (nohup, a DDP rank, a remote launch), a missing root is not prompted for: `data_root_getter` returns None and only reading the raw dataset fails (`require_data_root`).

## Connected to

- **owns:** the sample dict format consumed by [augmentations](augmentations.md) and the model.
- **joins:** [configs](configs.md); the local streams under `litdata/` (mini stream in the EGO frame, trainval stream in LIDAR_TOP).
- **looks-like-but-is-not:** `scripts/prepare_nuscenes_dataset.py` (downloads raw archives; not the streaming build).

## If you change this

- **Hits:** the streamed format (a change may need a re-export of all parts, which needs the raw data again), augmentations, collate, every config's `data:` block.
- **Does not hit:** the model, as long as the point channel list is unchanged.

## Surfaces

| Surface | Role |
|---|---|
| `test/dataloaders/`, `test/config_dataclasses/test_dataset.py` | tests (some skip without the mini dataset) |

## See

- Source: `point_frustums/dataloaders/nuscenes.py`
