---
type: object
cluster: data
universe: live
status: verified
description: NuScenes dataset, litdata streaming dataset, weighted sampling, the DataModule
verified: 2026-12-12 @ 78b0e5c
entity: point_frustums/dataloaders/nuscenes.py
---

# nuScenes data

`NuScenes` (devkit-backed `Dataset`), `NuScenesStreamingDataset` (litdata, the optimized format used for trainval training), and `NuScenesDataModule` (`LightningDataModule`). Points carry `x, y, z, intensity, timestamp, r, theta, phi`; a batch keeps point clouds as a list (irregular sizes).

## Why this shape

Raw trainval lidar is too large to keep on disk, so it is converted part by part into a streamed litdata format (raw parts are deleted after export) and training reads that. The devkit path stays for mini and for evaluation. Weighted frame sampling counters class imbalance.

## Shape

- Dataset: `point_frustums/dataloaders/nuscenes.py:108`; streaming `:685`; collate `:716`; DataModule `:769`.
- Streaming build CLI: `python -m point_frustums.dataloaders.build_streaming` (`point_frustums/dataloaders/build_streaming.py:704`; resumable: per-part raw file lists, `*.prev` restore point, SIGTERM exit 3 at a safe point, pinned `build_config.yaml`, `--source-dir`); remote storage helpers `point_frustums/utils/storage.py`.
- `build_state.json` schema 1 (the format is in the module docstring): per-part items/chunks/bytes, `built_at`, `commit`, `source`, an informational `in_progress`, and `totals` that equal the index sums (`:375`, `:538`). Parts done before it get one combined backfill entry (the local trainval stream: `"1-5"`, written on its next build).
- Bucket copy: `--mirror s3://...` copies a local build after each part and refuses to start when the bucket is ahead (`:404`, `:598`); the copy itself is `python -m point_frustums.utils.stream_sync SRC DST [--splits val]` (`point_frustums/utils/stream_sync.py`, prefix guard `check_prefix`; `--splits` copies only some splits, e.g. to stay within a free tier, and cuts the totals of `build_state.json` to them; the descriptor then compares local and remote on the splits both hold). Credentials only from an AWS profile; `scripts/aws_keychain_creds.py` is the Keychain `credential_process`. The bucket stays private: the nuScenes terms forbid redistribution.
- expmgr jobs `nuscenes.build` and `nuscenes.verify` (`[[jobs]]` in `expmgr.toml`): their checks and the verify command are `python -m point_frustums.dataloaders.build_jobs check-build|check-verify|verify` (`point_frustums/dataloaders/build_jobs.py`; refuses parts that are done, names reads/writes and disk, returns the niced build argv). Started by expmgr, the build writes `EXPMGR_PROGRESS` (`JobProgress` in `build_streaming.py`: archive bytes over all parts, phase, `safe_to_cancel`) in the format of `expmgr.job.progress`, without importing expmgr.
- Stream descriptor CLI: `python -m point_frustums.dataloaders.describe --stream <dir> [--remote s3://… --remote-id r2] [--full --config …]` (`point_frustums/dataloaders/describe.py`) writes `<stream>/dataset.json` (schema `tools/expmgr/schema/dataset-1.json`, `expmgr.dataset/1`) for expmgr's Data page: per location parts, items, chunks, fingerprints, objects; an unreadable remote keeps its last values as `unreachable`; full mode adds metadata totals and range panels.
- Training from a bucket: `streaming_data_root: s3://...` with `streaming_cache_dir` (litdata's `cache_dir`). Weighted sampling reads random items, so a cache smaller than the train split downloads a chunk for nearly every item; `warn_on_cache_thrash` (`:1006`) warns, and the recommended path is a `stream_sync` copy to local disk.
- Sampling: `point_frustums/dataloaders/sampling.py:34` (SamplingConfig), `:67` (frame weights from per-class target counts).
- Dataset config: `point_frustums/config_dataclasses/dataset.py:108`, YAML `configs/datasets/nuscenes.yaml`.
- Data roots are cached per machine in `.data-root.yaml` (gitignored); never commit it. Without a terminal (nohup, a DDP rank, a remote launch), a missing root is not prompted for: `data_root_getter` returns None and only reading the raw dataset fails (`require_data_root`).

## Connected to

- **produces:** the [sample format](sample-format.md) (canonical across datasets), consumed by [augmentations](augmentations.md) and the model.
- **joins:** [configs](configs.md); the local streams under `litdata/` (mini stream in the EGO frame, trainval stream in LIDAR_TOP).
- **looks-like-but-is-not:** `scripts/prepare_nuscenes_dataset.py` (downloads raw archives; not the streaming build).

## If you change this

- **Hits:** the streamed format (a change may need a re-export of all parts, which needs the raw data again), augmentations, collate, every config's `data:` block.
- **Does not hit:** the model, as long as the point channel list is unchanged.

## Surfaces

| Surface | Role |
|---|---|
| `test/dataloaders/`, `test/config_dataclasses/test_dataset.py` | tests (some skip without the mini dataset) |
| `test/utils/test_stream_sync.py`, S3 tests in `test/dataloaders/test_build_streaming.py` | need `moto` (dev group); a local S3 server from `test/conftest.py` |

## See

- Source: `point_frustums/dataloaders/nuscenes.py`
