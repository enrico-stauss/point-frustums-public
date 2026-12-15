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
- Chunk catalog: `<split>/catalog.json` per copy (`point_frustums/utils/catalog.py`, format in its docstring): per chunk sha256, bytes, items, part tag (an int, `"1-5"` for a group, null without parts) and build position, plus the tokens and target counts of its items, so any subset regenerates its `index.json` and `target_counts.pt` (`regenerate`). The build adds the entries of each part after its target counts (`update_catalog`) and refuses a stream with parts done but no catalog until `python -m point_frustums.utils.catalog init --stream <dir or s3://>` converted it (labels from `build_state.json`). Why: the decision `map/decisions/2026-12-15-streams-as-chunk-sets.md` (PR #108).
- Copies: `python -m point_frustums.utils.stream_sync SRC DST [--splits val] [--parts 6 1-5]` (`point_frustums/utils/stream_sync.py`) copies the chunks the destination lacks, by filename and sha256, in either direction; a same-named chunk with another hash, a copy without catalog or another `build_config.yaml` is refused; it never copies `build_state.json` (the building copy's own bookkeeping), `dataset.json` or `*.prev`, and regenerates the destination's `index.json` and `target_counts.pt` from its catalog (index last). `--mirror s3://...` runs it after each part. Credentials only from an AWS profile; `scripts/aws_keychain_creds.py` is the Keychain `credential_process`. The bucket stays private: the nuScenes terms forbid redistribution.
- expmgr jobs `nuscenes.build` and `nuscenes.verify` (`[[jobs]]` in `expmgr.toml`): their checks and the verify command are `python -m point_frustums.dataloaders.build_jobs check-build|check-verify|verify` (`point_frustums/dataloaders/build_jobs.py`; refuses parts that are done, names reads/writes and disk, returns the niced build argv). Started by expmgr, the build writes `EXPMGR_PROGRESS` (`JobProgress` in `build_streaming.py`: archive bytes over all parts, phase, `safe_to_cancel`) in the format of `expmgr.job.progress`, without importing expmgr.
- Stream descriptor CLI: `python -m point_frustums.dataloaders.describe --stream <dir> [--remote s3://… --remote-id r2] [--full --config …]` (`point_frustums/dataloaders/describe.py`) writes `<stream>/dataset.json` (schema `tools/expmgr/schema/dataset-1.json`, `expmgr.dataset/1`) for expmgr's Data page: per location the part tags of its catalogs, items, chunks, fingerprints, objects, and for the remote a `compare` with the local copy by chunk hash (only conflicts warn; a copy without catalog gets the note "no catalog"); an unreadable remote keeps its last values as `unreachable`; full mode adds metadata totals and range panels.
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
| `test/utils/test_catalog.py`, `test/utils/test_stream_sync.py`, S3 tests in `test/dataloaders/test_build_streaming.py` | need `moto` (dev group); a local S3 server from `test/conftest.py` |

## See

- Source: `point_frustums/dataloaders/nuscenes.py`
