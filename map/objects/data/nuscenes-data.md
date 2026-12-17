---
type: object
cluster: data
universe: live
status: verified
description: NuScenes dataset, litdata streaming dataset, weighted sampling, the DataModule
verified: 2026-12-16 @ 861f1e2
entity: point_frustums/dataloaders/nuscenes.py
---

# nuScenes data

`NuScenes` (devkit-backed `Dataset`), `NuScenesStreamingDataset` (litdata, the optimized format used for trainval training), and `NuScenesDataModule` (`LightningDataModule`). Points carry `x, y, z, intensity, timestamp, r, theta, phi`; a batch keeps point clouds as a list (irregular sizes).

## Why this shape

Raw trainval lidar is too large to keep on disk, so it is converted part by part into a streamed litdata format (raw parts are deleted after export) and training reads that. The devkit path stays for mini and for evaluation. Weighted frame sampling counters class imbalance.

## Shape

- Dataset: `point_frustums/dataloaders/nuscenes.py:115`; streaming `:692`; collate `:723`; DataModule `:776`.
- Streaming build CLI: `python -m point_frustums.dataloaders.build_streaming` (`point_frustums/dataloaders/build_streaming.py`; resumable: per-part raw file lists, `*.prev` restore point, SIGTERM exit 3 at a safe point, pinned `build_config.yaml`, `--source-dir`); remote storage helpers `point_frustums/utils/storage.py`. A build without `--parts` (v1.0-mini: the files on disk) takes the same path as one part: `build_state.json` (totals only), catalog, `--mirror` and the descriptor refresh (mini test C, 2026-12-16: it used to return early and ignore `--mirror`).
- `build_state.json` schema 1 (the format is in the module docstring): per-part items/chunks/bytes, `built_at`, `commit`, `source`, an informational `in_progress`, and `totals` that equal the index sums (`build_streaming.py:425`, `:584`); `data.remove` rewrites the totals of the copy it deletes from. The job progress and SIGTERM handling are in `point_frustums/dataloaders/build_control.py`. Parts done before it get one combined backfill entry (the local trainval stream: `"1-5"`, written on its next build).
- Chunk catalog: `<split>/catalog.json` per copy (`point_frustums/utils/catalog.py`, schema 2, format in its docstring): the dataset id and its terms (`NUSCENES_TERMS` in `nuscenes.py`, never from a config), the builds (commit, `build_config.yaml` sha256, source archives, time, host label; id = 12 hex of their sha256), and per chunk sha256, bytes, items, group (`"6"`, `"1-5"` where only the range of parts is known, null without parts), build position, build id (null if unknown) and optionally the tokens and target counts of its items, so any subset regenerates its `index.json` and `target_counts.pt` (`regenerate`; the counts only if every chunk has them). Schema 1 catalogs (`part`) are upgraded on read. When an operation (a build part, a sync, a remove, `catalog init`) commits its final catalog with other content, the committed catalog it replaced is kept as `<split>/catalog-history/<sha256>.json` (per copy, never synced; a sync's checkpoints never go there). The build adds the entries of each part, one build each, after its target counts (`update_catalog`) and refuses a stream with parts done but no catalog until `python -m point_frustums.utils.catalog init --stream <dir or s3://>` converted it (groups from `build_state.json`); on a stream with catalogs, `init` only sets the dataset (id from `build_config.yaml`, terms from the dataset code) of catalogs that name none, e.g. upgraded from schema 1. Why: the decisions `map/decisions/2026-12-15-streams-as-chunk-sets.md` and `map/decisions/2026-12-16-data-governance-cornerstone.md`.
- Fingerprint of a cataloged split or selection: `"sha256:" + sha256` over the sorted lines `"<chunk> <sha256>"` (`catalog.fingerprint`), equal for every copy with the same chunks (mini test 2: the sha1 of litdata-written `index.json` files differed between identical copies). Used by describe, the ledger's `dataset_identity` and the run's `datasets` record, which also keeps the chunk list; splits without catalog keep the sha1 of `index.json`.
- Selection: the data module's `selection` per split, `{"fraction": 0.25, "seed": 0}` (stratified over groups, rounded to whole chunks) or `{"groups": [...], "chunks": [...]}` (`catalog.select`). `sampling.split_view` regenerates the view's `index.json` and `target_counts.pt` into `<streaming_cache_dir or litdata's>/views/<fingerprint>/<split>`; a remote stream reads it as `StreamingDataset(index_path=...)`, a local one through symlinks to the chunks in that directory, because litdata ignores `index_path` when the local split has an `index.json` (checked on litdata 0.2.76). The sampler's counts come from the view.
- Copies: `python -m point_frustums.utils.stream_sync SRC DST [--splits val] [--groups 6 1-5] [--chunks chunk-0-0.bin val/chunk-0-1.bin]` (`point_frustums/utils/stream_sync.py`) copies the chunks the destination lacks, by filename and sha256, in either direction; a same-named chunk with another hash, a copy without catalog or another `build_config.yaml` is refused; it never copies `build_state.json` (the building copy's own bookkeeping), `dataset.json`, the catalog history or `*.prev`, and regenerates the destination's `index.json` and `target_counts.pt` from its catalog (index last), whose dataset, terms and builds come from the source. `stream_sync.remove` deletes chunks from one copy (catalog, index and counts first, then the files) and refuses chunks that no other copy holds unless the last copy may go. `--mirror s3://...` runs it after each part. Credentials only from an AWS profile; `scripts/aws_keychain_creds.py` is the Keychain `credential_process`. The bucket stays private: the nuScenes terms forbid redistribution.
- expmgr jobs (`[[jobs]]` in `expmgr.toml`, checks and commands in `point_frustums/dataloaders/build_jobs.py`): `nuscenes.build` (version trainval or mini, parts, target local/bucket/both = local with `--mirror`; `chunk_bytes` 32/64/128/256MB, default 64MB, and `keep_raw`; refuses parts the output's catalog holds and a stream pinned to another version or chunk size (`build_config.yaml`; the build itself refuses too), warns about parts another known copy holds; returns the niced build argv), `nuscenes.verify`, `data.sync` (the check runs the sync dry; params as space-separated words) and `data.remove` (the other copies are the locations of the descriptors naming the location; the check lists the chunks without other copy). The jobs that touch the bucket take `profile` (default `pf-r2-rw`; the CLIs' `--profile`, `storage.use_profile`), since a job inherits the server's environment, which names no profile. Every job declares the copies it writes, so expmgr's lock L2 holds it while a training reads them. Started by expmgr, the build writes `EXPMGR_PROGRESS` (`JobProgress` in `build_streaming.py`: archive bytes over all parts, phase, `safe_to_cancel`) in the format of `expmgr.job.progress`, without importing expmgr.
- Stream descriptor CLI: `python -m point_frustums.dataloaders.describe --stream <dir> [--remote s3://… --remote-id r2] [--also litdata] [--full]` (full mode reads the dataset settings from the stream's `build_config.yaml`: version, sensors, taxonomy; no training config) (`point_frustums/dataloaders/describe.py`) writes `<stream>/dataset.json` (schema `tools/expmgr/schema/dataset-1.json`, `expmgr.dataset/1`) for expmgr's Data page: per location the part tags of its catalogs, items, chunks, fingerprints, objects, and for the remote a `compare` with the local copy by chunk hash (only conflicts warn; a copy without catalog gets the note "no catalog"), per location `chunks` (what it holds; an absent copy holds none, so it can be synced into), per stream `catalog` (the union of the entries, in index order, with `classes`: the chunk's objects per class, summed from the catalog's item counts) and `terms`; an unreadable remote keeps its last values as `unreachable`; full mode adds metadata totals and range panels. A described stream keeps its descriptor's id unless `--id` names another. `--also <dir>` describes every other `<dir>/*/dataset.json` again from what it names (stream, remote, profile, id; quick mode), so expmgr's refresh after a job covers every dataset; one that fails is reported and skipped.
- Training from a bucket: `streaming_data_root: s3://...` with `streaming_cache_dir` (litdata's `cache_dir`). Weighted sampling reads random items, so a cache smaller than the train split downloads a chunk for nearly every item; `warn_on_cache_thrash` (`nuscenes.py:1019`) warns, and the recommended path is a `stream_sync` copy to local disk.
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
| `test/utils/test_catalog.py`, `test/utils/test_stream_sync.py`, S3 tests in `test/dataloaders/test_build_streaming.py`, `test_build_jobs.py`, `test_sampling.py` | need `moto` (dev group); a local S3 server from `test/conftest.py` |

## See

- Source: `point_frustums/dataloaders/nuscenes.py`
