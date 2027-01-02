---
type: object
cluster: data
universe: live
status: verified
description: LightningCLI YAML configs and the dataclasses that type them; the repo defaults are the baseline of the series after cmp
verified: 2026-12-30 @ 980da61e
entity: configs/point_frustums.yaml
---

# Configs

`configs/point_frustums.yaml` (trainer, callbacks, loggers) includes `configs/datasets/nuscenes.yaml` and `configs/models/point_frustums.yaml`. Typed by the dataclasses in `point_frustums/config_dataclasses/`. Parsed by `LightningCLI` with `parser_mode: omegaconf`.

## Why this shape

One resolved YAML per run is the full record of what ran; expmgr stores exactly that per experiment.

## Shape

- Model and assignment dataclasses: `point_frustums/config_dataclasses/point_frustums.py::TargetAssignment`, `ConfigDiscretize`, `ConfigTransformerFrustumEncoder`.
- Dataset: `point_frustums/config_dataclasses/dataset.py`; FPN levels: `point_frustums/config_dataclasses/fpn.py`.
- The repo defaults are the baseline of the series after cmp ([decision](../../decisions/2026-12-09-next-series-baseline.md)): cmp-max-muon's settings (Muon, FPN l0-l3 at 64 channels, unshared heads, quality-mass k, LIDAR_TOP frame, weighted sampling, the exact normalization statistics) with 56x480 square 0.75 deg frustums (polar 79..121 deg; 32x480 beam-aligned until 2026-12-11), l1-l3 halving both axes, and ub 4 / lb 1.6. The cmp series ran on 40x360 (polar 80..120 deg) with ub 2 / lb 0.8.
- Trainer: the callback `point_frustums.logging.LogFrames` (frames: train every 2000 steps, validation samples 0/1000/2000; [logging](../tooling/logging.md)); `ExpmgrLogger` the only logger (no TensorBoard, user's call 2026-12-16; no W&B, 2026-12-10; its `version_N` holds the checkpoints and `config.yaml`; `LogLayout` only writes TensorBoard's chart layout, so it is not listed either), no LSUV initialization; checkpoints of the best validation NDS (the constant name `best.ckpt`, overwritten in place,
[decision](../../decisions/2026-12-30-best-checkpoint-constant-name.md)) and the last epoch, as in the cmp series. OneCycle ends at 1e-6 (`final_div_factor: 100` at lr 5e-3).
- `streaming_data_root` is relative to the working directory (`litdata/nuscenes-trainval-lidar`); experiment configs carry the absolute path.
- The resolved config of each experiment is the truth: `experiments/<group>/<name>/config.yaml` on its branch.

## Connected to

- **joins:** every model and data card; [expmgr](../tooling/expmgr.md) (config diff vs baseline, `--print_config` validation).
- **looks-like-but-is-not:** `training_logs/configs-*/` (legacy shell-queue configs, outside the repo, superseded by expmgr).

## If you change this

- **Hits:** every new experiment created from the base config; validation of forks; `expmgr new --config` resolves overlays against the base commit's `configs/`.
- **Does not hit:** experiments already created (their config is a full copy).

## Surfaces

| Surface | Role |
|---|---|
| expmgr `configdocs.py` | reads dataclass docstrings to describe parameters |
