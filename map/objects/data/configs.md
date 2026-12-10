---
type: object
cluster: data
universe: live
status: verified
description: LightningCLI YAML configs and the dataclasses that type them; repo defaults differ from the cmp series
verified: 2026-12-08 @ 582357e
entity: configs/point_frustums.yaml
---

# Configs

`configs/point_frustums.yaml` (trainer, callbacks, loggers) includes `configs/datasets/nuscenes.yaml` and `configs/models/point_frustums.yaml`. Typed by the dataclasses in `point_frustums/config_dataclasses/`. Parsed by `LightningCLI` with `parser_mode: omegaconf`.

## Why this shape

One resolved YAML per run is the full record of what ran; expmgr stores exactly that per experiment.

## Shape

- Model and assignment dataclasses: `point_frustums/config_dataclasses/point_frustums.py` (TargetAssignment `:61`, discretization `:104`, TFE `:179`).
- Dataset: `point_frustums/config_dataclasses/dataset.py`; FPN levels: `point_frustums/config_dataclasses/fpn.py`.
- Repo defaults are not the cmp-series settings: `main` has 480x40 frustums (polar 60..100 deg) and l0-l4; the cmp series uses 360x40 (polar 80..120 deg) and l0-l3. The resolved config of each experiment is the truth: `experiments/<group>/<name>/config.yaml` on its branch.
- The main checkout carries uncommitted `configs/*.yaml` edits by the user. Never touch them ([decision](../../decisions/2026-12-05-cleanup-and-merge-plan.md)).

## Connected to

- **joins:** every model and data card; [expmgr](../tooling/expmgr.md) (config diff vs baseline, `--print_config` validation).
- **looks-like-but-is-not:** `training_logs/configs-*/` (legacy shell-queue configs, outside the repo, superseded by expmgr).

## If you change this

- **Hits:** every new experiment created from the base config; validation of forks; `expmgr new --config` resolves overlays against the base commit's `configs/`, not the main checkout's edited ones.
- **Does not hit:** experiments already created (their config is a full copy).

## Surfaces

| Surface | Role |
|---|---|
| expmgr `configdocs.py` | reads dataclass docstrings to describe parameters |

## See

- Source: `configs/`
