---
type: finding
status: current
basis: measured
date: 2026-12-08
description: cmp-tfe-fourier (Fourier features of in-frustum distances) reaches NDS 0.094 vs 0.101 for cmp-tfe - a worse fit, not overfitting
related: [2026-12-02-tfe-no-gain-over-max.md]
superseded_by:
---

# Fourier distance features make the TFE fit worse

## Result

`cmp/cmp-tfe-fourier`: NDS 0.094; `cmp-tfe`: 0.101. The training loss is worse too, so this is a worse fit, not overfitting.

## How it was measured

- Run: expmgr `cmp/cmp-tfe-fourier` (Fourier features of the local distance to the frustum mean: meters, longitudinal and lateral only, 2 cm to 1 m, 24 channels; branch `encoder-pooling` 83596c1).
- The run finished 2026-12-08 (final val, epoch 11).

## Caveats

Single seed.

## Implies

Explicit high-frequency distance features do not help the TFE at this resolution.
