---
type: finding
status: current
basis: measured
date: 2026-12-06
description: Camera projection matches the devkit to 1e-4 px; radar radial velocity correlates 0.99 with box velocity
related: [../decisions/2026-12-06-camera-fusion-design.md]
superseded_by:
---

# Fusion geometry is correct

## Result

Projection into the cameras equals the nuScenes devkit to 1e-4 px. Radar radial velocity vs box velocity: correlation 0.99.

## How it was measured

Tests on branch `camera-fusion` (28ffd0b), v1.0-mini.

## Caveats

Not trained beyond `fast_dev_run`.

## Implies

Fusion can be trained once the user gives the go.
