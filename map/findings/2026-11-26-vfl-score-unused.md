---
type: finding
status: current
basis: inference
date: 2026-11-26
description: score_vfl_factor only affects detections (metrics, renders), never the losses; the vfl head is trained but unused at 0
related: [../uncertainties/2026-11-26-vfl-score-factor-untested.md, ../objects/model/point-frustums-runtime.md]
superseded_by:
---

# The IoU-aware (vfl) score is trained but not used for scoring

## Result

`get_detections` scores with `sigmoid(class + score_vfl_factor * vfl)` (`point_frustums/models/point_frustums.py::get_detections`); the losses use the full featuremap and never see this score. With `score_vfl_factor: 0` the vfl head is trained but does nothing at inference. A rising vfl loss is expected: its IoU targets come from the predicted boxes, so its floor rises as the boxes improve.

## How it was measured

Code reading, 2026-11-26.

## Caveats

None for the mechanism; the effect of a nonzero factor was measured on 2026-12-24 ([sweep](2026-12-24-vfl-score-factor-sweep.md)).

## Implies

Tested since: 0.5 helps the best runs ([sweep](2026-12-24-vfl-score-factor-sweep.md)).
