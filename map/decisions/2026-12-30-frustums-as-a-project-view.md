---
type: decision
status: active
date: 2026-12-30
description: What the model sees of a frame is logged as statistics per frustum (artifact point-frustums/frustums@v1) and shown by a view of this project, not by expmgr's point cloud viewer
related: [2026-12-27-custom-views-in-a-sandbox.md, 2026-12-15-media-types-and-canonical-sample.md, 2026-12-25-ledger-level-comes-from-the-model.md, ../objects/tooling/logging.md]
superseded_by:
---

# What the model sees is a view of this project, on statistics per frustum

## Decision

The user's call after a series of mock-ups: a frame can be seen from the origin of the frustums, in
the model's own discretization, with the featuremap cell behind each prediction.

- The view lives in `.expmgr/views/frustums` and reads an artifact of this project. expmgr's point cloud viewer gets no
  origin lock, no frustum grid and no notion of a predicting cell.
- The artifact holds five statistics per frustum (mean and std of the intensity; mean, std and nearest of the range) and
  the number of points, from **all** points of the frame in units before normalization, not a subsample of points.
- Points nearer than 2 m are left out of the statistics (not of what the model gets).
- `get_detections` returns the index of the featuremap cell of each detection, and the model turns it into angles. The
  view draws angles and takes the grid from the meta, so it knows neither the strides nor the size of the grid.

## Why

The origin of the frustums and the cells of the pyramid mean something to this model only; the core of expmgr stays free
of project knowledge, and custom views exist for this case. The purpose is to see why the model does well or badly: the
60,000 points of a logged point cloud seen from the origin show gaps that the subsample made, while statistics show what
the encoder bins, in about 100 to 200 kB a frame. The std shows a frustum that mixes surfaces, and the nearest range the
object in front of them.

## Rejected

- **A tick "lock at the origin" in the point cloud view:** the first idea; mostly black between subsampled points, and
  the frustums would have entered the general viewer.
- **All points in the artifact:** about 270,000 a frame, where the statistics of the frustums they fall into are enough.

## Consequences

- An empty frustum is `count == 0`; its statistics are 0, never NaN. A change of the layout is `@v2`.
- What the image shows is a frame's input, not the features: a cell sees more than the area drawn for it.
- An expmgr package from before the artifacts takes the other frames and leaves this one out.

## Reopen when

A second project wants to look from a sensor's origin (then the lock belongs into expmgr's viewer), or the statistics
hide what explains an error (then log the points of single frustums).
