---
type: decision
status: active
date: 2026-12-15
description: expmgr owns media types, writers and views; projects produce into them through one adapter per dataset; the current sample and box format is canonical, extended by what a sample labels
related: [2026-12-27-custom-views-in-a-sandbox.md, 2026-12-13-expmgr-architecture.md, 2026-12-14-expmgr-framework-agnostic.md, ../objects/data/sample-format.md, ../objects/data/nuscenes-data.md, ../objects/tooling/expmgr.md]
superseded_by:
---

# expmgr knows media types; projects produce into them; one canonical sample across datasets

## Decision

**expmgr owns the types, the writers and the views.** Versioned schemas for a point cloud frame, an image, a camera view
(image + calibration, projected onto a frame) and an object ledger (`expmgr.ledger/…`), the framework-free Python
writers for them (the logger for live media, a ledger writer for analysis files), and the views (point cloud viewer,
camera overlay, Duel, charts). A plugin system (a project shipping its own viewer) waits for a second project that
needs a type expmgr lacks. (Changed on 2026-12-27: a project ships [views of its own](2026-12-27-custom-views-in-a-sandbox.md)
for data expmgr has no type for; the types above stay expmgr's.)

**The project owns the producers.** Live logging in `point_frustums/logging`; the analysis jobs (ledger, render, camera
lookup) move to `point_frustums/analysis` and are declared as `[[jobs]]` in `expmgr.toml` (1-P5). The UI's buttons
call those jobs; matching rules and probes are the producer's, the ledger only stores their results.

**Adapters go by dataset, not by model.** A dataset adapter maps a native sample to the canonical sample (below); a
model maps its batch to detections in the canonical box format. PointPillars and PointFrustums share the nuScenes
adapter.

**The current format is canonical** ([sample format](../objects/data/sample-format.md)): the `Sample` named tuple,
named point channels, and the `Boxes`/`Targets` dicts (`class, center, wlh, orientation, velocity, attribute,
score`). The nuScenes evaluator and the submission callback already convert from it; a KITTI evaluator would do the
same. Two additions are fixed now, built with the second dataset:
- **What a sample labels:** the classes the source dataset annotates, and the annotated region (KITTI: the front
  camera's field of view only). The loss ignores detections outside them; an evaluation scores only inside them.
- **One coordinate frame across datasets:** a ground-level vehicle frame. Today the frame is a dataset setting
  (`annotations.coos`: the mini stream is in EGO, the trainval stream in LIDAR_TOP).

**Evaluation belongs to the evaluation data.** The matching rule and the metric (nuScenes: 2 m centre distance and
NDS; KITTI: 3D IoU 0.7/0.5 and AP3D) come from the adapter of the dataset evaluated on. Validation metrics are logged
per dataset (`val/<dataset>/<metric>`) once there is more than one.

**What expmgr's types carry now** (so that mixing and cross-evaluation need no schema change):
1. Class names, not only indices: every file carries its class list, and comparisons go by name.
2. A dataset id per ledger and per frame; the Duel joins two ledgers on (dataset, sample).
3. The rule in the ledger's meta: matching rule, evaluated classes, the model → eval class mapping, the annotated
   region. Two ledgers are comparable only if these match; the Duel says when they do not.
4. An optional annotated region per frame; the viewer greys out the rest.
5. A run records a list of datasets (id, fingerprint, weight in the mix), not one.
6. Named point channels in the point cloud type; the viewer colours by any of them.

## Why

Two questions the user wants open: training on a mix of datasets (nuScenes + KITTI), and evaluating a checkpoint on
another dataset's validation split. Both fail silently without the label scope: KITTI labels only the front camera's
view and fewer classes, so a nuScenes model's correct detections elsewhere would count as false positives, and mixed
training would teach the model to suppress classes and regions a sample merely does not label. Class indices differ
per dataset, so any comparison by index is wrong across them. Fixing names, dataset ids and rules in the types now
costs a few fields; retrofitting them after ledgers and runs exist costs a migration of each.

## Rejected

- **A new canonical format.** The current dicts already serve the model, the augmentations, NDS and the submission;
  a second format would need converters both ways without a reader that wants it.
- **Adapters per model** (point-frustums logs nuScenes its way, PointPillars its way): duplicates the dataset
  knowledge per model and breaks cross-evaluation.
- **The whole ledger as a project plugin** (producer, schema and Duel in the project): no second project needs a
  different Duel; the cost is a plugin system now.
- **Building KITTI support now:** no training needs it yet; the interface above keeps it possible.

## Consequences

- 1-P5 moves the producers and keeps the schemas and views in expmgr; the ledger schema step (items 1-3) comes first,
  so the move is a pure move.
- Items 4-6 change the frame type and the run meta; they touch the logger and the callback, so they follow the
  logging PRs (#49-#52).
- A second dataset needs: its adapter (taxonomy via `class_aliases`/`alias_to_class`, frame, channels, label scope),
  per-dataset normalization statistics, a weighted mix of streams, and a loss that respects the label scope.
- Whether the domain gap between two lidars allows the mix to help is an experiment's question, not this one's.

## Reopen when

A dataset's samples cannot be expressed in the canonical sample (then extend it, versioned).
