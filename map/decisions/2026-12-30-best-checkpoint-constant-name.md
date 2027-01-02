---
type: decision
status: active
date: 2026-12-30
description: the best checkpoint of the base config keeps the constant name best.ckpt, overwritten in place
related: [2026-12-14-expmgr-remote-checkpoints-come-home.md, ../objects/data/configs.md]
superseded_by:
---

# The best checkpoint keeps one constant name

## Decision

The user chose on 2026-12-30 (an agent's proposal): the ModelCheckpoint that monitors the validation NDS in
`configs/point_frustums.yaml` saves under the constant name `best.ckpt` (`filename: best`,
`enable_version_counter: False`), overwritten in place on every improvement, like `last.ckpt` and `rolling.ckpt`
already do.

## Why

expmgr pulls each new complete checkpoint of a remote run into the same relative path of the local run directory
([remote checkpoints come home](2026-12-14-expmgr-remote-checkpoints-come-home.md)) and never deletes a local copy.
Lightning's default name changes with the epoch and step, so every improvement accumulated one local file per
remote run; a constant name makes the pull overwrite the one local copy instead.

## Rejected

- Deleting stale local copies in expmgr: the pull has no reconciliation loop, and the core should not grow one for
  what a config key fixes.
- Keeping the changing name and pulling only at the end: a lost host loses every improvement since the last pull.

## Consequences

New experiments created from the base config write `best.ckpt`; experiments already created keep their resolved
config (a full copy) and their epoch-step names. The adapter's `step_after = "step="` finds no step in
`best.ckpt` (harmless: the newest checkpoint is chosen by mtime, and a resume reads the step from the checkpoint
file, not the name).

## Reopen when

Per-improvement checkpoint history is wanted locally, or expmgr gains the deletion of stale local copies.
