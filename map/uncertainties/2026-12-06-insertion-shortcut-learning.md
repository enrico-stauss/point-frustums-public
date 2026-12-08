---
type: uncertainty
status: open
date: 2026-12-06
revisit: 2027-01-05
description: Does synthetic object insertion help, or does the model learn a shortcut on the simple shapes?
related: [../decisions/2026-12-06-object-insertion-synthetic-meshes.md]
resolved_by:
---

# Insertion: help or shortcut?

## Why it matters

Main risk of the insertion plan.

## What we know

`cmp/cmp-max-insert` (cmp-max + insertion only) is queued.

## How to resolve

Compare cmp-max-insert vs cmp-max overall and in the duel by range and class; check recall on real sparse objects, not on inserted ones. A gain on far/sparse classes without a drop elsewhere means no harmful shortcut.

## Resolution
