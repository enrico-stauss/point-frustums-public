---
type: uncertainty
status: open
date: 2026-12-08
revisit: 2026-12-29
description: How much velocity and orientation are learned per range - no metric yet; aggregate mAVE/mAOE hide it
related: [../findings/2026-12-08-velocity-learned-slowly.md]
resolved_by:
---

# Velocity and orientation by range

## Why it matters

The user's assessment (renders, per-range duel) says they are learned slowly and that the TFE helps at range; aggregate mAVE shows nothing. Decisions on encoders and on moving inserted objects depend on which is right.

## What we know

Moving AVE 2.6-2.8 vs 3.2 for a zero baseline, all encoders; AOE flat across points in box (2026-12-02).

## How to resolve

Report AVE and AOE (flip-insensitive too) by range bin and by moving/static from the expmgr ledgers, per run and over checkpoints. A falling curve over training with a TFE advantage beyond ~30 m confirms the assessment.

## Resolution
