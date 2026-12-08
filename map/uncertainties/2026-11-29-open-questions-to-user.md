---
type: uncertainty
status: open
date: 2026-11-29
revisit: 2026-12-15
description: Unanswered by the user - a radial error in meters metric, and the intended NMS semantics (fast-NMS, distance/volume)
related: [../findings/2026-11-29-radial-bias-by-range.md, ../decisions/2026-11-29-nms-half-diagonal-precheck.md]
resolved_by:
---

# Two questions still waiting for the user

## Why it matters

The radial distance is, per the user, one of the most important losses, but no metric reports it in meters. NMS semantics affect mAP directly.

## What we know

Radial bias by range is measured once (finding). The exact half-diagonal pre-check is in place; whether greedy or fast-NMS is intended was never confirmed.

## How to resolve

Ask the user at the next natural point; record each answer as a decision.

## Resolution
