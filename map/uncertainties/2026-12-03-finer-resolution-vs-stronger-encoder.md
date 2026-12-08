---
type: uncertainty
status: open
date: 2026-12-03
revisit: 2027-01-05
description: Would a finer frustum grid help small objects more than a stronger encoder? Hypothesis from the extent test
related: [../findings/2026-12-03-recall-vs-angular-extent.md, ../findings/2026-12-05-ub4-lb2-localization.md]
resolved_by:
---

# Resolution or encoder?

## Why it matters

It decides where the next series spends GPU time.

## What we know

Recall rises steeply with angular extent at equal points; precise localization fails even on train frames (resolution limit); `main` defaults to 480 azimuth splits, the cmp series uses 360.

## How to resolve

A run at a finer azimuth grid (e.g. 480 or 720) against the group baseline, compared in recall by angular extent.

## Resolution
