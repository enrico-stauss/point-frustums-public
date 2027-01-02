---
type: uncertainty
status: open
date: 2026-12-24
revisit: 2027-01-25
description: Which of radial anchor and depth-aware FPN gives the gain of gallium/max-radial-depth-frames, and which part of the multi-query run adds to it? (Dropout isolated - hurts)
related: [../findings/2026-12-24-gallium-radial-depth.md, ../findings/2026-12-30-dropout-hurts-radial-depth.md, ../decisions/2026-12-02-cmp-series-isolates-changes.md]
resolved_by:
---

# Which of the bundled gallium changes matter?

## Why it matters

The next baseline should take what helps and drop what only costs compute.

## What we know

- `gallium/max-radial-depth-frames` changed the anchor, the depth-aware FPN and dropout (0.1 -> 0) together.
- **Dropout is isolated** ([dropout hurts](../findings/2026-12-30-dropout-hurts-radial-depth.md)): `Dropout2d` (0.1) in neck+head drops NDS from 0.3089 to 0.2674 (mAP 0.1571 -> 0.1279), and neck-only drops it to 0.2744 (mAP 0.1413). Even with 0.1/0.1 dropout, radial anchor + depth-aware FPN still accounts for +0.0717 NDS / +0.0437 mAP over `gallium/max-b2`.
- `gallium/tfe-multiquery-colab-b4` differs from `max-radial-depth-frames` by the TFE, two queries, the learned anchor and the batch layout (4 x 4 instead of 2 x 8).

## How to resolve

Anchor vs depth-aware FPN: one run with the anchor alone. Learned anchor vs TFE: one max-pooling run with the learned anchor is not possible as is (it comes from the TFE's attention), so a TFE run with the minimum anchor.

## Resolution
