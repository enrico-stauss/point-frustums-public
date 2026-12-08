---
type: uncertainty
status: open
date: 2026-12-08
revisit: 2026-12-29
description: cmp-tfe-rope-muon changes RoPE, TFE width (64/4/3) and the optimizer at once - a gain cannot be attributed
related: [../decisions/2026-12-02-cmp-series-isolates-changes.md, 2026-12-08-does-tfe-only-average.md]
resolved_by:
---

# Which part of cmp-tfe-rope-muon matters?

## Why it matters

The series rule is one change per run. This queued run combines rotary position encodings in the self attention (longitudinal / lateral / timestamp axes), a 64/4/3 TFE, and Muon (branch `tfe-rope` e67a0bc). Muon alone gives a large gain on cmp-max.

## What we know

Muon: cmp-max 0.105 -> 0.147 NDS. TFE with AdamW: 0.101. Nothing yet on RoPE or the wider TFE alone.

## How to resolve

Compare against a Muon TFE without RoPE at the same width (and, if it helps, RoPE at the original width). If cmp-tfe-rope-muon ~ cmp-max-muon, neither RoPE nor width adds anything over Muon.

## Resolution
