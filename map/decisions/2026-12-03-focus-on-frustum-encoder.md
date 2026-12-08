---
type: decision
status: active
date: 2026-12-03
description: Work focuses on the frustum encoder; the rest of the network comes last
related: [../objects/model/frustum-encoder.md, ../uncertainties/2026-12-08-does-tfe-only-average.md]
superseded_by:
---

# Focus on the frustum encoder

## Decision

The user put the focus entirely on the frustum encoder (pooling variants, TFE, Fourier features, positional encodings); neck, head and assignment changes come last. The user wants to believe attention can learn local geometry (plane orientation, motion, smoothness). Idea backlog: relative positional encoding in the TFE attention, inter-frustum (SST/Swin-like) attention.

## Why

Encoder variants so far all converge to similar outputs; the question is whether a stronger encoder can use within-frustum structure at all.

## Rejected

- Tuning the rest of the network first.

## Consequences

New experiments in the cmp group are encoder variants.

## Reopen when

The attention probe and the RoPE run settle whether the TFE does more than average.
