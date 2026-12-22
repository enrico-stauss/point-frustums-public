---
type: decision
status: active
date: 2026-12-14
description: checkpoints of remote trainings are pulled to the local run directory - per-experiment policy or a button per checkpoint
related: [2026-12-13-expmgr-architecture.md, ../objects/tooling/expmgr.md]
superseded_by:
---

# Remote checkpoints come home to the local run directory

## Decision

The user wants (2026-12-14) the expmgr server to obtain the checkpoints of remote trainings, either during training or by a UI button per checkpoint. A remote run mirrors into the experiment's existing local `training_logs/experiments/<group>/<name>/run/` (created at creation), at the same relative paths as a local run. A per-experiment pull policy: `none`, `end` (last and best when the run ends) or `new` (the default: each new complete checkpoint during training, as a background transfer job with a bandwidth limit, one transfer per run at a time; the rolling checkpoint excluded unless asked, or, since 2026-12-22, unless the run recovers by itself with `restart_policy`: until the first validation it is the only one). The checkpoint list shows where each one is (remote, local, both) with a Download button and `expmgr pull`.

## Why

A VM is rented and can vanish; a checkpoint only on it is lost with it. Local copies let renders and ledgers run unchanged and allow resuming on any host.

## Rejected

- Pull only on demand and at the end (the earlier plan): a lost VM loses everything since the last manual pull.
- Streaming checkpoints through the server: puts the control plane in the data path (A6).

## Consequences

The remote plan's checkpoint section (`training_logs/code-expmgr-remote/PLAN.md`) carries the policy; "complete" comes from the framework adapter ([framework-agnostic](2026-12-14-expmgr-framework-agnostic.md)); finalize waits for the last transfer.

## Reopen when

Checkpoints become too large for the home link (then: pull `best` only, or keep them in a bucket the VM writes to).
