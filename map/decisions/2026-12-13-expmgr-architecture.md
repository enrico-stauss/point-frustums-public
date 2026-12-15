---
type: decision
status: active
date: 2026-12-13
description: expmgr's architecture is fixed ahead (A1-A11) - one tool from laptop to cluster, built only as far as needed now
related: [../objects/tooling/expmgr.md, ../objects/tooling/expmgr-executor.md, 2026-12-14-expmgr-framework-agnostic.md, 2026-12-14-expmgr-remote-checkpoints-come-home.md]
superseded_by:
---

# expmgr is built for today's needs inside an architecture decided ahead

## Decision

The user decided (2026-12-13): "build it to fit my needs for now, but make the architectural decisions upfront so that it can slowly grow into a more mature version of my vision." The vision is one tool across scales (laptop → one GPU VM → several VMs → a cluster scheduler), later for other model kinds than 3D detection. Every PR must hold the "now" part of these:

| | Decision | Now |
|---|---|---|
| A1 | Placement is a launch property | hardware comes from a launch overlay, the experiment's config stays portable |
| A2 | One executor interface for every place a process runs | opaque handles, `Pending/Alive/Gone/Unreachable`, transport separate from executor |
| A3 | Framework adapters; the core speaks command + resolved config + run dir | no new LightningCLI assumptions in the core (see [framework-agnostic](2026-12-14-expmgr-framework-agnostic.md)) |
| A4 | The core is domain-neutral | no dataset keys, model names or media formats of one project in expmgr |
| A5 | Metrics: SQLite per run, one writer (global rank 0) | ranks > 0 silent; stores copied by snapshot, never read over a network share |
| A6 | Fault tolerance in levels; expmgr supervises, the framework does the math | restart policy field; rolling checkpoints; no training state in the control plane |
| A7 | Agent-native by contract | every UI action in CLI and API; dry runs; refusals explain the fix; no prompts |
| A8 | Data by Location and fingerprint | locks on Locations; a selection of chunk hashes is the version, builds record provenance and terms ([governance](2026-12-16-data-governance-cornerstone.md)) |
| A9 | The control plane runs anywhere, connects outbound only | nothing macOS-only in the core |
| A10 | Secrets never pass through expmgr | only names of credentials |
| A11 | Cost is a record | run meta records executor, GPU type and count, start and end |

The full text with "later" for each is `training_logs/plans-2026-12/ARCHITECTURE.md` (machine-local); the summary for people is `tools/expmgr/docs/architecture.md`.

## Why

Cheap search on the laptop, money spent at the top only on configs that earned it. Retrofitting an executor seam, rank-0 writing or framework neutrality after the code assumes the opposite costs far more than respecting them from the start.

## Rejected

- Adopting an existing tracker as the core (MLflow, Aim, TensorBoard, W&B, DVC experiments; compared in the standalone plan): none ties code per run, a queue and crash resume together.
- Building the remote executor before the quality work: it doubles the process states the scheduler handles.

## Consequences

Reviews check PRs against the "now" column. Packages: 7 (adapters), 9 (scale-up), 10 (fault tolerance) follow the order in the roadmap; the quality package (8) came first.

## Reopen when

The user changes the vision (e.g. multi-user, cloud-hosted server), or a scale step shows an assumption above is wrong.
