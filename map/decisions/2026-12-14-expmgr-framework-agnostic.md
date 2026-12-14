---
type: decision
status: active
date: 2026-12-14
description: expmgr must stay connectable to any training framework; a JAX setup is the yardstick (not planned to be built)
related: [2026-12-13-expmgr-architecture.md, ../objects/tooling/expmgr-executor.md, ../objects/tooling/expmgr-store.md]
superseded_by:
---

# expmgr is framework-agnostic, with JAX as the yardstick

## Decision

The user added (2026-12-14) an objective that will likely not be implemented soon but that the architecture must allow: expmgr must be connectable to a JAX setup (Flax/Optax loop, Orbax checkpoints, `jax.distributed`) the way it is connected to LightningCLI today, by an adapter alone, with no change to the core.

## Why

The vision covers other model kinds and domains; tying the core to Lightning's checkpoint files, rank variables or `--print_config` would make that a rewrite.

## Rejected

- Lightning-only with a "generic argv" escape hatch: argv alone does not say where checkpoints are, when one is complete, or which process may write metrics.

## Consequences

Holds for every PR (refines A3):
- Checkpoints are adapter-defined entries: a file or a directory (Orbax writes `<step>/` directories asynchronously), with a completeness rule and a resume argument (path or step).
- Rank 0 and the multi-process environment (coordinator, process count, process id per member) are mapped by the adapter; one process per GPU and one per host are both members.
- The store writer (`python/expmgr/store.py`) imports no framework; the hardware overlay, config resolution and stop signal are adapter outputs, config resolution optional.
- Package 7's toy project is a plain numpy loop with directory checkpoints, proving the core needs neither torch nor Lightning.

## Reopen when

A real second framework is connected and needs something this list does not give.
