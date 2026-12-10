---
type: decision
status: superseded
date: 2026-12-03
description: The gitignored status dashboard (training_logs/dashboard, port 8765) was rebuilt in layers with tests
related: [2026-12-05-experiments-through-expmgr.md]
superseded_by: 2026-12-05-experiments-through-expmgr.md
---

# Layered rebuild of the status dashboard

## Decision

After repeated patch-and-break cycles the user asked for a bottom-up rebuild: `runs.py` (discovery), `progress.py` (pure status/ETA logic), `report.py`, `server.py` + `web/`; `training_logs/status_report.py` is only a launcher.

## Why

"Stop fixing things here and breaking others there."

## Rejected

- More spot fixes on the monolith.

## Consequences

If it is ever touched: change progress logic only in `progress.py`, extend `test_progress.py`, run `python -m pytest training_logs/dashboard` before restarting. The schedule comes from each run's saved config.

## Reopen when

Superseded by expmgr for all new runs.
