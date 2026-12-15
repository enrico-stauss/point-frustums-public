# Temporary by intent

Everything kept on purpose for a while, with the condition that ends it. Code that belongs to an entry carries the
comment `TEMPORARY: see map/temporary.md`. Rule: [code-quality](processes/code-quality.md), all code, rule 3.

When a PR merges into `main`, the agent reads this list and opens a cleanup PR for every entry whose condition is
met; the cleanup removes the entry and its markers.

| Since | What | Where | Remove when |
|---|---|---|---|
| 2026-12-15 | The base config lists only TensorBoard; the launcher appends ExpmgrLogger (6-L4 waits) | `configs/point_frustums.yaml` (trainer.logger) | #102 is merged and the live server is deployed: then 6-L4 lists ExpmgrLogger first |
| 2026-12-15 | The live server runs expmgr from 171cd50 (deploy deferred by the user) | `training_logs/code-expmgr-main` | the user asks for the deploy |
| 2026-12-15 | `ExpmgrWriter` passes `channels` only when not the default, so an undeployed server's package keeps working (#101) | `point_frustums/logging/writers.py` | the live server is deployed with #101 |
| 2026-12-15 | `dataset_id` in the frames repeats the id rule of the ledger's `dataset_identity` (#101; the ledger was being moved) | `point_frustums/logging/frames.py`, `point_frustums/analysis/ledger.py` | #101 and #103 are merged: one shared function |
| 2026-12-15 | The CLI falls back to Lightning's SaveConfigCallback when expmgr is not importable (#102) | `point_frustums/__main__.py` | expmgr is a dependency of point-frustums |
| 2026-12-15 | The analysis tests put `tools/expmgr/python` on `sys.path` (#103) | `test/analysis/conftest.py` | expmgr is installed in the venv (#102's pyproject) |
