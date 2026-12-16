# Temporary by intent

Everything kept on purpose for a while, with the condition that ends it. Code that belongs to an entry carries the
comment `TEMPORARY: see map/temporary.md`. Rule: [code-quality](processes/code-quality.md), all code, rule 3.

When a PR merges into `main`, the agent reads this list and opens a cleanup PR for every entry whose condition is
met; the cleanup removes the entry and its markers.

| Since | What | Where | Remove when |
|---|---|---|---|
| 2026-12-15 | The base config lists only TensorBoard; the launcher appends ExpmgrLogger (6-L4 waits) | `configs/point_frustums.yaml` (trainer.logger) | #102 is merged and the live server is deployed: then 6-L4 lists ExpmgrLogger first |
| 2026-12-15 | The CLI falls back to Lightning's SaveConfigCallback when expmgr is not importable (#102) | `point_frustums/__main__.py` | expmgr is a dependency of point-frustums |
| 2026-12-15 | The analysis tests put `tools/expmgr/python` on `sys.path` (#103) | `test/analysis/conftest.py` | expmgr is installed in the venv (#102's pyproject) |
| 2026-12-15 | expmgr's analysis code of 171cd50 is kept to build max-b2's ledger (its code predates `point_frustums.analysis`) | `training_logs/code-expmgr-legacy-analysis` | max-b2 has its ledger |
| 2026-12-16 | `stream_sync --parts` stays an alias of `--groups` | `point_frustums/utils/stream_sync.py` (`main`) | no script or note of the user calls `stream_sync --parts` (ask once step 3b is merged) |
| 2026-12-16 | The Data page names the project's data jobs (`nuscenes.build`, `data.sync`, `data.remove`) and the build form's labels in its code (A4 leak, one place) | `tools/expmgr/web/js/chunks.js` (`DATA_JOBS`) | the manifest declares which jobs build, sync and remove a dataset (e.g. `[datasets]` keys) and labels their params, after the chunk catalog backend (3a) is merged |
