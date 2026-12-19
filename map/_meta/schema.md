# Schema - the closed set of map files

When practice and this file disagree, reconcile them the same day.

## Types

| `type:` | Lives at | Template | Statuses |
|---|---|---|---|
| object | `objects/<cluster>/<slug>.md` | [object.md](../_templates/object.md) | stub, verified, stale |
| process | `processes/<slug>.md` | [process.md](../_templates/process.md) | stub, verified, stale |
| decision | `decisions/<date>-<slug>.md` | [decision.md](../_templates/decision.md) | proposed, active, superseded, reverted |
| finding | `findings/<date>-<slug>.md` | [finding.md](../_templates/finding.md) | current, superseded, stale |
| uncertainty | `uncertainties/<date>-<slug>.md` | [uncertainty.md](../_templates/uncertainty.md) | open, resolved, dropped |

Clusters of `objects/`: `model`, `ops`, `data`, `tooling`. Add a cluster only when a fourth card would not fit any of them.

## Frontmatter

- All: `type`, `status`, `description` (one line; it builds the `_index.md`).
- object / process: `universe` (live, leftover, ghost), `verified` (`<date> @ <commit>`), `entity` (owning file).
- decision / finding / uncertainty: `date` (when it was decided, measured or raised; not when it was written down), `related` (list of paths relative to the file).
- finding: `basis` (measured | user-assessment | inference). A user's judgment is a finding only with `basis: user-assessment`.
- Link fields set by the lifecycle: `superseded_by`, `resolved_by`, and `revisit` (a date) on uncertainties.

## Naming

- Slugs are kebab-case. Records start with the ISO date: `2026-12-02-tfe-no-gain-over-max.md`; the file name is the record's id.
- Runs are named by their expmgr id `<group>/<name>` (e.g. `cmp/cmp-mean`) or their legacy `training_logs/<name>` directory.
- Paths to code are repo-relative in backticks (`point_frustums/ops/nms.py::nms_3d`). Paths into `training_logs/` are machine-local evidence: backticks, never markdown links.
- No personal details, credentials, host addresses or private links in any map file.
- Quote a `description:` that contains ` #`: `index.py` strips YAML comments.
