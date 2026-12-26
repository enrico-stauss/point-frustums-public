# map - how to walk it and keep it true

The map is built from ICM primitives (Interpretable Context Methodology, arXiv:2603.16021; method from the `icm-architect` skill, MIT): **catalogs** (`AGENTS.md`, `CONTEXT.md`, generated `_index.md`) that only route, **shelves** of same-shaped files copied from `_templates/`, and status that lives in each file's frontmatter. The types, fields and naming are in [_meta/schema.md](_meta/schema.md).

## Universes (object and process cards)

| `universe:` | Meaning |
|---|---|
| live | on `main` and in use. Implement and cite against it. |
| leftover | still on `main`, no longer the main path (e.g. the Python `sinkhorn` in `target_assignment.py`). Touch only if in scope. |
| ghost | named but not wired (stub classes, README TODOs). Do not implement against it. |

Code that exists only on an unmerged branch is not carded; its decision or finding record names the branch.

## Maintenance: when you must write to the map

| Event | Write | Shelf contract |
|---|---|---|
| The user chose between options, or confirmed a constraint | a decision | [decisions/CONTEXT.md](decisions/CONTEXT.md) |
| A run, eval, screen, probe or test produced a number someone will cite | a finding | [findings/CONTEXT.md](findings/CONTEXT.md) |
| An open question blocks a choice, or a result is confounded or untested | an uncertainty | [uncertainties/CONTEXT.md](uncertainties/CONTEXT.md) |
| You changed code a card cites | re-verify the card, or set `status: stale` | [objects/CONTEXT.md](objects/CONTEXT.md) |
| You kept something temporary by intent, or a PR merged into `main` | a line in, or a cleanup of, the list | [temporary.md](temporary.md) |

Not worth a record: transient run status (expmgr shows it), anything personal, secrets, machine addresses.

## Lifecycle

- **Uncertainty to finding.** When the test named under "How to resolve" has run, write the finding, then set the uncertainty to `status: resolved` with `resolved_by:` pointing at it. A question that no longer matters becomes `dropped`, with one line saying why. Never delete either.
- **Finding superseded.** A newer result on the same question sets the old one to `superseded` with `superseded_by:`. A finding whose code or config changed enough that its numbers no longer apply becomes `stale`; say what changed.
- **Decision reversed.** Set `superseded` (a new decision replaces it) or `reverted` (back to the earlier state), and link the replacement.
- **Cards.** `verified` needs a date, a commit and `path::Symbol` citations. When the cited code changes, re-verify or set `stale`. A confident wrong date is worse than `stale`.
- **Review.** Uncertainties carry `revisit:`; past that date, ask the user whether the question still stands.
- **Archive, never delete.** A dead record or card moves to `_archive/` only after nothing links to it.

## Check (after every write)

Run from the repo root with Python >= 3.10: `python` below is `/opt/homebrew/bin/uv run --no-project --python 3.14 python` (macOS's system `python3` is too old for `index.py`).

1. `python -I map/_tools/index.py map/decisions map/findings map/uncertainties map/processes map/objects/model map/objects/ops map/objects/data map/objects/tooling` (never edit an `_index.md` by hand).
2. `python -I map/_tools/links.py map` and `python -I map/_tools/cites.py map` print no broken entries and exit 0 (`cites.py` checks that each cited file still holds its symbol).
3. The user sees the diff; map edits follow the same commit rules as code ([AGENTS.md](../AGENTS.md)).
