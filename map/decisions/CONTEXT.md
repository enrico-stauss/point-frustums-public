# decisions - what was chosen and why

One job: keep every project choice that a later agent would otherwise re-litigate or silently undo.

## Inputs
- Reference (every run): `../_meta/schema.md`
- Reference (every run): `../_templates/decision.md`
- Working (this run): the conversation or PR where the user made the choice

Do NOT load: the other shelves in full, run logs, the whole `objects/` folder.

## Process
1. Write a decision when the user chooses between options, approves a design, or states a lasting constraint ("mini only until my go"). An agent's own proposal is `proposed` until the user approves it.
2. Search [_index.md](_index.md) first. If an active decision covers the same question, update or supersede it instead of adding a second.
3. Copy the template to `<date>-<slug>.md`; `date` is the day of the choice. Link the findings it rests on.
4. If it replaces another decision, set the old one to `superseded` with `superseded_by:` (or `reverted`).

## Outputs
- `<date>-<slug>.md` -> this folder; `_index.md` regenerated.

## Check
The user reads the record in the diff; `python -I map/_tools/links.py map` passes.
