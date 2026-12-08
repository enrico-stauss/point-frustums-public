# uncertainties - open questions and how to close them

One job: keep what we do not know visible, so nobody builds on a guess or re-asks a question that already has a test planned.

## Inputs
- Reference (every run): `../_meta/schema.md`
- Reference (every run): `../_templates/uncertainty.md`

Do NOT load: the full findings shelf; follow the links in the record.

## Process
1. Write an uncertainty when a result is confounded, a hint comes from a smoke test, a code path is untested, or a question to the user is still unanswered.
2. Under "How to resolve", name a concrete test and what each outcome would mean. Set `revisit:` (default: four weeks after `date`).
3. When the test has run: write the finding, set this to `resolved` with `resolved_by:`, and add one line under "Resolution". When it no longer matters: `dropped`, with one line why.
4. Before proposing an experiment, read [_index.md](_index.md) and say which open uncertainty it addresses.

## Outputs
- `<date>-<slug>.md` -> this folder; `_index.md` regenerated.

## Check
Each open record names a test; none is past `revisit:` without the user having been asked; links resolve.
