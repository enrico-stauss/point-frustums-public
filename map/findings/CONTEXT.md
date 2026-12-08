# findings - measured results and their evidence

One job: record results that someone will cite later, with enough provenance to re-run or doubt them.

## Inputs
- Reference (every run): `../_meta/schema.md`
- Reference (every run): `../_templates/finding.md`
- Working (this run): the metrics, logs or script output (expmgr scalars, files under training_logs/)

Do NOT load: whole TensorBoard logs or metrics databases; quote the numbers, cite the path.

## Process
1. Write a finding when a run, eval, screen, probe or test yields a number or a qualitative result that changes what we believe. One question per finding.
2. State the comparison (against the group baseline unless said otherwise), the run ids, the code commit, and the script and output path.
3. Name the caveats: single seed, confounds, subset of val, train vs val.
4. A user's judgment that is not (yet) backed by a metric gets `basis: user-assessment` and says so in the first sentence.
5. If it answers an uncertainty, resolve it there (`resolved_by:` here). If it replaces an older finding, mark that one `superseded`.

## Outputs
- `<date>-<slug>.md` -> this folder; `_index.md` regenerated.

## Check
Every number in the record appears in the cited output or log; `python -I map/_tools/links.py map` passes.
