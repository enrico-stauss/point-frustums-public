---
type: finding
status: current
basis: measured
date: {YYYY-MM-DD}
description: {one line: the result, with its key number}
related: []
superseded_by:
---

# {The result, as a sentence}

## Result

{Numbers, with units and the comparison they are against.}

## How it was measured

- Runs: {expmgr ids or `training_logs/<run>`; checkpoint}
- Code: {branch @ commit}
- Script and output: `{training_logs/... path}`

## Caveats

{Single seed? Confounded? Subset of val? Say so.}

## Implies

{What it changes for decisions or the next experiment; link the uncertainty it resolves or opens.}
