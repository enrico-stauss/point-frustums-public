# map - the agent map of point-frustums

A System map (ICM) of this repo plus three record shelves: what the code is, what a change hits, and what was decided, found, and is still open. The code is the source of truth; cards cite it and never restate it.

## Where things live

| Folder | What it holds |
|---|---|
| [objects/](objects/CONTEXT.md) | one card per noun, in clusters: `model/`, `ops/`, `data/`, `tooling/` |
| [processes/](processes/_index.md) | the verbs that actually run: a training step, an experiment, test and build |
| [effects/](effects/CONTEXT.md) | change impact: "changing X, open these cards" |
| [decisions/](decisions/CONTEXT.md) | what was chosen, why, and what would reopen it |
| [findings/](findings/CONTEXT.md) | measured results with the run, code and script that produced them |
| [uncertainties/](uncertainties/CONTEXT.md) | open questions, and the test that would close each one |
| `_shared/` | factory: [upstream agent docs](_shared/upstream-agent-docs.md) (PyTorch) |
| `_meta/`, `_templates/`, `_tools/` | [schema](_meta/schema.md), blank records and cards, `index.py` and `links.py` |

## Names that collide

- **TFE** = transformer frustum encoder = `TransformerFrustumEncoder`, used inside `FrustumEncoder` when `transformer_frustum_encoder` is set. "PointNet-like encoder" = `FrustumEncoder` without it.
- **cmp-max, cmp-mean, cmp-tfe, ...** = experiments of the `cmp` group (the encoder comparison series); `cmp-max` is its baseline. "Muon run" = `cmp-max-muon`.
- **OT** = optimal transport target assignment (`TargetAssignment.strategy: optimal_transport`); "dynamic k" = the supply per target.
- **l0..l3** = FPN levels (featuremap strides 1/2/4/8 in the cmp series).
- **Ledger / duel** = expmgr's per-object evaluation database and the UI that compares two runs object by object.
- **main** = branch `main`; much live work sits on unmerged branches (see [training-logs](objects/tooling/training-logs.md)).

## Read order

This file, then [CONTEXT.md](CONTEXT.md) only if you will write to the map, then one `_index.md`, then one card or record. Never load a whole shelf.
