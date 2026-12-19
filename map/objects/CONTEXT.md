# objects - one card per noun of the code

One job: say what a thing is, why it has its shape, where it lives, and what moves if it changes, citing `main`.

## Inputs
- Reference (every run): `../_meta/schema.md`
- Reference (every run): `../_templates/object.md`
- Working (this run): the source files the card cites

Do NOT load: every card of a cluster; open its `_index.md`, then one card.

## Process
1. Clusters: [model](model/_index.md), [ops](ops/_index.md), [data](data/_index.md), [tooling](tooling/_index.md). Cluster by how an editor asks, not by folder.
2. Cite code as `path::Symbol` (a function, class, struct or key; a later symbol of the same file may stand alone as `Symbol`), never by line number: line numbers move with every edit above them, symbols move only when the code does. Cite only what a name search would not find, or what the card's text needs. If a comment and the code disagree, the code wins and the card says so.
3. `status: verified` only with `verified: <date> @ <commit>` and citations. After changing cited code, re-verify or set `stale`.
4. "If you change this" lists first-order Hits and one tempting Does-not-hit. Mirror real waterfalls in [effects](../effects/CONTEXT.md).
5. Leave out what the code already says: which tests exist (`test/` mirrors the package), the owning file (the `entity:` field), and what a class is composed of. A card holds the why, the invariants, the traps and what a change hits.

## Outputs
- `<cluster>/<slug>.md`; the cluster's `_index.md` regenerated.

## Check
A cold reader can follow one citation per card to the cited symbol on `main`; `python -I map/_tools/links.py map` and `python -I map/_tools/cites.py map` pass.
