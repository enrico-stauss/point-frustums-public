---
type: decision
status: active
date: 2026-12-16
description: the chunk catalog is the cornerstone of data governance - a selection of chunk hashes is the dataset version, builds record their provenance and the dataset's terms, runs keep the chunk list, catalogs are kept by hash; access control, item deletion and a lineage UI wait
related: [2026-12-15-streams-as-chunk-sets.md, 2026-12-13-expmgr-architecture.md, 2026-12-15-media-types-and-canonical-sample.md]
superseded_by:
---

# The chunk catalog is the cornerstone of data governance

## Decision

The user decided (2026-12-16) to lay the cornerstone of data governance (versions, lineage, terms of use, deletion)
with the chunk catalog of [streams as chunk sets](2026-12-15-streams-as-chunk-sets.md), as part of its step 3:

- **A selection is the dataset version.** Chunks are content-addressed, so a set of chunk hashes identifies the data
  exactly, as a commit does. A8's "versioning later" ([architecture](2026-12-13-expmgr-architecture.md)) is answered
  by this; no copy of the data is needed for a snapshot per run (2-P3).
- **Builds record their provenance.** A catalog lists its builds (code commit, `build_config.yaml` hash, the source
  archives with their hashes, time); every chunk names its build. The chain checkpoint → run → selection → chunk →
  build → source is then complete.
- **The catalog header carries the dataset's terms** (licence and its key restriction, e.g. nuScenes: CC BY-NC-SA 4.0,
  non-commercial). A run inherits the terms of every dataset it read.
- **Runs keep the chunk list,** not only its fingerprint: the fingerprint tells that the data changed, the list what
  was read.
- **Catalogs are kept by their hash** when they change, so an older run's selection still resolves; a selection whose
  chunks are gone is shown as no longer reproducible.
- **Dataset-neutral fields:** the nuScenes `part` becomes a neutral group label (archive part, segment shard, corpus
  source); per-item `tokens` and `counts` are optional, so streams without them (KITTI ids differ, text corpora have
  billions of items) fit the same catalog.

## Why

Provenance that is not written at build time is lost or costs a rebuild: the archive part of the chunks built before
the catalog could not be recovered (they carry the group "1-5"). Recording it while the chunk is in memory is free.
Terms matter as soon as datasets are mixed: a checkpoint is only as usable as the most restrictive data it saw.

## Rejected

- **An external governance tool** (DVC, lakeFS, DataHub/OpenLineage) as the store: the catalog already holds the
  content addresses; an export can follow if one is ever needed.
- **Access control:** one user; the read-only and read-write bucket keys cover it ([A10](2026-12-13-expmgr-architecture.md)).
- **Item-level deletion workflows and a lineage UI now:** no dataset needs them yet; the data they need is recorded.

## Consequences

- Step 3 of the chunk catalog adds the builds list, the terms, the neutral group label and the optional item fields;
  runs record the chunk list next to the fingerprint (#100's `datasets`).
- Converting a catalog to the new fields marks the existing chunks' build as unknown, since its commit and archives
  were not recorded.
- At LLM scale the item ids of a chunk go to a sidecar file, not into the catalog.

## Reopen when

Several people or organisations share the data (access control, audit), or a deletion request has to be served.
