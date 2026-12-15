---
type: decision
status: active
date: 2026-12-15
description: a litdata stream is a set of content-addressed chunks with a catalog; copies are compared by hash, with no origin or replica; training selects chunks by part, by fraction or one by one through a generated view index
related: [2026-12-15-media-types-and-canonical-sample.md, 2026-12-16-data-governance-cornerstone.md, ../objects/data/nuscenes-data.md, ../objects/data/sample-format.md]
superseded_by:
---

# Streams are sets of chunks; copies are compared by hash

## Decision

**The unit is the chunk.** Every chunk of a stream gets a catalog entry: its sha256, bytes, items, split, the
nuScenes trainval part it was built from (where known), and the sample tokens and target counts of its items. Train
and val never share a chunk, and a chunk never spans two build runs, so split and part are properties of the chunk.

**A copy is a set of chunks plus the catalog.** Local disk and the bucket are equal kinds of copies: none is the
origin, none is a replica. Two copies agree on a chunk if its hash agrees. A copy may hold any subset, e.g. only val,
only some parts, or a part only in the bucket after the local one was deleted.

**Sync is a set difference by hash**, in either direction and filtered by split and part. It replaces the prefix
checks, the copied `build_state.json` and the `stream_manifest.json` of `stream_sync`; `--splits` (#106) becomes one
filter among others. A build adds the chunks of one part and their catalog entries; "build in progress" is a note of
the copy being built, never copied.

**Training reads a selection.** A selection is a list of chunks, chosen in one of two ways:
- by fraction: a share of the chunks, stratified over parts and splits, with a seed;
- by hand: parts (groups of chunks) or single chunks, picked visually on the Data page.

The data module writes a **view index** for the selection (an `index.json` listing only those chunks, plus the per-item
target counts assembled from the catalog) and passes it to litdata as `StreamingDataset(index_path=...)`; litdata then
reads only those chunks, from local disk or the bucket. Prototype (2026-12-15): a view of 2 of the 157 val chunks in the
R2 bucket yields exactly their 30 of 2347 items. A selection's fingerprint is a hash over its chunk hashes; a run
records it (#100), so "the data changed since this run" is exact.

## Why

The first model (one copy is the origin, the others are prefix replicas) kept a single history per stream and copied
it, so a copy with fewer splits carried a `build_state.json` that claimed data it did not hold, and the local and the
remote prefix rules pointed in opposite directions. The user wants copies to differ freely and to train on parts of
the data: both follow directly from chunks with hashes, and neither needs to know where a chunk was built.

## Rejected

- **Origin and replicas** (one copy owns the build history, the others hold prefixes): rejected by the user; it ties
  every copy to one writer and makes partial copies a special case.
- **A filter inside our dataset class** instead of a view index: litdata already takes `index_path` and restricts to
  its chunks; a filter would reach into litdata's chunk and sampler internals.
- **Item-level selection** for fractions: whole chunks keep reads sequential and the view index small; a fraction is
  rounded to chunks.

## Consequences

- **Part membership of the chunks built so far is not exact.** The trainval metadata does not record which archive
  part a sample is in; assigning scenes to parts in blocks of 85 (scene.json order) puts ~98% of the chunks in parts
  1-5 but ~2% elsewhere (e.g. scene-1100 was in part 1). The existing chunks are therefore tagged with the group
  "1-5", which is exact; per-part tags come with a rebuild, or from the archives' file lists. New builds tag every
  chunk exactly.
- `target_counts.pt` per split (one array in index order) becomes per-chunk data in the catalog, because a view's item
  order differs from the full index.
- A one-time conversion hashes the existing chunks (~64 GB local, ~9 GB in the bucket) and writes the catalogs.
- The Data page shows a matrix part × split × copy; the data jobs (add parts, copy) act on cells of it.

## Reopen when

litdata changes how `index_path` restricts chunks, or a dataset's chunks can hold several splits.
