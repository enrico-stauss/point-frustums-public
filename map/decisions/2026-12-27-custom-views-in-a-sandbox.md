---
type: decision
status: active
date: 2026-12-27
description: A project logs any data as artifacts and ships its own views in .expmgr/views; expmgr stores the bytes unread and runs a view in a sandboxed frame that gets data only by messages
related: [2026-12-15-media-types-and-canonical-sample.md, 2026-12-14-expmgr-framework-agnostic.md, 2026-12-13-expmgr-architecture.md, ../objects/tooling/expmgr.md]
superseded_by:
---

# A project ships its own views, and they run in a sandbox

## Decision

A project can show data expmgr has no type for, without a change or a restart of the server:

- A run logs **artifacts** (`run.log_artifact`): a versioned media type `<project>/<name>@v<n>`, a step, a key, a small
  JSON object and bytes, in a table of the run's store. The server passes the bytes on and never reads them.
- The project commits **views** to `.expmgr/views/<id>/`: a manifest with the media types and one self-contained file,
  read at each request.
- A view runs in an `<iframe sandbox="allow-scripts">` with an origin of its own and no network. It asks the page for
  data through a small read-only message protocol; the page answers only for the experiments it shows and the media
  types the view declares.

The types of expmgr (point cloud, image, ledger) and their views stay as they are, so this changes one point of
[media types](2026-12-15-media-types-and-canonical-sample.md): a project's own viewer no longer waits for a second
project.

## Why

The user asked for custom views now, ahead of a second project. A type in expmgr costs a table, routes and a page per
kind of data and a new server for each change; most kinds matter to one project only.

The sandbox is not there because the project's code is mistrusted (its training runs with all rights of the user). A
view also shows data that a run on another machine wrote, and the UI's origin can start commands on this machine: a
script that gets from such data into the page would own both.

## Rejected

- **Views as modules of the UI's page:** simplest to write, but each runs with the session of the user.
- **Artifacts as files beside the store:** no size limits needed, but a second thing to sync, truncate at a resume, copy
  and delete. The store has all of that.
- **A second port or host name for views:** an origin of its own as well, but one more address to allow, to pair and to
  tunnel.

## Consequences

- An artifact is bounded in size (4 MB, 64 MB per run; `EXPMGR_ARTIFACT_MB`, `EXPMGR_ARTIFACTS_MB`), since a host's whole
  store is copied again and again.
- What a job adds to a run that still trains on a host is lost with the next copy of the store, as rendered frames are.
- The message protocol (`web/viewclient.js`) is an interface to code in other repositories: version 1 may gain methods, a
  change of an existing one is version 2.

## Reopen when

A project needs artifacts larger than a store should hold (then files with a reference in the table), or a view has to
write something back.
