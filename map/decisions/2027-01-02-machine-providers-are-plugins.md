---
type: decision
status: active
date: 2027-01-02
description: Machines behind hosts are started and stopped by external programs (plugins) with a small JSON protocol; expmgr holds no cloud vendor code and decides everything itself
related: [2026-12-13-expmgr-architecture.md, 2026-12-14-expmgr-framework-agnostic.md, ../objects/tooling/expmgr.md]
superseded_by:
---

# Providers of machines are plugins

## Decision

Approved by the user on 2027-01-02, as A12 beside [the architecture](2026-12-13-expmgr-architecture.md):

- **Executor and provider are separate.** An executor launches and watches a run; a provider switches a machine on and off.
  A cloud VM is a provider under the ssh-host executor; Slurm will be an executor without a provider.
- **A provider is an external program** with a JSON protocol (`status`, `start`, `stop`), installed and activated without a
  build or a restart. The user's own commands go through the same mechanism, so nobody needs a plugin for any function.
- **The server decides, the plugin carries out.** Limits, idle stop and recovery are never the plugin's.
- **A failed or unclear answer is "unknown", never "stopped".**
- **Installed on the server's machine, by its user**, never by a request or a repository's `expmgr.toml`.
- **A billed machine starts unasked only with standing consent**: the restart policy of a run today; later a pool with
  `auto_start` and a limit.

The plugins live in this repository until expmgr has one of its own. Colab stays built in until a second provider has
proven the protocol.

## Why

expmgr should serve other people with their own machines and providers as well as its author. A vendor's code in the server
would need a new build for each provider and its API in the core.

## Rejected

- **Vendor code in the server behind a trait:** a build per provider, and every user carries all of them.
- **Libraries loaded at run time:** Rust has no stable binary interface, and a faulty one takes the server down.
- **Only the address by hand in `~/.ssh/config`:** remains possible (a plain ssh host), but without start, idle stop or recovery.

## Consequences

- The protocol is an interface to code in other repositories: version 1 may gain optional fields; a change of an existing
  one is version 2.
- Fields of a host are shown in the UI and the API; a secret belongs to the provider's own tool.
- With the server offline nothing stops a billed machine, unless a shutdown from inside ends its billing and the plugin
  says so.

## Reopen when

A provider cannot be described by `status`, `start` and `stop` of a machine the user made (creating and deleting machines is
planned for pools), or training one run on several machines comes into scope.
