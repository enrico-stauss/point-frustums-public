# expmgr architecture

How expmgr is built, what it promises, and where it is meant to grow. For using it, see the
[README](../README.md); for the rules a change must follow, the agent map's
[code-quality](../../../map/processes/code-quality.md) card. The diagrams are Mermaid (text in this file), so they
change in the same commit as the code.

## 1. The idea in one paragraph

An experiment is **code at a commit + one config**. expmgr gives every experiment its own git branch and worktree,
queues trainings, starts them detached, watches them, survives its own restarts, and records metrics in one SQLite
file per run. The server is a **control plane**: it never imports project code and never sits in the training loop.
The same experiment is meant to move from the laptop to a rented GPU VM (and later a cluster) by changing only
**where** it runs, never **what** it is.

## 2. Layers

```mermaid
flowchart TB
    subgraph clients["Clients"]
        web["Web UI (phone first)"]
        cli["CLI: expmgr …"]
        agents["Agents (CLI + JSON)"]
    end
    subgraph server["Control plane: expmgr server (Rust)"]
        api["HTTP JSON API, the only way in<br/>src/api/"]
        app["Experiments, queue, lifecycle, rebase<br/>src/app/"]
        jobs["Detached jobs, slots, locks, disk check<br/>src/jobs/, src/locks.rs"]
        db[("Central DB (SQLite)<br/>src/db.rs")]
        manifest["Project manifest<br/>expmgr.toml, src/manifest.rs"]
    end
    subgraph seams["Seams"]
        exec["Executor: where a process runs<br/>src/executor/ (local today)"]
        adapter["Framework adapter: what a training is<br/>src/adapter.rs, [adapter] in expmgr.toml"]
    end
    subgraph data["Data plane: the training process"]
        code["Project code at the snapshot commit"]
        py["expmgr Python package: store writer,<br/>logger and callback, launcher"]
        store[("metrics.db per run")]
    end
    web & cli & agents --> api
    api --> app & jobs
    app & jobs --> db
    app --> manifest
    app & jobs --> exec
    app --> adapter
    exec --> code
    code --> py --> store
    app -. reads .-> store
```

What sits where:

| Layer | Owns | Never does |
|---|---|---|
| Clients | display, input | hold state the server lacks (the UI is a client like the CLI) |
| Control plane | experiments, queue, jobs, locks, the central DB, recovery | import project code, touch weights or gradients |
| Executor | starting, polling (run and member states, `Pending` for a queue of its own), signalling and adopting processes; preparing a place to run, syncing a run's files into its local directory, listing and fetching checkpoints. Picked per run by the id stored with it; its handles are opaque to the core | decide what to run or when |
| Provider | the state, start and stop of a machine behind a host: an external program (plugin) or the user's commands | decide when a machine starts or stops |
| Adapter | the training's command line, config resolution, checkpoint entries, resume argument, stop signal | scheduling |
| Data plane | training, writing its own `metrics.db` (one writer: global rank 0) | talk to the server (the server reads the file) |

## 3. An experiment's life

```mermaid
stateDiagram-v2
    [*] --> creating: new / fork
    creating --> draft: worktree, branch, config
    creating --> error: creation failed
    error --> queued: start after the config is fixed
    draft --> queued: start (after validation, if the adapter has one)
    queued --> draft: unqueue, or config edited
    queued --> preparing: first in the queue with a free slot where it is placed, no lock, no outside training if local
    preparing --> running: snapshot commit, process spawned
    preparing --> queued: restart found no process
    preparing --> stopped: stop (its running step is ended, nothing is spawned)
    preparing --> failed: launch error
    running --> stopping: stop
    stopping --> stopped: ended after the stop
    running --> finished: ended, exit 0, run recorded finished
    running --> failed: ended with an error
    running --> interrupted: vanished (crash, reboot, killed)
    interrupted --> queued: resume (newest checkpoint, same code)
    failed --> queued: resume
    stopped --> queued: resume
    interrupted --> draft: restart (old run kept aside)
    failed --> draft: restart
    stopped --> draft: restart
```

- **Status from the strongest evidence**: the run's own record, then the exit code, then absence
  (`finalize` in `src/app/lifecycle.rs`).
- **Resume runs the code the run ran with**: if the worktree changed since the snapshot, resume refuses and points to
  Restart or Fork.
- **Imported TensorBoard runs** are read-only rows (`kind = imported`); they have no life cycle.

## 4. Surviving a restart

The server restarts often (rebuilds, reboots). Trainings and jobs run detached (own process group, a waiter shell
writes the exit code), so they outlive it. Every multi-step change writes its intent to the DB before the side
effect, and startup (`recover`) finishes or undoes it:

| Window | Intent recorded | At startup |
|---|---|---|
| launch: spawned, handle not stored | status `preparing`, `queued_at`, the `adapter` it runs by | adopt the process by its log's waiter file, else back to `queued`, without the `adapter` unless it is to resume a run |
| stop: SIGINT sent, escalation pending | `stop_requested_at` | the tick sends SIGTERM / SIGKILL by the request's age |
| stop of a preparation | `stop_requested` | `stopped`, unless its training was spawned (adopted, then stopped); a step in flight ended with the server (`remote.py step`) |
| job start: started, handle not stored | job `started` | adopt by the log, else fail the job |
| rebase: git steps half done | old and new base | abort the rebase, turn the temporary commit back into changes |
| creation from submitted or fetched code: `refs/expmgr/<id>` stored, no worktree yet | the experiment, `creating`, before the ref | `error`; its deletion removes ref and branch, and the row last |
| upload of code: half received or checked | its place, `<state>/uploads/` | emptied; the repository has no ref to it |
| deletion of a group: some experiments gone | `delete_group:<group>`: the confirmed experiments, how far it is | go on with the next one under the same job; one that changed since stays |
| training ended while down | the waiter's `.exit` file | finalize with it; vanished ones hold the queue until the user decides |

One server per state directory (`server.lock`); a second refuses to start.

## 5. Events: agents in the loop

Every status change of an experiment or a job, and the queue held or released, is an **event** in the central DB,
written by SQLite triggers (`src/db.rs`), so no code path that changes a status can forget one. `GET /api/events`
serves them with a cursor (`after`) and long polling (`wait`); `expmgr watch --until experiment.failed,...` blocks
until the first matching event and exits with it. An agent session starts a watcher subagent with a short brief that
waits on `watch` in the background and reports only what is significant, so the expensive session wakes rarely.

```mermaid
flowchart LR
    change["status change<br/>(any code path)"] -- trigger --> events[("events<br/>central DB")]
    events --> feed["GET /api/events<br/>cursor + long poll"]
    feed --> watch["expmgr watch --until …"]
    watch --> watcher["watcher subagent<br/>(short brief)"]
    watcher -- significant only --> session["agent session"]
    events -. planned .-> rule["event rule in expmgr.toml<br/>→ headless agent job"]
```

Anticipated, not built: an event rule in `expmgr.toml` that starts a headless agent as a job (its own slot, read-only
tools plus the CLI, a budget per event, a report in the run directory), for reactions while no session is open.

## 6. Jobs and locks

Jobs (builds, dataset syncs, renders, ledgers) are commands of the manifest's `[[jobs]]` or built in. They run
detached like trainings, in **slots** (`data`, `analysis`, `meta`, …), and declare the **Locations** they read and
write (`/path`, `s3://…`, `ssh://alias/path`). A job waits while it would write what a training or another job uses;
a queued training waits while a job writes what it reads; a job without the disk space it needs fails at once.

## 7. Growth path

```mermaid
flowchart LR
    laptop["Laptop<br/>tiny model, config search"] --> vm["One VM, N GPUs<br/>scale the winner"]
    vm --> nodes["Several VMs<br/>multi-node"]
    nodes --> slurm["Cluster scheduler<br/>(Slurm)"]
```

Each step adds an **executor** (local → ssh-host → host-group → slurm) behind the same interface; the experiment
itself does not change. Hardware (devices, strategy, nodes) is a launch overlay, not part of the experiment's config.

Data expmgr has no type for is an **artifact**, bytes the server stores and never reads. A project shows it with a view
of its own (`.expmgr/views/`), which runs in a sandboxed frame: it has neither the UI's origin nor the network and asks the
page for artifacts by messages.

Decided ahead, not built yet:

- **Framework-agnostic.** Built (package 7): `kind = "lightning-cli"` (default) or `"argv"`; checkpoints are
  adapter-defined entries (a file or a directory, with a completeness marker and a step), and a training reports itself
  through one contract, `expmgr.run` (status, schedule, scalars, resume, stop), which imports no framework and which the
  Lightning launcher and callback and the Hugging Face callback use too. A config is YAML, JSON or TOML by its extension,
  which an experiment takes over from the base config; a run may log its effective one. `expmgr init` writes a project per
  framework from `templates/`, whose scripts CI trains with the real libraries. A test takes a numpy loop and a Lightning training through one scenario, and
  another refuses framework and dataset names in the server and the UI. A run is read by the adapter stored at its start, not by
  today's manifest (`App::adapter_of`). Declared, not used yet: the multi-process environment (members). A JAX setup
  (Flax/Optax, Orbax, `jax.distributed`) must stay connectable by an adapter alone.
- **Remote checkpoints come home.** A remote run mirrors into the same local `run/` directory; checkpoints are pulled
  by a per-experiment policy (none, at the end, or each new one during training) or by a button per checkpoint.
- **Fault tolerance in levels**: manual resume today; elastic restarts as a restart policy next; uninterrupted
  training is the framework's job, supervised by expmgr.
- **Providers are plugins**: a machine is switched on and off by an external program with a JSON protocol, installed without a
  build; expmgr holds no cloud vendor code and decides every start and stop ([decision](../../../map/decisions/2027-01-02-machine-providers-are-plugins.md)).
- **Cost is a record**: executor, GPU type and count, start and end per run; budgets later.
- **Agents react without a session**: an event rule starts a headless agent job (section 5).
- **Outbound only, no secrets**: the server connects to hosts, never the reverse; only names of credentials pass
  through it.

The decision record is [expmgr architecture](../../../map/decisions/2026-12-13-expmgr-architecture.md) in the agent
map.

## 8. Where to read the code

| Concern | Start at |
|---|---|
| HTTP routes | `src/api/mod.rs` (the README's HTTP API table lists each, checked by a test) |
| Creation, config, validation | `src/app/create.rs`; config formats `src/configformat.rs`, the config that is shown and compared `src/app/configs.rs` |
| A new project | `src/cli/init.rs`, `templates/` |
| Code from another machine | the client: `src/cli/login.rs`, `src/cli/submit.rs`; the server: `src/api/submit.rs`, `src/app/submit.rs` (checks, fetch) |
| Users: their names, the guard for another user's experiment | `src/users.rs` (every guarded change asks `Actor::may` under its own lock); who a request is: `src/api/access.rs` |
| Queue and scheduler tick | `src/app/queue.rs`; whose turn it is among several users: `src/app/fair.rs` |
| Launch, finalize, stop, resume, restart, recover | `src/app/lifecycle.rs` |
| The preparation of a launch, and its Stop | `src/app/preparation.rs` |
| Rebase onto a newer base | `src/app/rebase.rs` |
| Executor seam and the local executor | `src/executor/mod.rs` (incl. `Signal`), `src/executor/local/` (`unix.rs`, `windows.rs`); a run through its executor: `src/app/runs.rs` |
| Machines behind hosts and their plugins | `src/executor/ssh_host/machine.rs`, `src/plugins.rs`, `src/app/machines.rs` |
| Framework adapter | `src/adapter.rs` |
| Jobs, locks, datasets | `src/jobs/mod.rs` (specs, checks, submit), `src/jobs/runner.rs` (runner), `src/locks.rs`, `src/datasets.rs` |
| Central DB and migrations | `src/db.rs`; its version and backups `src/db/version.rs` |
| Event feed | triggers in `src/db.rs` (`SCHEMA`), `src/api/events.rs`, `watch` in `src/cli.rs` |
| Run stores (reader) | `src/metrics.rs`, key metrics and the comparison with the baseline: `src/summary.rs`, the charts' time axis: `src/elapsed.rs`, the project's chart descriptions: `src/charts.rs`; writer `python/expmgr/store.py` |
| Artifacts and a project's own views | writer `python/expmgr/artifacts.py`, reader `src/artifacts.rs`; the views and their sandbox: `src/views.rs`; the messages between a view and the page: `web/js/views.js`, `web/viewclient.js`; how to write one: `view-spec/SKILL.md` |
| Training side | `python/expmgr/record.py` (`expmgr.run`, the record of any training); the Lightning bridge to it: `python/expmgr/launch.py`, `python/expmgr/lightning.py`; Hugging Face: `python/expmgr/huggingface.py` |
| Web UI | `web/js/` (one module per page) |
