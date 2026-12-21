---
type: object
cluster: tooling
universe: live
status: verified
description: Experiment manager (Rust server, web UI, CLI, Python logger) in tools/expmgr - lifecycle, executor and adapter, jobs and locks, run stores
verified: 2026-12-14 @ 4c7b44b
entity: tools/expmgr/README.md
---

# expmgr

The experiment manager: one git worktree and branch per experiment, a queue that runs one training at a time, detached jobs, a SQLite store per run, and a web UI for charts, point clouds, ledgers and duels. It is the live way to run experiments.

**Read first:** `tools/expmgr/docs/architecture.md` (layers, state chart, restart story, events, jobs, growth path, and in §8 where each concern lives in the code) and `tools/expmgr/README.md` (manifest, adapter, jobs, Data page, workflow, CLI, HTTP API). This card keeps only what those do not say: the reasons, the invariants, the traps, and what a change hits.

## Why this shape

- **Exact and mergeable experiments.** An experiment must record exactly the code and config that ran, never share the GPU by accident, and stay mergeable: a worktree per experiment, a snapshot commit at start, everything it adds under its own `experiments/<group>/<name>/`, and a single queue.
- **Restarts are normal.** The server restarts often while trainings run for days. Trainings and jobs run detached; every multi-step change writes its intent to the DB before the side effect, and `recover` finishes or undoes it at startup ([code-quality](../../processes/code-quality.md), expmgr rules 1-2). One monitoring path: the tick polls every active training, whoever launched it.
- **Placement is a launch property.** The `Executor` trait is the only way processes are started, polled, signalled and adopted, and checkpoints listed and fetched; the server holds a registry of executors and takes each run's and job's by the id stored with it (`experiments.executor`: `local` or a host alias, set by `start --on`; `jobs.executor`: `local` only today). Handles are opaque (`{executor, started, ...id}`; only their executor reads the id), so any executor's processes are re-adopted after a restart. Remote executors come behind the same trait ([architecture decision](../../decisions/2026-12-13-expmgr-architecture.md)).
- **Framework-agnostic core.** What a training is (argv, config resolver, output keys, checkpoint entries, resume, stop signal) lives in the `[adapter]` of `expmgr.toml`; the core names no dataset, model or framework ([decision](../../decisions/2026-12-14-expmgr-framework-agnostic.md)).
- **One file per run, one writer.** Each run writes its own `metrics.db`, so runs stay portable and the server stays out of the training loop; only global rank 0 writes (no lock contention, no double records under DDP); the server only reads.
- **Jobs cannot corrupt a training.** Jobs declare the Locations they read and write (`/path`, `s3://…`, `ssh://alias/path`), so expmgr enforces who may write what without knowing any dataset.

## Conventions

- Ids `<group>/<name>`; branch `exp/<group>/<name>`; `training_logs/experiments/<group>/<name>/{code,run}`; config at `experiments/<group>/<name>/config.yaml` inside the worktree; one baseline per group.
- Port 8770; state in `training_logs/expmgr/` (central DB, extension cache, imported legacy runs). Agents use the CLI with JSON output.
- Statuses: `creating, draft, queued, preparing, running, stopping, finished, failed, stopped, interrupted, error`, and `imported` for read-only TensorBoard rows. Editable: draft, queued, error; active: preparing, running, stopping.
- Every status change of an experiment or job, and the queue's hold, is a row of `events` (SQLite triggers); agents wait on `expmgr watch --until KINDS` through a watcher subagent ([agents in the loop](../../decisions/2026-12-14-expmgr-agents-in-the-loop.md)).

## Invariants and traps

- **Tick order:** finalize gone trainings, escalate stops by age, then start the queue head only if nothing is active, the queue is not on hold, no outside training runs and no job writes what it reads.
- **`finalize` takes the strongest evidence:** the run's own record, then the exit code, then absence.
- **Resume** refuses when the worktree differs from the run's snapshot; **Restart** keeps the old run as `run.<status>-<time>`; interrupted trainings found at startup hold the queue until the user resumes or releases them.
- **Run files come home:** `metrics.db`, `run.log` and a job's progress, result and log are read from the local run (or jobs) directory for every executor; the executor's `sync` keeps that mirror current (local: nothing to do). Checkpoints are listed through the executor and cached per run: the tick lists a live run's after its sync (and once more when it ended), a read takes a fresh listing as it is (an ended run's for 60 s; resume, restart and delete forget it) and else lists on demand but waits at most 5 s and else shows the cached entries with their age (`checkpoints_listed_at`), and actions (resume, a checkpoint job) list afresh. A checkpoint job gets its entry through `fetch` (an entry of the adapter's rule, a file or a directory, never by suffix; a path with `..` or a root is refused first). The tick polls and syncs runs and jobs concurrently; an ended run whose final sync fails is not finalized on stale files: it stays as "finishing: final sync failed" (first failure kept in the scheduler state, so it survives a restart) until a sync succeeds or 10 min passed, then it is finalized with what is there and its error says so. Each job has its own directory `<state>/jobs/<id>/`. Disk use (`storage`) counts the local directory only.
- **An executor id the server lacks** is never taken for `local`: its trainings stay as they are, shown unreachable with the reason in `error`; a launch or a job start on it fails with that reason.
- **Restart policy** (`options.restart_policy`): only `none` (a lost run is interrupted, resumed by hand); other values are refused.
- **Local handles** are pid + boot id + start time; a pid of another boot is never alive (boot ids compared with a tolerance). The waiter shell starts the process in its own group and writes `<log>.pid` and, atomically, `<log>.exit`.
- **Windows** (`executor/local/windows.rs`, `procs/windows.rs`): the waiter is the expmgr binary (`__wait`), with a hidden console of its own, in a job object named after its pid; it writes the same `.waiter`, `.pid`, `.exit` files, so adoption and polling are common. Signals are the platform-neutral `executor::Signal`: INT/TERM/HUP become a console break (`__break` helper attaches to the waiter's console; Python: `SIGBREAK`, made a KeyboardInterrupt by `expmgr.interrupt_on_break`), KILL ends the job (exit code lost, as on Unix). Windows reuses pids within seconds: a pid counts as alive only if its process was created by the handle's start time (`procs::windows::started_by`). Paths go through `files::canonicalize` (no `\\?\` prefix). Unix behaviour is unchanged.
- **Relative data paths:** the config keys in `[adapter].path_keys` (point-frustums: `streaming_data_root`, `data_root`, `streaming_cache_dir`) are resolved against the repository root when an experiment is created or a config is taken over, since trainings run in a worktree; experiments created before this keep the paths they stored.
- **Adapter leaks still outside the adapter:** `procs/mod.rs` (`is_training`) recognises outside trainings by `expmgr.launch` / `--print_config`; the TensorBoard import reads `lightning_logs`; `configdocs` reads LightningCLI configs.
- **Hosts and transport:** a host is only its `~/.ssh/config` alias plus a workdir (`hosts` table, `expmgr host`); keys, users and ports never reach expmgr (A10). `ssh.rs` is a transport (an argv there, its output), not an executor: `Ssh` sends one fully quoted shell line with `BatchMode` and `ConnectTimeout=30` and a shared connection on unix (sockets in `$XDG_RUNTIME_DIR/expmgr-ssh/` or `/tmp/expmgr-<uid>/`, 0700 and checked: `<state>/ssh/%C` would pass macOS' 104-byte socket path limit; none on Windows, whose OpenSSH has no ControlMaster; rsync's `-e` and `GIT_SSH_COMMAND` carry the same options, and one master per host is opened under a lock first, since a Colab runtime refuses a second connection with 429; when the master cannot be opened, one connect without sharing tells why, since ssh drops a ProxyCommand's stderr under ControlPersist), `Local` runs the same line with `sh -c` in a temp dir so remote paths are tested without sshd. An alias never starts with `-` (it is ssh's destination argument) and is never `local` (the local executor's id). `host check` is one round trip.
- **ssh-host executor** (`executor/ssh_host/`): one per row of the hosts table, registered under its alias and made again whenever the row changes (add, set, check); a host with queued or running trainings cannot be removed. `LaunchSpec` keeps the server's paths; the executor maps the run directory, the worktree, the repository (→ the worktree, whose links point to `<workdir>/shared/`), the interpreter and the Python package to the host's in argv, env and the experiment's config, longest prefix first at path boundaries. Prepare is idempotent per step (push, worktree, links, venv per `uv.lock` blob, Python major.minor of the server's interpreter and `[train] uv_groups`, build cached per key, arch, lock and Python, run dir; a fresh run moves the host's old run aside). A handle is `{alias, pid, boot_id, run_dir}` on the host; its state comes from one `remote.py status` per host per tick (shared by the polls of that tick): exit code → gone with it, no or another launch record or a new boot → lost, a failed call → unreachable since its first failure (the run stays running; the host is asked again after 15 s, doubling up to 5 min, `ssh_host/backoff.rs`, and `SshHost::host` refuses every call in between). `sync` appends `run.log` by byte offset and copies a snapshot of `metrics.db` via `run/.remote/` with a rename. The server never builds the extension for a run elsewhere (`Executor::runs_here`); the host's GPU count becomes the adapter's hardware overlay (`Executor::placement`). Every command goes through `SshHost::host`, the one place for a check before connecting (P9's Colab session guard). `Settings::hosts_local_root` reaches every host through `Local` (tests, rehearsals).
- **Job contract:** `EXPMGR_PROGRESS`, `EXPMGR_RESULT`, `out` / `out.partial`, SIGTERM stops at a safe point, SIGKILL of the group after `kill_after_s`. A job holds its slot until its process is gone; locks L1-L4 and the disk check are listed at the top of `locks.rs`; a held job waits, an impossible one fails; an optional `check` (dry run) runs before the start.
- **Project side:** point-frustums' base config lists `ExpmgrLogger` as its only logger; `launch.py` appends the logger and `ExpmgrCallback` if absent, redirects outputs into `EXPMGR_RUN_DIR`, applies `EXPMGR_RESUME` and saves config.yaml through `SaveConfigToLoggerDir` (also used by `point_frustums/__main__.py`). expmgr extracts no frames: the project pushes them through the logger (`LogFrames`, [logging](logging.md)). `EXPMGR_VAL_SAMPLES` / `EXPMGR_TRAIN_PC_EVERY` / `EXPMGR_MAX_POINTS` are deprecated and ignored.
- **Render and ledger are project jobs:** `point_frustums/analysis/` declared as `[[jobs]]` with `produces = "frames/v1"` / `"ledger/v1"`; the routes start them by that type. Camera images come through `[[file_roots]]`.
- **Point cloud frames** are dataset-neutral: a byte per named channel (meta `channels`, default `["intensity"]`), an optional annotated `region` (outside is dimmed and hatched), and the `dataset` id.
- **Run data record:** at train start the callback writes meta `datasets` (id, stream, uri, split fingerprints, weight, and per cataloged split the chunks read as `[[name, sha256], ...]`) from the local litdata streams named in the config's `data` block; a cataloged split's fingerprint is its chunk-hash fingerprint, else the sha1 of its `index.json`; a selection names its chunks by `selected_chunks()`. A resume keeps the first record and logs `datasets_changed`.
- **Cost record (A11):** at fit start the callback writes meta `executor` = `{name, accelerator, gpus, gpu_name}` (`name` from `EXPMGR_EXECUTOR`, which the server sets at launch), on a host also `host_alias`, `driver`, `cuda` (its last check) and, on CUDA, `torch_cuda`; the experiment page shows the run meta.
- **The Data page** names the project's data jobs in one place (`DATA_JOBS`, temporary, see [temporary](../../temporary.md)); its layout is in the README section "Datasets".

Citations: `tools/expmgr/src/app/queue.rs::tick`, `tools/expmgr/src/app/lifecycle.rs::recover`, `finalize`, `resume`, `restart`, `tools/expmgr/src/app/rebase.rs::recover_rebases`, `tools/expmgr/src/settings.rs::lock_state`, `tools/expmgr/src/executor/mod.rs::Executor`, `Executors`, `Handle`, `RunState`, `tools/expmgr/src/app/runs.rs::poll`, `final_sync`, `tools/expmgr/src/app/ckpts.rs::listing`, `checkpoints`, `fetch_checkpoint`, `tools/expmgr/src/executor/local/mod.rs::same_boot`, `adopt`, `tools/expmgr/src/executor/local/windows.rs::wait_main`, `tools/expmgr/src/executor/mod.rs::Signal`, `tools/expmgr/src/adapter.rs::Adapter`, `tools/expmgr/src/ssh.rs::Transport`, `tools/expmgr/src/executor/ssh_host/mod.rs::SshHost`, `state_of`, `tools/expmgr/src/executor/ssh_host/prepare.rs::Mapper`, `prepare_steps`, `tools/expmgr/src/app/hosts.rs::remove_host`, `place`, `tools/expmgr/src/hosts.rs::probe`, `tools/expmgr/src/jobs/runner.rs::jobs_tick`, `start_job`, `finish_job`, `tools/expmgr/src/locks.rs::queue_gate`, `tools/expmgr/python/expmgr/store.py::SCHEMA_VERSION`, `MetricsStore`, `tools/expmgr/python/expmgr/lightning.py::ExpmgrCallback`

## Connected to

- **joins:** [configs](../data/configs.md) (validation with `--print_config`, config diff vs baseline), [training-logs](training-logs.md) (worktrees, imported runs), [point-frustums-runtime](../model/point-frustums-runtime.md) (logged tag names, checkpoints for ledgers and renders), [nuscenes-data](../data/nuscenes-data.md) (the stream directory and its `dataset.json`, the data jobs), [logging](logging.md) (frames).
- **looks-like-but-is-not:** the older status dashboard `training_logs/dashboard/` (port 8765, gitignored), which expmgr supersedes.

## If you change this

- **Rules:** [code-quality](../../processes/code-quality.md), section expmgr.
- **Hits:**
  - the lifecycle, scheduler or recovery: every running and queued experiment; a new window between two writes needs a test that restarts the server inside it;
  - the executor or adapter: adoption of every training and job after a restart (on both the Unix and the Windows waiter), every training's command line, config resolution, which checkpoint a resume takes, the stop signal (point-frustums uses the LightningCLI defaults), and the ssh-host executor (its path mapping, `remote.py`'s answers);
  - jobs and locks: the queue gate (L4), every job kind in `expmgr.toml`; a job that writes what a running training reads must declare it in `writes`;
  - the store schema: every chart and the progress and ETA of running trainings; old runs if the schema changes incompatibly (bump `SCHEMA_VERSION`);
  - a renamed status or event: waiting watchers stop silently;
  - renders and ledgers run `point_frustums.analysis` from the experiment's own code: a worktree that predates it fails with ModuleNotFoundError in the job log; imported legacy runs need their `training_logs/code-*` worktrees.
- **Does not hit:** training numerics (expmgr adds a logger and a callback; neither reads the model or the batch).

## Surfaces

| Surface | Role |
|---|---|
| user (browser, phone) | runs and compares experiments, the Data page |
| agents | the `expmgr` CLI (`new`, `config-diff`, `rebase`, `validate`, `start`, `scalars`, `log`, `watch`); README "For agents" |

## See

- Decisions: [expmgr for all experiments](../../decisions/2026-12-05-experiments-through-expmgr.md), [architecture](../../decisions/2026-12-13-expmgr-architecture.md), [framework-agnostic](../../decisions/2026-12-14-expmgr-framework-agnostic.md), [remote checkpoints](../../decisions/2026-12-14-expmgr-remote-checkpoints-come-home.md), [media types](../../decisions/2026-12-15-media-types-and-canonical-sample.md)
