# expmgr — experiment manager

A small server (Rust) with a web UI, an HTTP API and a CLI to create, schedule, run, monitor and compare training
experiments of this repository, plus a Python side that logs into SQLite.
How it is built and where it is meant to grow: [docs/architecture.md](docs/architecture.md).

- **Experiments are worktrees, in groups.** An experiment `<group>/<name>` gets a fresh git worktree and branch
  `exp/<group>/<name>` (`training_logs/experiments/<group>/<name>/{code,run}`) and one complete config file at
  `experiments/<group>/<name>/config.yaml` (or `.json`, `.toml`, as the project's base config; here `config.yaml` stands
  for all three) inside its worktree: everything an experiment adds to its branch lives under
  its own path, so experiment branches merge without conflicts. Code and config can be changed until the experiment is
  started; at start, everything in the worktree (tracked changes and new files that git does not ignore) is committed
  onto its branch, so the branch records exactly what ran.
- **Each group has a baseline** (one experiment, set on its page). The history shows the group's runs with their
  metric differences to it, taken at the last epoch both runs have a value for (`@ep`; of several values in an epoch
  the last one counts; at the last common step, `@step`, if one of them trains without epochs), and the config viewer
  compares with it by default.
- **Nothing runs until Start.** Start checks the config (LightningCLI: `--print_config`) and appends the experiment
  to the queue; the queue can be reordered (drag, also on touch screens). One training runs at a time on this
  machine, and on each host as many as it has slots (see Trainings on a host).
- **Trainings outside of expmgr hold back the trainings placed on this machine** (the command lines of `[external]`
  in `expmgr.toml`, here any `point_frustums fit` process), so that two trainings never share the GPU by accident;
  trainings placed on hosts go on. An experiment can be marked to ignore them (Overview → Options), e.g. a small CPU
  debug run.
- **Trainings are detached** from the server: restarting or killing the server never affects a running training; the
  server re-adopts it by pid at the next start. A waiter shell writes the exit code to `run/run.log.exit`, so it is
  known even if the training ended while no server ran. Trainings start, are polled and signalled through an executor
  (`src/executor/`; this machine: `local`), stored as `executor`/`executor_state` of the experiment.
- **Metrics in SQLite.** `expmgr.lightning.ExpmgrLogger` (scalars, hyperparameters, and a media API `log_image` /
  `log_pointcloud`) and `ExpmgrCallback` (progress heartbeats for an exact ETA, fit/epoch/validation events) write into
  `run/metrics.db`. Both can be listed in the config (`trainer.logger`, `trainer.callbacks`); the launcher appends each
  one the config lacks (TensorBoard keeps working). A training without Lightning records itself by `expmgr.run` (see A
  plain training loop). Both are generic: frames are pushed by the project through the logger's media API
  (point-frustums: `point_frustums.logging.LogFrames`); without such a callback a run shows progress and scalars only.
  Under DDP only the global rank 0 writes (launcher records, logger, callback). Meta
  `configs` holds every `--config` of the launch in order, `config` the first one (the experiment's). The saved
  `config.yaml` goes into the first logger's version directory (`lightning_logs/version_N`) whatever that logger is
  (`expmgr.launch.SaveConfigToLoggerDir`; Lightning alone would put it into the save_dir unless TensorBoard or CSV is
  first); `python -m point_frustums` uses the same callback when expmgr is importable.
- **Each run records its environment.** Trainings on this machine share one Python environment, so a package upgrade
  between two runs would otherwise be invisible. The launcher (rank 0, also on a host) writes the meta `environment`:
  Python version, OS and machine, the sha256 of the worktree's `uv.lock`, and the installed packages with their
  versions; no paths, user or host names. A resume in another environment warns in `run.log` and appends what changed to
  the meta `environment_changes`. An experiment's Overview shows the environment, its difference to the group's baseline
  and the changes on resumes; Compare names the selected runs whose environment differs from the first recorded one. A
  run from before the record is "not recorded", never different. The lock is shown but not compared: it says what the
  code asks for, not what is installed.
- **TensorBoard import (core).** `importer.py` turns TensorBoard event files (scalars, images, merged resumed versions)
  into a metrics store: for runs from before expmgr and for runs that only logged to TensorBoard. Runs found in
  `training_logs/<run>/lightning_logs` are imported read-only into the group of their name prefix (`cmp-max` → `cmp`;
  movable) and re-imported every 5 min while their training runs; that discovery is specific to this repository, the
  event import itself is not.
- **Charts** (Metrics tab, Compare, Duel) are canvas line charts. In one with several curves, a click on a legend entry
  fades the others for 5 s and draws the clicked one on top; another entry takes over with its own 5 s. On the Metrics tab
  and Compare it does so in all charts at once that have the entry.
  The metric charts run over epochs (the default; over steps, with a note, once a selected run trains without epochs),
  steps or **time**: how long the run had trained, so that runs of
  different days lie on each other. It counts from the start of the first launch (the fit, after its imports); a resume
  goes on at the time of its checkpoint, so the pause, the new start-up and the steps that ran twice do not count. A run
  without recorded launches (imported from TensorBoard) counts from its first logged point with its pauses, and a note
  under the switch says so. A machine that slept while the training ran counts as training.
- **Point clouds** are logged compactly (≤ 60k points, int16 cm + a byte per named channel, by default the intensity,
  ~220 kB per frame compressed) and rendered with WebGL; the browser inflates and uploads them to the GPU without
  per-point JavaScript. The viewer colours by any stored channel; a frame's optional annotated region (`region`, e.g.
  an azimuth range for a front-camera-only dataset) is drawn, and points and boxes outside it are dimmed.

## Running it

```sh
cd tools/expmgr && cargo build --release
./target/release/expmgr serve                      # http://127.0.0.1:8770 (this machine only), run from anywhere inside the repository
./target/release/expmgr serve --bind 0.0.0.0:8770 --allow 192.168.178.0/24   # also for devices in the home network
./target/release/expmgr pair                       # pair another device: one-time code, links and a QR code
./target/release/expmgr open                       # log in the browser of this machine (a fresh code, opened directly)
```

On macOS the server keeps the machine awake while it runs (`caffeinate -i -s -w <server pid>`, also with the lid
closed on AC power), not only during a training: otherwise it sleeps after a stop or with an empty queue and the
dashboard becomes unreachable.

### A new project (`expmgr init`)

`expmgr init plain|torch|huggingface|jax|lightning`, in the root of a repository or of an empty directory, writes a small
training that works as it is: `expmgr.toml`, `train.py`, its `config.toml` or `config.yaml`, and the lines `.gitignore`
lacks. Then it prints the next commands, from the commit to the live charts. It needs no server and never overwrites: if
one of the files exists with another content, it names it and writes nothing. The files are those of
[templates/](templates/), which are also the examples for a script you have: it needs an `expmgr.toml` and
`expmgr.run` (see A plain training loop).

### Platforms

macOS and Linux, and Windows (CI runs the tests on all three). On Windows:

- the default interpreter is `<repo>/.venv/Scripts/python.exe`; `[env].pass` keeps the variables Windows and Python need
  to start (`SYSTEMROOT`, `COMSPEC`, `PATHEXT`, `TEMP`, `USERPROFILE`, ...) besides the usual ones;
- each training and job runs under the expmgr binary as its waiter (`expmgr __wait`, hidden), detached from the server
  with a console of its own and no window. A stop signal (`INT`, `TERM`, `HUP`) and a job's cancel arrive as a console
  break, which Python sees as `SIGBREAK`: the launcher turns it into a KeyboardInterrupt (`expmgr.interrupt_on_break`),
  a job that stops at a safe point must handle `SIGBREAK` besides `SIGTERM`. SIGKILL ends the process tree (a job
  object), as it does the process group on Unix;
- files of `[worktree].link` are symbolic links where Windows allows them (developer mode or an administrator), else
  copies, which do not follow later changes of the main checkout's file (the creation log says so);
- the disk check counts per volume (`C:\`), outside trainings are found by their command lines (no `ps`);
- placeholders expand to Windows paths (`C:\...`): quote them inside a `sh -c` string (`'{repo}/x'`), where an
  unquoted backslash escapes the next character, and name `sh`, not `/bin/sh`, in `argv`;
- trainings on a host (`start --on`) are refused for now: they need a Linux or macOS server (the path mapping to the
  host and rsync take Windows paths for something else). Hosts can still be added and checked.

### The Python package outside the server

Trainings started by the server import `expmgr` through its `PYTHONPATH`. A plain run (`python -m point_frustums
fit`, `--print_config`) whose config names `expmgr.lightning.ExpmgrLogger` needs the package in the project's
environment; it has no dependencies of its own (the Lightning modules use the environment's torch and Lightning):

```sh
.venv/bin/python -m pip install -e tools/expmgr/python    # from the repository root; editable, follows the checkout
.venv/bin/python -c "import expmgr.lightning"            # check
```

Do not install it while a training runs from the same environment. The editable install points at the checkout it
was made from (the main checkout), not at the server's deployed copy.

### The project manifest (`expmgr.toml`)

What expmgr knows about the project lives in `expmgr.toml` at the root of the main checkout: the interpreter and
state paths (`[project]`), the training module, base config and overlay directories (`[train]`), files linked into
every worktree (`[worktree]`), the compiled extension (`[build]`), the command lines of outside trainings
(`[external]`), an optional environment allowlist for child processes (`[env]`), the key metrics listed per
experiment (`[[summary]]`: tag, label, `better = "max"|"min"`, digits), what the charts show (`[[charts]]`, see Charts) and
the dataset descriptors and jobs (`[datasets]`, see Datasets). The file is required, and so is `train.base_config` (and `train.module` for the lightning-cli adapter); `train.uv_groups`
names the uv dependency groups a training's environment on a host needs (ssh-host). Every other key is optional and
assumes nothing about the project (no build, no linked files, no outside trainings, no key metrics). Flags of `expmgr serve` override it. `expmgr init` writes a first one. `expmgr reload` (POST `/reload`) reads it
again; `[project]` paths need a restart. `GET /system` returns it under `project`.

`train.base_config` may be YAML, JSON (`.json`) or TOML (`.toml`; every other extension is YAML). An experiment's config
is a file of the same format, which the server edits in place (output paths), so comments and order stay. A fork keeps the
format of its parent, so an experiment of another format is forked: "Load config from…" refuses it. The `lightning-cli`
adapter always writes YAML, which is what its CLI prints.

An unknown key refuses the whole manifest, at start and at reload, so a server does not start on the manifest of a newer
version. For a change that adds keys (as `[[charts]]` did): deploy the new server first, then update the main checkout,
then `expmgr reload`. A newer server reads an older manifest.

### Charts (`[[charts]]`)

Without any entry the Metrics tab and Compare draw a chart per logged tag: the key metrics and the learning rate first,
the others grouped by their prefix before `/`, `/train` with `/val` and `_step` with `_epoch` in one chart. The project's
entries add a help text (the (i) of a chart) or draw several tags together:

```toml
[[charts]]                       # a help text, for the chart of Loss/box/train and Loss/box/val
match = "Loss/box"
help = "Error of the box centre (m)."

[[charts]]                       # a table on the Overview of an experiment and of Compare: the newest value of Metric/<column>/<row>, and a chart per column
match = "Metric/*/*"
kind = "table"
title = "Per class"
columns = ["AP", "Recall"]
means = ["Metric/mAP/val", "Metric/mRecall/val"]
```

| Key | What |
|---|---|
| `match` | the name of a chart (the tag without `/train`, `/val`, `_step`, `_epoch`), with a `kind` the tags it draws; `*` stands for one or more characters except `/`. The first entry that fits counts, so a catch-all like `Loss/*` comes last |
| `help` | what the chart shows; for a table a few words beside its title. Required without a `kind` |
| `kind` | `table`: the first `*` is the column, the second the row, tags of other columns stay charts. Each column is a chart as well (`Metric/AP`): a curve per row, or with several runs a dot per run and row at the newest value, over a fading trail of the earlier ones. `stack`: shares that add up to 1, stacked. `counters`: cumulative counters, drawn as the share of each in what was counted since the previous point. Both have one `*`, which names the curve |
| `title` | the name of the chart or table (required with a `kind`); a chart belongs to the group before its `/` |
| `columns` | a table's columns, in their order (required) |
| `requires` | the column of a table without which the others say nothing (an error of matched objects where nothing matched): where it is 0, their dots are hollow at the newest value and left out of the trail |
| `means` | per column the tag of its value over all rows: the strong row above them on Compare's Overview |
| `better` | per column `"max"` or `"min"`, for runs whose logger does not say it (`define_metrics`); without either no value is marked as the best |
| `label` | the name of a curve of `stack` or `counters`, with `*` as in `match` (default `*`) |

A project that logs its metrics twice, measured in two ways, names the two prefixes. They are one set of charts then, with
a switch on the Metrics tab, on Compare and at the tables of the Overview (kept per experiment, not on Compare). A run that lacks the
second set has no curve while it is on:

```toml
[metric_variant]
of = "Metric"                    # Metric/NDS/val, shown at first
group = "MetricRange"            # MetricRange/NDS/val
labels = ["All objects", "Official range"]
help = "How the two differ."     # optional
```

### The framework adapter (`[adapter]`)

The core speaks "command + resolved config + run dir"; `[adapter]` says what a training is. `kind = "lightning-cli"`
(the default, today's behaviour: nothing to write for a LightningCLI project) or `kind = "argv"` (a plain command:
a numpy or JAX loop, Hydra, argparse). The kind sets the defaults; every key below overrides one
(`src/adapter.rs`; `GET /system` shows the effective adapter under `project.adapter`):

| Key | lightning-cli default | What |
|---|---|---|
| `train` | `{python} -P -m expmgr.launch fit --config {config}` | the training, run in the worktree (`{python}`, `{module}`, `{config}`, `{run_dir}`, `{worktree}`); required for `argv` |
| `resolve` | `{python} -P -m {module} fit {configs} --print_config` | resolves configs (`{configs}`: `config_arg` per file) to stdout, in the format of the base config; none (`argv`): a config is stored as given, one file at a time |
| `validate` | `{python} -P -m {module} fit --config {config} --print_config` | checks the config of an experiment before it is queued, run in the worktree (`{python}`, `{module}`, `{worktree}`, `{config}`): exit code 0 is valid, else the end of its stderr is the reason; none (`argv`): the config is queued as "not checked" (`{"valid": null}` in the job's result), never as valid |
| `config_arg` | `--config {file}` | the arguments of one file |
| `output_keys` | `default_root_dir`, `save_dir` | config keys pointed at the run directory at creation, at any depth and in every config format |
| `path_keys` | *(none)* | config keys whose relative local paths resolve against the repository root at creation (so trainings run in a worktree read the repository's data and locks see absolute locations) |
| `checkpoints` | `pattern = "*.ckpt"`, files, `step_after = "step="`, `newest = "mtime"`, `prefer = "last.ckpt"` | entries: a file or (`directory = true`) a directory, complete once the `complete` marker file exists in it; the step after `step_after` in the name; the newest complete entry by `mtime` (ties: `prefer`) or `step`; `rolling` names an entry rewritten in place during the run (a pull policy skips it). Listing, storage, pulls and resume use it |
| `events` | `events.out.tfevents.*` | the TensorBoard event files a pull with `tb` brings from a host; none (`argv`) |
| `resume_args`, `resume_env` | env `EXPMGR_RESUME = "{ckpt}"` | how a resume passes the checkpoint: `{ckpt}` (absolute path) or `{step}` |
| `stop_signal` | `INT` | `INT`, `TERM` or `HUP`: asks the training to checkpoint and exit; SIGTERM and SIGKILL follow after the grace periods |
| `members` | `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK` | variable names for a multi-process launch (`coordinator`, `port`, `count`, `id`): declared for the remote executor, not used yet |
| `hardware_args` | `--config {overlay}` | how a placement reaches the training (lightning-cli writes a `trainer` overlay file): the GPUs of a host it runs on (Trainings on a host); a training on this machine gets none |

A run keeps the adapter it started with: its launch stores the effective adapter with the experiment (`adapter` in `expmgr show`), and
its checkpoints are listed, and it is stopped, resumed and rendered by that copy, however `[adapter]` changes afterwards. A
change reaches drafts and queued experiments, and a run only through Restart. Runs from before this keep the adapter the
manifest had when the server was upgraded. A stored adapter that this version cannot read is not replaced by the manifest's:
the actions of that experiment fail and say what to do.

### A plain training loop (`expmgr.run`)

A loop in any framework (none is imported) records itself with a context manager (`python/expmgr/record.py`; the
Lightning launcher and callback write the same record from their hooks). With `kind = "argv"` and, to be resumable, the
checkpoints it writes and `resume_env = { EXPMGR_RESUME = "{ckpt}" }`:

```python
import expmgr

with expmgr.run(total_steps=n, steps_per_epoch=k) as run:
    state = load(run.resume) if run.resume else init()
    if run.resume:
        run.resumed(state.step)                       # drops from the record what is logged again
    run.datasets([{"id": "toy/v1", "splits": splits}])  # see Datasets
    while state.step < n and not run.should_stop:     # the adapter's stop signal, or Ctrl+C
        state, loss = update(state, next(batches))
        run.log({"loss/train": loss}, state.step)     # float() of each value, and the heartbeat
        if state.step % m == 0:
            with run.evaluating(state.step):
                run.log({"loss/val": evaluate(state)}, state.step)
    save(state)
```

- **What it records**: the `--config` file, environment, schedule, start and end; the end is finished, interrupted
  (stopped before its last step) or failed with the exception, which is raised again. The process may still fail after the block: its exit
  code counts. A process that is killed leaves no end, which makes the run resumable.
- **Steps** count the updates done, the current one included. `steps_per_epoch` is optional: without it the run has no
  epochs, and the UI shows and compares it by its steps. Lightning numbers steps from 0 (its validation after 1,000 steps
  is at step 999), so a loop to be compared with a Lightning run needs `steps_per_epoch`: epochs match, steps do not.
  `eval_every_steps` puts the evaluations into the ETA. A loop that knows its schedule only inside the block calls
  `run.scheduled(total_steps, steps_per_epoch=k, eval_every_steps=m)` there, before the first step.
- **`run.log_config(config)`** records the config that the run really uses, where the `--config` file is not all of it
  (Hydra, tyro, argparse, defaults in the code): a mapping, dataclass or namespace; paths, enums and numpy scalars become
  text and numbers. It wins over the file in the run's record, its Config tree and `config-diff`; the file stays what the
  editor shows and a fork starts from. The last call counts, and each launch, so also a resume, logs its own. Compare uses
  the logged configs if every selected run has one, else the files. Everything logged is shown: leave secrets out.
- **`run.define_metrics({"val/loss": "min", "val/acc": "max"})`** says which direction of a scalar is better (on a Lightning
  logger: `ExpmgrLogger.define_metrics`); Compare's Overview marks the best value of the runs by it.
- **Several processes**: only the global rank 0 records (`RANK`, `LOCAL_RANK`, `NODE_RANK`); a launcher that sets none of
  them needs e.g. `main=jax.process_index() == 0`. The stop signal reaches every process of the run, not all at the same
  step: a loop whose processes wait for each other agrees on `should_stop` itself, by an all-reduce per step, and keeps
  the result in a variable (`any_process` in the torch and jax [templates](templates/)). It then calls `run.stop()`: the
  main process may not have got the signal, and would record an early end as finished.
- **`torchrun`**: `train = ["{python}", "-P", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4", "train.py",
  "--config", "{config}"]`. It gives its workers 30 s from the stop signal to save and end, then kills them, and ends
  with code 1 also after an orderly stop (the run is `stopped` all the same). The server's SIGKILL, its last resort,
  reaches `torchrun` alone, as the workers have sessions of their own.
- **Stop**: the first signal only sets `should_stop`, a second one acts as without expmgr. Forked data workers get the
  signal too: they go on after `INT` (the default `stop_signal`) but end on `TERM`, so keep `INT` for a loop that has them.
- **Outside expmgr** nothing is recorded and the loop runs as it is; `path="run.db"` names a store to write. Images, point
  clouds and events of its own go through `run.store` (`python/expmgr/store.py`), data of any other kind through
  `run.log_artifact` (below).

A training that records nothing still runs: it finishes by its exit code (0), a stop is `stopped` whatever the code, and
there are no metrics, progress or ETA. Examples: [templates/](templates/) (`expmgr init`), and the numpy loop `python/tests/numpy_loop.py` with its manifest
`NUMPY_MANIFEST` in `tests/common/mod.rs`; its `--check` is a `validate`. `tests/conformance.rs` puts it and a Lightning
training through the same scenario.

### Hugging Face `Trainer`

`expmgr.huggingface.ExpmgrCallback` (needs transformers; example: [templates/huggingface](templates/huggingface/train.py))
tells the run what only the `Trainer` knows: schedule, logs, evaluations and a resume.

```python
with expmgr.run() as run:
    trainer = Trainer(..., args=TrainingArguments(output_dir=os.environ["EXPMGR_RUN_DIR"], ...), callbacks=[ExpmgrCallback(run)])
    trainer.train(resume_from_checkpoint=run.resume)
```

A stop saves a checkpoint whatever the `save_strategy`, skips an evaluation that was due, and ends `train()`, in all
processes at the same step. The `Trainer` writes `trainer_state.json` last into a `checkpoint-*` directory, so the adapter
takes it as `complete`: a checkpoint that a kill cut short is not resumed. With several processes, ranks other than 0 write
their random state (`rng_state_*.pth`) on their own, which the marker says nothing about.

### Artifacts and custom views

A run logs data of any kind as artifacts, and the project shows them with views of its own on the experiment's Views tab.
The server knows neither: a new kind needs no change of expmgr and no restart.

```python
run.log_artifact("my-project/spectrogram@v1", step, key="val/clip-7", meta={"hz": 16000}, data=png)
# in Lightning, or in a job that has {metrics_db}: MetricsStore.add_artifact(...) with the same arguments
```

- **Media type**: `<project>/<name>@v<version>` in lower case. Data of another form gets another version. **Key**: what the
  artifact shows, e.g. a sample's name (up to 200 characters); the same key at other steps or in other runs is the same
  thing. **meta**: a small JSON object (up to 4 kB). **data**: bytes, a string, or a value stored as JSON.
- **Limits**: one artifact may have 4 MB (`EXPMGR_ARTIFACT_MB`), all of a run 64 MB (`EXPMGR_ARTIFACTS_MB`), since the
  whole store of a run on a host is copied here again and again. A larger one is left out: the training goes on, `run.log`
  says it once, and the tab shows how many were left out and why the last one was. A wrong argument raises an error. The
  variables are options of an experiment (`--option EXPMGR_ARTIFACT_MB=8`); a job takes them from the server's
  environment (as `[env].pass` allows).
- **Resume**: artifacts after the checkpoint's step are dropped, like the scalars.
- **Jobs**: a `[[jobs]]` entry (scope `experiment` or `checkpoint`) that `produces` a media type gets a button on the tab
  and writes into `{metrics_db}` (its code is kept in `meta.code`). For a run on a host this holds, as for rendered frames, only once the
  training has ended: until then the next copy of the host's store replaces what the job added.

A view is a directory `.expmgr/views/<id>/` of the main checkout, meant to be committed: a `manifest.json` and one file
without anything beside it (scripts, styles and images inline). Both are read at each request, so an edit shows when the
page is loaded again. A broken view is named with its error on the tab and leaves the others alone.

```json
{"id": "spectrogram", "title": "Spectrograms", "media_types": ["my-project/spectrogram@v1"], "supports_compare": true, "entry": "index.html"}
```

`supports_compare` (default false): it also gets the runs chosen under "Compare with"; `entry` (default `index.html`, up
to 5 MB): an `.html` document, or a `.js` file that gets an empty one. The server puts `window.expmgr` before the view's
code; every call returns a promise:

| Call | Result |
|---|---|
| `context()` | `{experiments, media_types, theme: "light" \| "dark", width, height}`; the first experiment is the page's |
| `listArtifacts({experiment?, media_type?})` | `[{experiment, id, media_type, key, step, wall_time, meta, bytes}]`, the newest steps first, at most 2000; without arguments the page's experiment and all declared types |
| `fetchArtifact(artifact)` | the `ArrayBuffer` of an entry of that list |
| `ready()` | (no promise) says that the view is drawn. One that never does is ended after 20 s without a request |

A view runs in a sandbox: its frame has an origin of its own, without cookies, storage, the API or the page around it, and
its document may load nothing (`Content-Security-Policy`, `Connection-Allowlist`). It gets only the artifacts of its
declared types from the experiments the page shows. Chromium enforces all of this (tested in Chrome); a browser that does
not know `Connection-Allowlist` may still connect by `<link rel=preconnect>` or WebRTC, and one that runs the frame in the
page's process is blocked by a view that loops. Without a view, or with "List of artifacts", the tab lists each artifact
with a download.

A coding agent that is asked to log X and show it as Y needs one page for both, with an example to copy: `expmgr view-spec`
prints it (`view-spec/SKILL.md`). As a skill of the project, the agent finds it by itself:
`mkdir -p .claude/skills/expmgr-view && expmgr view-spec > .claude/skills/expmgr-view/SKILL.md`.

### Jobs

`[[jobs]]` in the manifest declares commands expmgr runs for the project (dataset builds, syncs, analyses): `kind`,
`title`, `scope` (`global` | `experiment` | `checkpoint`), `slot` (a name of `[slots]`; default slots `analysis`,
`data`, `meta` with one place each, counted per executor), `argv` (no shell; placeholders `{python} {repo} {job_id}
{out} {experiment} {worktree} {code} {run_dir} {config} {metrics_db} {ckpt} {ckpt_stem} {ckpt_mtime} {param.<name>}`, literal braces
`{{ }}`; `{code}` is the version of the code: the worktree's short commit, plus a hash of its uncommitted changes to
tracked files), `params` (`name, type = int|float|bool|enum|string|multi, label (default: the name), default, min, max, choices, pattern, help`), `out`
(removed with `<out>.partial` when cancelled), `cwd`, static `reads`/`writes`, `check`, `kill_after_s` (default 5),
`group` and `produces` (the data type it creates, e.g. `ledger/v1`, or an artifact's media type). A job in the `data` slot declares `check` or
`reads`/`writes`. A request like a job that is queued or running (kind, experiment, parameters and code alike), or whose
check runs, is refused with that job's id: a second click never starts the same work twice.

- `check` (an argv) runs with a JSON file of the validated parameters appended and prints `{ok, errors[],
  warnings[], argv?, reads[], writes[], disk[{path, bytes}], estimate_s?}`; with `argv` that command runs instead of
  the template. It runs at submission and again right before the start.
- Jobs run detached like trainings (own process group, log `<state>/jobs/<id>/job.log`, with its params, progress and result in the same directory, exit code in `<log>.exit`): they
  survive a restart of the server, which adopts them; jobs waiting for their slot start later. A pre-start hook
  (`App::add_pre_start_hook`: locks, disk space) may hold a job whose slot is free.
- The job reports through files named by its environment (`expmgr.job.progress(...)`, `expmgr.job.result({...})`):
  `EXPMGR_PROGRESS` (`{done, total, unit, phase?, message?, safe_to_cancel?}`; the server adds the rate and ETA),
  `EXPMGR_RESULT` (stored as the job's result); also `EXPMGR_JOB_ID`, `EXPMGR_REPO`, `EXPMGR_RUN_DIR`
  and `EXPMGR_CODE` (`{worktree, version}` of the code it runs with).
- Cancel: SIGTERM to the job's process alone (it stops its workers at a safe point), SIGKILL to its process group
  `kill_after_s` later. Exit code 3, or any end after a cancel, is `cancelled`; 0 is `done`; else `failed`.
- Locks (`src/locks.rs`). Locations are absolute paths, `s3://bucket/prefix` or `ssh://<alias>/<abs path>`; two
  overlap when one lies inside the other (local paths canonicalised, URIs by component within scheme and host). A job
  waits while its `writes` overlap what a started job reads or writes (or its `reads` what one writes), what a
  queued or active experiment reads (every location in its resolved config and in the files of `[worktree].link`),
  or while a training outside of expmgr runs. A queued experiment waits while a started job writes what it
  reads, and with it the later ones of its placement (`/system` → `queue_waiting`: the first that waits).
- Disk: per filesystem, the check's `disk` needs plus those of the started jobs plus `[locks].disk_margin_gb`
  (default 10) must be free, at submission (else HTTP 409 with `disk_check`) and before the start (where a deficit
  caused only by running jobs' reservations makes it wait, while a need that cannot fit even alone fails it).

Renders and ledgers are the project's jobs: the render route (Point clouds tab, `expmgr render`) starts the job that
`produces = "frames/v1"` with the parameters `indices` and `split`, the ledger route (Duel tab, `expmgr ledger`) the
one that `produces = "ledger/v1"` with `split`, `frames` and `probes` (point-frustums: `point_frustums.analysis`, see
`expmgr.toml`). Without such a job the routes refuse and the views offer no Render or Build. The UI offers a form per other job: global ones on the System page,
the others on an experiment's overview.

A job of an experiment runs in the experiment's own worktree, or in another worktree of the repository named by `code`
in the request (`--code`, the Code selector), e.g. because the own code predates the project's analysis. The choice is
for that job: the experiment keeps its code, and its own config is used (an imported run remembers the worktree chosen
for a render). Code that cannot run the job is refused before the job exists, with a worktree that can: the module of a
`{python} -m <module>` command is missing in it, or the artifacts of `[build]`. A job that waited fails if its code
changed meanwhile, since its results name the code: a ledger's meta and a rendered frame's meta hold `code`, and the
file name of a ledger should hold `{code}`, so that a ledger built with other code does not replace it.

A run on a host often trained from a bucket (`[adapter.stream] root` is `s3://...`). A job here with `{config}` in its
command (a render, a ledger) then reads the data from, in this order (`src/jobs/stream.rs`):

1. a local copy that has every split of the bucket copy with the same fingerprint, by the dataset descriptors as last
   described (Refresh on the Data page describes them again): no credentials, no download;
2. the bucket, with read-only credentials for the stream's prefix (R2 credentials, below);
3. the bucket with the AWS configuration in the server's environment (`AWS_PROFILE` or `AWS_ACCESS_KEY_ID`).

Without any of them the job is refused. The choice is made at submission and again right before the start; the job runs
with a copy of the config in its directory (the run's own stays as it is), names its data in the first lines of its
log, and declares it as read, so a sync into the copy waits. The forms say which data a job will read.

`[[file_roots]]` names the files outside the repository that the views may load (`GET /camera-file?path=`, the camera
images of a frame): `name`, `from_yaml` (a YAML file of the repository), `key` (its value: a root directory, a list or
a mapping of them) and `allow` (the relative paths served, `*` and `?` within a component).

### Datasets (the Data page)

The project describes its datasets in descriptors (`expmgr.dataset/1`, schema `schema/dataset-1.json`, one JSON file
per dataset version, written by the project's describe command, e.g. `point_frustums.dataloaders.describe`): the whole
splits, the parts, and per copy of a stream (a local directory, an `s3://` prefix) its state, the parts that are done
and per split the items, chunks, bytes, objects per class and the fingerprint (the sha1 of its `index.json`), plus
panels (`value`, `table`, `histogram`, `quantiles`). expmgr only reads them: `[datasets].descriptors` names where
(default `litdata/*/dataset.json`; relative to the repository or absolute, `*` and `?` within a component). A file is
read again when its mtime or size changed, when the API is asked; one with another major version is listed with the
reason, and a file that broke or vanished keeps its last valid content (a deleted one is listed as `gone`, folded
under "No longer described" on the page). Every split of a copy that a descriptor reports
as read becomes a snapshot (fingerprint, frames, parts, first and last seen); the history stays as the stream grows.
The Data page (`#/data`) shows per dataset what is built of each split (locally, only remotely, missing; hatched while
a remote copy is unreachable), and per dataset the splits, the groups (below), objects per class, sizes, panels (stale once the
stream moved past the fingerprint they were computed for) and snapshots; jobs of the manifest with `group = "<id>"`
appear there as actions. The list keeps every field a descriptor gives a copy (`compare`, `note`, ...) but its chunk
list, and per stream its `terms` (shown on the dataset's card).

A stream with a chunk catalog (`catalog` per split: name, group, items, bytes, hash, optionally `classes`: objects per
class of the taxonomy; per copy `chunks`: name to hash, empty for an absent copy) gets a **Groups** card: per build
group (a chunk's `group`: one build run, named by the parts it covered) a head with the parts, their archive labels,
chunks, size and samples per split, **Sync…** / **Remove…** (select the group's chunks and open the pane below), and per
copy one bar of fixed length with one stripe per chunk (present, missing, conflict, pending job; neighbouring stripes of
one state join without a seam): per split a stretch
as wide as its share of the group's chunks, apart by a gap and underlined in the split's neon colour (named by the
card's one legend; no chunk state uses these colours), and per split the count the copy holds. A click on a split's
stretch or underline selects the group's chunks of that split (one outline around its column over all copies), a
second click takes them out again; several splits and
groups add up without a modifier key (e.g. val of two groups, to remove from one copy); a legend entry selects the
split in every group, and in an open group (below) the legend in its header selects the split of that group only;
below, the parts no copy holds. Without a catalog a Parts card lists the part tags each copy reports.
A click on a group opens its chunks over the page (from the bottom; Close or Esc): one box per chunk and copy, per
split (a split of more than 20 chunks fills the width), present, missing, or a conflict (another hash than another
copy holds), striped while a sync or remove for it is queued, runs or has not been described yet (the page polls every
2 s meanwhile, else every 10 s); hover for a chunk's details, its box is outlined in every copy's row.
Click a chunk or a split to select (Shift, Ctrl or Cmd add; Select all: the group): the other chunks fade, and a lower pane over it shows them (one chunk: its details), their objects per class, and
**Sync to** (tick the copies that lack chunks, an absent copy too; each chunk is copied from a copy that holds it) and
**Remove from** (tick copies; asks first, and a second, explicit time for chunks that no unticked copy holds alike).
A pressed Sync or Remove says "Starting…" until its jobs exist (their checks can take seconds), and a chunk with a
pending job is left out of new actions. The pane keeps the chosen chunk in sight above it.
**Done** puts the pane away (a click on a chunk brings it back), **Clear** ends the selection. **Build** and **Add
parts** (the parts no copy holds, preselected) open the build job's form with the parts each copy holds marked. These
start the project's jobs, a sync or remove one per split with the chunk names (never an empty list, which means all);
their progress is listed on the page. The CLI starts the same jobs with `expmgr job-run`. `[datasets.jobs]` names the
`[[jobs]]` entry (scope `global`) for each role, and a role without one has no control on the page:

| Role | Params the page passes (a job without them is refused when the manifest is read) |
|---|---|
| `build` | `version` (enum: the job is offered for the dataset versions among its choices), `parts` (multi); the form asks for the others |
| `sync` | `src`, `dst` (the copies' URIs), `splits`, `chunks` (names separated by spaces), all strings; the others need a default |
| `remove` | `location` (the copy's URI), `splits`, `chunks` (strings), `allow_last_copy` (bool); the others need a default |

`[datasets].describe` (an argv with `{python}` and `{repo}`; `describe_full`: arguments appended for a full refresh)
runs as the built-in job `datasets.describe` in the slot `meta`, so a refresh never waits behind a build: on Refresh
(POST `/datasets/refresh[?full=1]`, `expmgr datasets-refresh [--full]`) and after any job whose `writes` touch a copy
a descriptor names (one waiting refresh at a time; after a run of jobs on the same copies, once, after the last). It declares no reads or writes (the descriptor is informational,
and locks would hold it behind the build it reports on). It prints the paths of the descriptors it wrote (or returns
`{"descriptors": [...]}`), which are read at once, also outside `descriptors`. If the descriptors name one profile
for their remote copies, it gets that as `AWS_PROFILE` (a name; credentials come from the AWS configuration). A copy
that a job writes, or waits to write, shows that job; the page warns while it runs, the locks decide.

A run records the datasets it trains on at train start, as the store meta `datasets`:
`[{"id", "stream", "uri", "splits": {"<split>": "<algorithm>:<digest>"}, "weight"}]` (`expmgr/rundata.py`). Any loop
declares them (`run.datasets([...])` in `expmgr.run`, or `record_datasets` with a `MetricsStore`); `id` or `uri` and the fingerprints of the splits are required, the weights default
to equal shares, and a wrong entry is refused by its position:

```python
from expmgr.rundata import files_fingerprint, record_datasets

def split_files(split):  # what defines a split of KITTI: its list of frames, their labels and calibrations
    listing = f"ImageSets/{split}.txt"
    frames = open(f"{root}/{listing}").read().split()
    return [listing] + [f"training/{part}/{frame}.txt" for frame in frames for part in ("label_2", "calib")]

splits = {split: files_fingerprint(root, split_files(split)) for split in ("train", "val")}
record_datasets(store, [{"id": "kitti/3d-object", "uri": root, "splits": splits}], step, epoch)
```

`files_fingerprint` hashes the paths below the root and the contents, so two copies of a dataset are equal wherever they
lie. It reads every byte at every start: about 2 s for 15,000 small files, but another second per 1.5 GB even on a fast
disk. Give it the files that define a split, not the sensor files; a change in one of those then goes unnoticed.

With Lightning the `ExpmgrCallback` (rank 0) records them. A data module declares its datasets by a method
`recorded_datasets()` that returns such a list (`None`: not declared). For one that does not, the callback looks for
litdata streams (`litdata_datasets`): every string of the resolved config's `data` block that names a local directory with
splits (`<dir>/<split>/index.json`); id and stream come from a descriptor `<dir>/dataset.json` that names the directory,
else the server resolves them by fingerprint, and a remote (`s3://`) stream is not recorded. A failure is reported on
stderr and the training goes on.

A resume keeps the first record; if the data changed since, the event `datasets_changed` holds the new one. The
experiment's Overview shows the datasets with short fingerprints and whether each split is still the dataset's current
snapshot ("Not recorded" for older runs); a dataset's snapshot table lists the runs that trained on each snapshot.

### Access and devices

- **Pairing instead of a shared password.** `expmgr pair` (or System → Pair a device, in a browser on this machine)
  creates a one-time code, valid for 10 minutes; the phone scans the QR code, opens the link or types the code on
  the login page (opening a link only fills in the code, the page submits it: link previews cannot use it up). Every paired device gets its own session (a cookie with a 256-bit random secret), listed with its
  last use and address on the System page and in `expmgr devices`, and ended with Revoke / `expmgr revoke ID` /
  logging out. A session ends 90 days after its last use. Devices can only be paired on this machine.
- **No secrets on the server.** The central database stores SHA-256 hashes of the session secrets and of the CLI key;
  pairing codes are hashed and kept in memory only. 20 wrong codes within 10 minutes discard all pending codes.
  Any device on an allowed network can use this to cancel a pairing in progress (it cannot pair itself); accepted,
  since the allowed networks are your own: pair again if a code stops working.
- **The CLI key** (`training_logs/expmgr/cli-key`, mode 600, created by the server) is the CLI's credential. It is only
  accepted from this machine (loopback, not through a proxy), so it is useless on the network; delete it and restart
  the server to replace it.
- **Networks.** With `--bind` beyond loopback, `--allow` is required: other machines are only answered from those
  networks (403 otherwise), and still need a paired session. From outside the home, connect the phone to the home
  network with the router's VPN (FRITZ!Box: WireGuard; its clients get addresses in the home network), nothing is
  exposed to the internet. The traffic in the home network is plain HTTP (encrypted by Wi-Fi/VPN, not by expmgr).
- `--public-url URL` sets the address the pairing links and QR code use (default: this machine's address in its
  network, e.g. `http://192.168.178.40:8770`; give the Mac a fixed address in the router, or use its name). A
  session belongs to the host name it was paired with: pair the phone with the address you will bookmark.
- **The login cookie is named per port** (`expmgr_session` on 8770, `expmgr_session_<port>` on any other): browsers
  keep cookies per host, not per port, so two servers on one machine would otherwise replace each other's login.

### From another machine

```sh
expmgr pair                                              # on the server's machine (or System → Pair a device): a code
expmgr login http://mac.local:8770 CODE                  # on the other machine; without CODE it asks for it
export EXPMGR_URL=http://mac.local:8770                  # or --url with each command
expmgr new GROUP/NAME --here --untracked skip --wait     # the clone you are in, uncommitted changes included
expmgr new GROUP/NAME --fetch BRANCH --wait              # a branch, tag or full commit id of the git remote
```

- **A paired device can run code on the server's machine**, as the user the server runs as: experiments are code. Pair
  only the machines of people who may do that (several people: see A shared server for a team).
- **The login is a paired device**: listed, revocable, and ended by `expmgr logout URL`. Its secret is kept in
  `logins.json`, readable by you only, in `~/.config/expmgr` (`$XDG_CONFIG_HOME`; Windows: `%APPDATA%\expmgr`), or in
  `$EXPMGR_CONFIG_DIR`. `EXPMGR_TOKEN` (such a secret, or on the server's machine its CLI key) goes before it.
- **Over plain HTTP everyone on the path can read this secret**, as they can the browser's cookie, and use it. A VPN such
  as Tailscale or an HTTPS proxy in front of the server avoids that.
- The commands speak HTTP only and need no repository. Only `serve`, `pair` and `r2-credentials` belong on the server's
  machine; `open` just opens the login page of a server elsewhere. Paths (`worktree`, `--code`) are the server's.
- **`--here`** writes the working tree as a commit without touching HEAD, branches, index, files or objects of the clone,
  and sends what the server lacks of it as a git bundle. It names the untracked files and asks for `--untracked include`
  or `skip`. It refuses new files whose names look like secrets (`.env*`, keys, credentials), submodules, Git LFS, a clone
  of another repository, and more than 100 MB. The server checks the bundle beside its repository before it takes it.
- **`--fetch`** (also in the New experiment dialog) lets the server fetch from its repository's own remote (`origin`, or
  the only one) with its own git login, for two minutes at most. No branch or file of the server's checkout changes.
- Either way the code is kept as `refs/expmgr/GROUP/NAME` until the experiment is deleted, `--config` names files of that
  code, and the diff and a rebase count from where it left `main`. Both sides need git 2.31 or newer.

### A shared server for a team

For a handful of people who trust each other. As long as no device names a user, a server behaves as if this section did
not exist.

**The trust boundary: whoever is paired can run code as the account the server runs as, and so read every run, use its
SSH keys and its git login, and change the server itself.** Names, owners and the guard below prevent accidents, not
intent. Pair only people to whom you would give a shell on that account.

1. **An account of its own**, e.g. `expmgr`, not somebody's: everything the account can read, every experiment can.
   It needs a clone of the repository (the state is in its `training_logs/`; `--state` and `--experiments` put it
   elsewhere), read access to the git remote for `--fetch` (a deploy key), and, for trainings on hosts, its own key and
   the hosts' entries in its `~/.ssh/config`. Nobody is there to answer a prompt: `sudo -u expmgr -H ssh ALIAS true` has
   to work.
2. **A start at boot** by the operating system: a systemd service, a LaunchDaemon with `UserName` (macOS), a task "at
   startup" (Windows). Under systemd `KillMode=process` is needed, or a restart of the server ends the trainings too.
   After a reboot the queue waits for you if trainings were lost (see Crash, reboot and resume).
   ```ini
   # /etc/systemd/system/expmgr.service
   [Unit]
   Wants=network-online.target
   After=network-online.target
   [Service]
   User=expmgr
   WorkingDirectory=/srv/expmgr/repo
   ExecStart=/srv/expmgr/bin/expmgr serve --bind 0.0.0.0:8770 --allow 10.0.0.0/24
   KillMode=process
   Restart=on-failure
   [Install]
   WantedBy=multi-user.target
   ```
3. **A VPN or HTTPS**, since plain HTTP shows every session to the network (see From another machine): bind to the VPN's
   address and `--allow` its network, or leave `--bind` on loopback, put an HTTPS proxy on the same machine and name its
   address with `--public-url`. The proxy has to send `X-Forwarded-For` (nginx: `proxy_set_header`): else its requests
   look like this machine's own, which may pair devices and use the CLI key.
4. **People.** `expmgr pair --user alice@lab.example.org` on the server's machine (or the field next to System → Pair a
   device) makes a code whose session belongs to that user, one code per browser and per CLI. A name is letters, digits
   and `. _ + - @`, in lower case. It comes from the server's side only; a device cannot name itself or change its name.
   Devices from before have none until they are paired again. `expmgr serve --user NAME` names the user of the CLI key,
   for a server on somebody's own machine. A script gets a session of its own: log it in once, then give it the secret
   from `logins.json` as `EXPMGR_TOKEN` (sent as `Authorization: Bearer`).

**Owners and the guard.** An experiment belongs to the user who created it, however it was created, and stays theirs until
`expmgr edit NAME --owner USER` (or Hand over on its page) gives it away; `--owner ""` makes it everybody's. What
interrupts or destroys the work of another user is refused and names the owner: stop and unqueue, delete (of the group:
all other owners in it), restart, resume, rebase, a change of the config or the options, handing it over, cancelling its
jobs, deleting its point clouds, artifacts and ledgers. `--force` does it anyway (the page asks, the API takes `?force=1`). An
experiment without an owner is free for all; a device without a user needs `--force` for an owned one. Notes, archiving,
starting a draft, placing and the order and hold of the queue are open to everybody. Users share the slots by the
training time each used lately, by turns, or first in, first out (`--queue-policy`, see Slots).

**Admins** (optional). With `expmgr serve --admin alice --admin bob` only these users can `--force`. Everybody else is
refused another user's experiment, forced or not, and told its owner and the admins. An admin still has to force, so that
nobody ends another's work by accident. The CLI key of the server's machine counts as an admin whatever its name; a
browser or another machine only by its user (`pair --user`, or the proxy's). `expmgr devices` and the System page say
whether you are one. Your own experiments and those without an owner stay as free as before, and so does what the guard
leaves open. This prevents unwanted interference among people who trust each other. It is no isolation: whoever is paired
can run code as the server's account, and so do all an admin can (the trust boundary above); and whoever may pair devices
on the server's machine can pair one for an admin.

**Login by a reverse proxy** (optional). A proxy that knows who somebody is can say so in a header:

```sh
expmgr serve --public-url https://mac.tailnet.ts.net --user-header Tailscale-User-Login   # behind `tailscale serve`
expmgr serve --user-header X-Webauth-User --trusted-proxy 10.0.0.2 --bind 0.0.0.0:8770 --allow 10.0.0.2   # a proxy elsewhere
```

- Such a request is logged in as that user without pairing. It is never this machine's own: it cannot pair devices. A
  paired session that has a name keeps it; one without gets the proxy's.
- The header counts only from the trusted proxies (default: this machine) and is ignored from everywhere else. More than
  one value, an empty one or something that is no name is refused.
- A page of another site cannot make a browser change something here: the request's `Origin` has to be the address the
  browser used (the `Host` or `X-Forwarded-Host` the proxy sends, or `--public-url`).
- **The proxy has to replace the header a client sends**, and answer only to its own host name. And **every process on the
  proxy's machine can claim to be anybody, also an admin**: on a machine with other people's accounts, pair instead.

### Read-only preview

`expmgr serve --read-only --bind 0.0.0.0:8771 --allow 192.168.178.0/24` runs a second server next to the real one,
e.g. to look at a UI change of a branch on the phone before it is merged (run the binary built in that worktree, the
web UI is compiled in). It takes a snapshot of the real state's database into `<state>/preview` at start (without
the logins; `--state DIR` uses that directory as it is, e.g. one with mock data) and shows the real experiments,
metrics and datasets. It starts nothing (no scheduler, queue, jobs, import, no caffeinate) and refuses every request
that changes something (403 "read-only preview") but logging in, pairing and ending a session (the config tree, a POST
that only reads, works); every page says
"read-only preview". Pair its devices with a code of its own: `EXPMGR_TOKEN=$(cat <state>/preview/cli-key) expmgr
pair --url http://127.0.0.1:8771`.

### Updates, backups and rollback

The central database (`<state>/expmgr.db`) carries the version of its schema (`PRAGMA user_version`). A server that
starts with a newer binary migrates it, all or nothing. If that raises the version, it first writes a backup next to it,
`expmgr.db.auto-backup-v<old version>-<date>-<time>` (UTC); without the backup (disk full) nothing is migrated and the
server does not start. The newest 3 of these are kept; other files, such as your own `expmgr.db.bak-...`, are never
touched. A read-only preview migrates its copy and makes no backup.

A rollback to an older binary works as long as it knows the version of the database. If not, it refuses to start and
leaves the database as it is: use the newer binary, or go back to the state before the migration (what happened since is
lost): stop the server, move `expmgr.db`, `expmgr.db-wal` and `expmgr.db-shm` away, and copy the backup to `expmgr.db`.
Binaries from before the versions do not check: do not start one on a migrated database.

The runs' stores (`metrics.db`) have a version as well (`schema_version` in `meta`). The server does not show the
progress, metrics and media of a store that a newer expmgr wrote, and says so on the run (`metrics_error`); how the run
ended is still read from the store's `meta`, so its status stays right. The Python side does not write into such a store:
a resume of the run with the older package fails with that reason, and a re-import keeps the newer store.

Rust: `rustup` (user-local, `~/.cargo`). Python: the repository's `.venv` (no extra packages).

## Config viewer

The Config tab shows the config as a foldable tree compared with the group's baseline (or the parent, or any
experiment): every node shows how many values below it differ, changed/added/removed values are marked (`~ + −`) with
the other value struck through; "Only differences" hides the rest. Output locations (`default_root_dir`, `save_dir`,
`dirpath`) differ between any two runs and are not counted. Parameter descriptions (tooltip, or (i) on touch screens)
are derived from the experiment's own code by `python/expmgr/configdocs.py`: it follows the `class_path`s and the type
hints of the constructors (dataclasses included) and reads their docstrings (reST, Google, numpydoc) and dataclass field
comments. In the editor, "Load config from…" replaces the text with another experiment's config or with overlay files
resolved onto the base config (not saved until Save), to refine from there. Of a run that logged its effective config
(`run.log_config`), the tree shows that one and says so; the text beside it is the file. JSON and TOML are edited as plain
text, without folding and parameter descriptions.

## Compare and the running experiments

The header shows the names of the running experiments; names that do not fit pass from right to left (they pause under
the pointer and with the keyboard focus; with reduced motion they are scrolled by hand). A click opens
`#/compare?running`: the Compare page with every running experiment selected. Other experiments are added or removed in
the list, up to 8; the address keeps the selection and the tab. **Overview** has a card per run (status, progress, ETA,
host, key metrics; refreshed every 5 s) and below them the project's table with a column per run (the best value of a
row is bold), **Metrics** the table of the key metrics and the overlaid charts, **Config** the
keys in which the configs differ, one column per run.

## Rendering from checkpoints

Point clouds with targets and detections can be rendered from any checkpoint (CPU, so that it does not compete with a
training), with the experiment's own code or a worktree chosen for the job (see Jobs), also of imported runs: they
render with the config saved next to the checkpoint and the code of the worktree
the queue scripts ran them with (`<run>:code-<x>` or the only `training_logs/code-<x>` in a script that names the run;
else chosen in the UI, and remembered). Rendered frames are kept when a run is re-imported.

The analysis of point-frustums (render and ledger) loads the weights strictly. With other code than the run's, a config
key that the code does not know or weights that do not fit its model end the job with the first such keys; keys that the
code added since take its defaults, which the job's log names.

## Object duel

`Duel` compares two runs object by object instead of by aggregate metrics. Each run first gets an *object ledger* of a
checkpoint (built in the Duel tab or `POST .../ledgers`; the project's job, for point-frustums
`python -m point_frustums.analysis.ledger`, CPU, one at a time, ~1–2 s per frame): on evenly spaced frames of a split, every annotated object with its lidar point count and the score of the
detection that claims it (for point-frustums by the distance of their centres, 2 m), and every detection. Ledgers with the same split and frame count
cover the same samples; the duel joins the objects by sample, class name and centre.

A ledger names what it was built on (schema `expmgr.ledger/3`, in its meta): `classes` (the names of its class
indices), `dataset` (the id of the stream's descriptor, the stream and the fingerprint of the split) and `evaluation`,
the matching rule: `rule` (a name) and `params` (all it depends on), which are compared, `label` (the rule in words, which
is shown), and the evaluated `classes`, `class_map` (model → evaluated class) and `region`. For example
`{"rule": "center_distance", "params": {"max_distance_m": 2.0}, "label": "centre distance < 2 m", ...}` or
`{"rule": "iou_3d", "params": {"car": 0.7}, "label": "3D IoU ≥ 0.7", ...}`. The duel numbers B's classes like A's by
name, compares only the classes both have, and warns when the datasets, the data (fingerprints), the splits, the frame
counts, the rules or any of their params, or the regions differ. Older ledgers stay comparable: schema 2 has
`max_distance_m` beside the rule, schema 1 has no `evaluation` and was matched by centre distance, 2 m.

An object is *found* by a run if its score reaches the run's operating threshold for the class: by default the
threshold of the best F1 of the class for each run (models with differently calibrated scores meet at their own best
trade-off), or a fixed score. The page shows who finds what (both / only A / only B / neither), a battle map (bird's
eye view: per range ring and direction the net share of objects only one run finds), recall by range, points in the
box and size, a per-class table, generated observations and the disputed objects, each opening in the 3D viewer with
both runs' detections.

If a ledger names the feature level of its detections (the optional column `level` of `dets`, an index into `names` of
the meta key `levels` = `{names, rule}`), the page also shows the predictions by level: per class and distance the level
most of the matched predictions come from. A click on a cell, a class or a distance filters the whole duel to it (the
battle map marks the ring) and shows the share of each level in its matched predictions and false positives. Which level
a prediction comes from is the project's to say, since it depends on the architecture; `rule` states it in a few words
and is shown next to the run's name.

Context probes (on by default) run each frame three more times: *ghost* without the points inside the (enlarged)
annotated boxes (an object found anyway is detected from its surroundings), *solo* with only those points (the object's
own points suffice), *void* without any points (the learned prior).

## Workflow

1. **New experiment** (UI button, `expmgr new GROUP/NAME`, or `POST /api/experiments`): fork an experiment (its code — the commit
   it ran, or its branch with uncommitted changes — and its config), or resolve overlay config files onto
   `configs/point_frustums.yaml`, or start from the base config. The code base can be any branch/commit, also one of the
   git remote (`--fetch`) or your clone as it is (`--here`, see [From another machine](#from-another-machine)).
2. **Edit** the config in the UI (or `expmgr config NAME > f.yaml; …; expmgr set-config NAME f.yaml`) and the code in
   the worktree. The Code tab shows the diff against the base, the Config tab the diff against the parent.
   **Rebase onto main** (experiment page, `expmgr rebase NAME [--onto REF]`, `--group GROUP` for all drafts and queued
   experiments of a group; the history marks how many commits a base is behind): moves the base of a draft or queued
   experiment to a newer commit. Uncommitted code changes stay uncommitted (a temporary commit is rebased along, no
   stash), the config is not changed. On a conflict the rebase is aborted and nothing changes; else the report lists
   the default config values that changed between the bases (`configs/point_frustums.yaml` resolved with the
   experiment's code before and after) and the validation: a queued experiment keeps its place unless its config is no longer
   valid (then it goes back to draft). Saving a changed config of a queued experiment takes it out of the queue
   (back to draft: it was validated with the old config); queue it again.
3. **Queue** (validates, then appends to the queue; it starts when its turn comes). **Stop** sends the adapter's stop signal (SIGINT: Lightning shuts down gracefully), escalating to SIGTERM
   and SIGKILL. Stopped while it is preparing, the experiment is `stopped` at once: the running step (a build, an upload,
   the wait for a host) is ended and no training starts; a cancelled resume can be resumed again. A queued experiment can be taken back to draft (Unqueue).
4. A failed/finished experiment is read-only: **Fork** it to change and run it again. Forking an imported run starts
   from the code it ran with (the legacy worktree `training_logs/code-*` the queue scripts name, with its uncommitted
   changes), so its config validates.
5. **Delete** removes the worktree (with uncommitted changes). The run directory goes with "with run directory"
   (`?run=1`), or when nothing was written to it. The branch goes when it has no commits of its own but what was submitted (a draft); a
   branch with snapshots of the code that ran is kept. A name is free again once neither run files nor such a branch remain.

## Housekeeping

- **Storage** (System page, measured on demand): disk use per experiment, largest first (checkpoints, ledgers, code),
  with Archive and Delete. Deleting an imported TensorBoard run removes it from expmgr (not imported again; "Import
  again" restores it) and, if ticked, its files (`training_logs/<run>`: logs, checkpoints, ledgers).
- **Groups**: "Archive group" in the history hides all finished runs of a group. "Delete group…" (System page, the
  group's slice of the disk use; `expmgr group-delete`) deletes all its experiments, archived ones included, each as a
  single Delete does, then the group. It lists them first with their checkpoints and sizes, and deletes only what was
  listed, after the group's name was typed (the CLI: after the listing's code was given). It is refused as a whole while
  one of them is queued, active, busy, pulled from its host or used by a job, its code included (a single Delete is
  refused then too). It runs in the background and goes on after a server restart; an experiment that fails to delete,
  or came into the group meanwhile, stays with the group.
- **Point clouds**: delete a frame, or all frames of a tag. **Ledgers**: delete them in the duel's build panel.

## Crash, reboot and resume

Trainings run detached from the server. When the machine crashes or reboots, start the server again:

- A training whose process ended without shutting down (no exit recorded by the launcher) is **interrupted**. A
  process id recorded before the last boot never counts as alive, even if the number was reused.
- If the server finds such trainings at startup, the **queue is on hold**: the Experiments page shows them with their
  newest checkpoint and offers **Resume and continue the queue** (the interrupted trainings go first) or **Continue
  the queue without resuming**. The queue can also be held by hand (Hold / Continue).
- **Restart** (any interrupted, failed or stopped managed experiment, e.g. one that failed before its first
  checkpoint): its run directory is kept aside as `run.<status>-<time>` next to it, and the experiment is a draft
  again with the same branch and code, so that its config can be edited before it is queued.
- **Resume** (any interrupted, failed or stopped managed experiment that has a checkpoint; refused if the code in the
  worktree changed since the run, because the checkpoint belongs to that code: restart or fork instead) queues it first with the newest complete checkpoint, passed as the adapter says (lightning-cli: `EXPMGR_RESUME`): the
  launcher takes the newest checkpoint of the run that loads (a crash can leave the last one half written), passes it
  as `ckpt_path`, keeps logging into its `version_N` directory (TensorBoard purges the events after it), and deletes
  the metrics logged after its step, which run again. Checkpoints are written at epoch ends, so up to one epoch is
  repeated.
  A W&B or MLflow logger continues its run there too: the run's id is made (W&B: `<group>-<name>-<random>`) or read
  (MLflow) at the first launch and kept in the run meta `external_runs`; an id in the config wins, and a Restart or a Fork
  gets a new one. The service keeps what was logged after the checkpoint, so the repeated steps are there twice. Another
  logger, or a run from before the ids were recorded, is left as configured; a resume says so in the log.

## Trainings on a host (ssh-host)

The server runs on Linux or macOS for this (a Windows server refuses `start --on`, see Platforms).

A host of `expmgr host` runs trainings. **Placement**: `expmgr start NAME --on ALIAS` (or the picker next to Queue on
the Experiments and the experiment page, or `expmgr place NAME ALIAS` for a draft or a queued one, which keeps its place
in the queue) stores where it runs in `options.placement`: `local`, a host's alias, or `any-remote` (the first free host,
in alias order, that is enabled and answers; a colab host only while its runtime runs). Without one it runs where it ran before (`experiments.executor`, which the
scheduler sets when it starts it). A resume continues on the host of its run and checkpoint; it cannot be placed
elsewhere. Jobs still run on this machine.

**Slots.** This machine runs one training at a time, a host as many as its `slots` (default 1; one N-GPU DDP run takes
one slot). Each tick starts the queue in order where the placement has a free slot: first in, first out within a
placement, and a busy host holds back only what is placed on it. One that waits for a job (see Locks) holds back the
later ones of its placement, but an `any-remote` one behind it may take that host's free slot meanwhile, so no slot
idles while something could run there. A host with `--disable` takes no new trainings (its
running ones go on); one that does not answer, or whose last check failed and that has not answered since, takes none
either until a check reaches it. The queue's hold stops every placement; a training outside of expmgr only this
machine's.

With several users in the queue (see A shared server for a team), `expmgr serve --queue-policy` says whose experiment
starts next. With one user, or none, every policy is the queue's order. By time and by turns a later experiment may
start before an earlier one of somebody else; within one user the order is the queue's, also after moving one or a resume,
which goes first. Experiments without an owner count as one user.

- `time` (the default): the user who used the least training time lately, then the first in the queue. The time is measured,
  not estimated: from the start of a training's preparation to its end, or until now if it still runs. It halves every 24
  hours, so yesterday's 10 hours count like 5 of today. With one slot, about 23 ablations of 20 minutes run between two
  trainings of 10 hours of somebody else. While it runs, a training counts as an hour at least, so that users who are level
  share the slots that are free at once. The time stays with whoever owned the experiment when it started, also after it
  was restarted, handed over or deleted. A training that ends while the server is down counts until the server is back.
- `turns`: the user with the fewest active trainings, then the one whose last start is longest ago, then the first in the
  queue. Whoever starts one falls behind everybody who waits, so the sweep of one user does not hold up the others. It
  counts starts, not their length: with one slot, a user with short trainings waits for a long one of every other user
  before each start.
- `fifo`: first in, first out, whoever they belong to.

None of them interrupts a training: a short one still waits for the one that runs.

The Hosts page shows each host's state (idle for how long, busy, unreachable, disabled), the GPU
utilization of its last answer (the polls of its runs, or the last check) and the last check, and changes it. Its add
dialog shows the `~/.ssh/config` entry a host needs, with the keys you have to choose from. For a host whose machine
expmgr can switch (a colab runtime, a plugin's machine) it shows that machine's state and starts and stops it.

```sh
expmgr host add gpu1 --workdir /nvme/expmgr --gpus 2 --build-env FORCE_CUDA=1   # Host gpu1 in ~/.ssh/config
expmgr host check gpu1                    # GPUs and their architecture (TORCH_CUDA_ARCH_LIST), uv, git, rsync, python3
expmgr start g/run --on gpu1 --wait
```

The host needs `git`, `python3`, `rsync` and `uv`, a POSIX login shell, and outbound access for `uv sync`; to build an
extension also its compilers (`g++`, for CUDA `nvcc`), and for the idle shutdown `sudo` without a password. This machine
needs `rsync`. The workdir is an absolute path of letters, digits and `/._-+@=,` (rsync and git take it unquoted;
`host add` refuses others). Below it the host holds:

```
repo.git                         the snapshot commits (refs/heads/exp/<group>/<name>), pushed with git over ssh
experiments/<group>/<name>/code  a worktree at the launch's commit; manifest worktree.link entries -> shared/<name>
experiments/<group>/<name>/run   the run directory (checkpoints stay here; a new run keeps the old one as run.<time>)
venvs/<lock>-py<X.Y>-<groups>    uv sync --frozen --no-install-project --python X.Y --group ...: X.Y of the server's
                                 interpreter, the groups of [train] uv_groups (without uv.lock: the host's python3)
ext/<build key>-sm<arch>-<env>   the [build] artifacts per source key, GPU architecture, lock and Python version
                                 (and a hash of the host's build env, when it has one)
pylib/<key>/expmgr               this server's Python package (launcher, logger, the agent remote.py)
shared/<name>                    what the links point to: put the host's .data-root.yaml or data streams here
```

- **Prepare** (status preparing, log in the local `run/build.log`): push, worktree, links, venv, the build (with the
  host's `--build-env` and `TORCH_CUDA_ARCH_LIST` from its check), the config with the server's paths replaced by the
  host's (run directory, worktree, repository → the worktree, the interpreter, the package). Every step finds what an
  earlier attempt left, so a start after a failure continues. While a step runs, the log shows its heading;
  the step's output follows when it ends. A step runs under `remote.py step`, which ends it with
  everything it started when the server's connection closes: at a Stop, when the server ends, or when the link drops. Lock
  files (`<name>/.expmgr-step.lock`, `<venv>.lock`, `<ext>.lock`) make the next preparation wait until it is gone. The last
  line of `build.log` says how a preparation without a training ended; the next one starts a new log. The Log tab
  shows it while no training of the latest attempt has written its own log, and next to the training's log after.
- **Launch**: `remote.py launch` starts the training detached under a supervisor that records its exit code, with the
  same `EXPMGR_*` variables as here (paths mapped), plus the host alias, driver and CUDA for the run meta `executor`.
  The variables go on stdin, never on the host's command line (`ps`); the launch record names them without values.
  A variable of `[env].pass` never overrides one the server sets. A fresh run keeps the host's earlier run directory
  as `run.<time>` (`run.<time>.<n>` within one second).
  With `--gpus N` the lightning-cli adapter adds `run/launch-overrides.yaml` as a second `--config`
  (`trainer.accelerator: gpu`, `devices: N`, `strategy: ddp` above 1); without it the config's own settings apply.
- **Monitor**: each tick one `remote.py status` per host for all its runs; when the store changed, a consistent
  snapshot on the host is brought into `run/.remote/metrics.db` (rsync) and renamed into `run/metrics.db`, and
  `run.log` grows by byte offset, so the pages, finalize and resume read the local run directory as for a local run.
  An exit code finishes the run as here; no launch record or a new boot of the host makes it interrupted. A host that
  does not answer keeps its runs running, shown as "host unreachable since" (`unreachable_since` in the API), until it
  answers again.
- **Stop** sends the same escalation through `remote.py stop` to the training's process group. **Checkpoints** are
  listed on the host; a render or ledger copies the one it needs into the same place of the local run directory.
  With the host gone (a stopped colab runtime) or not answering, it uses the copy pulled before.
- **Pulls** copy checkpoints (and with `tb` the adapter's `events` files) from the host into the same places of the
  local run directory: `expmgr pull NAME --ckpt last|best|all|<path> [--tb]`, the Download button of the checkpoint list,
  or `POST .../pull`. One pull per run at a time, in the background, rsync with `--partial-dir` at the host's
  `--bwlimit-kbps`; a file appears only whole. The intent is stored first, so a server restart finishes it. `last` is the
  newest complete entry other than the rolling one, `best` the other complete ones (Lightning's top-1). The option
  `ckpt_pull` sets the policy: `new` (default) pulls each new complete checkpoint during the run (the rolling one
  only with `restart_policy=restart-from-checkpoint`, which resumes from what is here), `end` only at the end,
  `none` never by itself. Under `new` and `end` the run is finalized only once its ended run was listed and last and
  best are here (or the listing or the pull failed for 10 min, logged). The checkpoint list says `where` each entry is: `remote`, `local` or `both`.
- **Resume anywhere**: with the host gone (removed or never answering), `expmgr resume NAME --on local`
  (`?on=local`) resumes from the newest pulled checkpoint on this machine; the run continues here, and its placement becomes `local`
  (a later restart does not go back to the old host).
- **Idle watchdog** (opt-in, `--idle-shutdown-min N`): prepare installs `remote.py watchdog` on the host (crontab, else a
  detached loop; stdlib only). It runs the host's `--shutdown-cmd` (default `sudo shutdown -h now`, which needs
  passwordless sudo) once no expmgr training ran for N minutes AND the server has not polled for `--idle-poll-hours`
  (default 2). **On many providers a shut-down machine is still billed** (disks, reserved instances, stopped-but-kept
  VMs): use the provider's own stop or delete command as `--shutdown-cmd` where that is what ends billing. Setting
  `--idle-shutdown-min 0` turns it off at the next prepare (its config, crontab line and loop go).
- A host with queued or running trainings cannot be removed. A host that does not answer is asked again after 15 s,
  then at doubling waits up to 5 min (every attempt may run your ProxyCommand), and from the start after an answer; it
  is logged once when it stops answering and once when it answers again. `host check` ends the wait when it reaches
  the host; a failed check (or `host set`) keeps it.

### Machines of a provider (plugins)

A host can be a machine that expmgr starts and stops: a cloud VM, or a computer behind a smart plug. There are three
levels, and each has every function of the one before:

1. **An ssh host.** Its address in `~/.ssh/config` and its power are your business.
2. **Your own commands.** A folder with a `plugin.toml` that names how to ask, start and stop.
3. **A plugin for a provider.** The same folder with a program that somebody wrote; you fill in its fields.

With level 2 or 3 expmgr starts and stops the machine (`expmgr host start|stop`), stops it when idle
(`--idle-shutdown-min`), follows its address when that changes, and starts it again for a run with
`restart_policy=restart-from-checkpoint`. Levels 2 and 3 need no new build or restart of the server:

```sh
expmgr plugin add ~/my-plug              # copies the folder into the server's state, prints what it runs
expmgr host add vm1 --workdir /data/expmgr --provider my-plug --set vm=trainer-1
expmgr plugin check my-plug              # asks for the state of its hosts' machines; starts nothing
expmgr host start vm1
expmgr plugin ls ; expmgr plugin update ~/my-plug ; expmgr plugin remove my-plug
```

`expmgr plugin` works only on the server's machine: a plugin runs with your rights and can cost money, so no request and
no repository can install one. Read it first. Changes of the folder take effect with `plugin update`. Give
`--state` and `--python` if the server was started with them. An installed plugin is a kind of its own in the add dialog
of the Hosts page, with its fields; the Edit dialog can also give one to an ssh host you have. Secrets stay with the provider's own tool (its
sign-in); expmgr stores the fields you set in its database and shows them, so put none there.

**Let your coding agent write it.** `expmgr plugin-spec` prints all that it needs, with an example to copy, and
`expmgr plugin test` checks the folder against a machine of yours before you install it. Neither needs a server, a
repository or anything but the binary. As a skill, the agent finds it by itself:
`mkdir -p .claude/skills/expmgr-plugin && expmgr plugin-spec > .claude/skills/expmgr-plugin/SKILL.md`; any other agent
can run the command, or get its output as a file.

```sh
expmgr plugin test ~/my-plug --set vm=trainer-1               # asks for its state; starts nothing
expmgr plugin test ~/my-plug --set vm=trainer-1 --start-stop  # starts and stops it for real (may cost money)
```

**Your own commands**, here for a VM behind a command `power`:

```toml
name = "my-plug"                    # lower-case letters, digits, - and _
protocol = 1

[commands]                          # exit code 0 = done; arguments, no shell
status = ["{plugin}/status.sh", "{vm}"]     # prints: running|stopped|starting|stopping|unknown [address]
start  = ["power", "on", "{vm}"]
stop   = ["power", "off", "{vm}"]

[fields]                            # what each host gives (--set vm=...)
vm = { label = "VM name", required = true, help = "as `power list` prints it" }   # help: what to enter, required

[machine]                           # the defaults
disk = "persistent"                 # or "ephemeral": a stop wipes it
guest_shutdown_ends_billing = false # true: the watchdog on the machine is installed too, for when the server is offline
```

`{plugin}` is the installed folder, `{python}` the server's interpreter.

**A program** has `command = ["{python}", "{plugin}/provider.py"]` instead of `[commands]`. It is called with `status`,
`start` or `stop` as its last argument, reads one JSON object on stdin and prints one on stdout (its stderr is shown in
errors):

```
status  {"protocol": 1, "machines": [{"id": "vm1", "fields": {"vm": "trainer-1"}}, ...]}    all hosts of the plugin at once
     -> {"machines": {"vm1": {"state": "running", "address": "203.0.113.7", "since": 1767312000, "details": {"type": "..."}}}}
start   {"protocol": 1, "machine": {"id": "vm1", "fields": {...}}}        also stop
     -> {"ok": true}
any  -> {"error": {"code": "capacity", "message": "..."}}                 also per machine in `status`
```

`address`, `since` (unix seconds) and `details` (shown as they are) are optional. `start` and `stop` may return before the
machine is there: expmgr asks `status` until it is. The codes decide what a recovery does: `capacity` is tried again
without limit, at pauses up to 10 min; `auth`, `quota` and `config` need you and fail at once; `busy`, `other` and a code
unknown here are tried 3 times.

- **What is not understood is unknown, never stopped**: a timeout (60 s for `status`), no JSON, another word. The run is
  not declared lost and the machine not forgotten; the error is on the host. A machine said to be `stopped` has lost its runs.
- **No command reaches a machine that is off.** After each start expmgr waits until ssh answers and the workdir, or the
  directory above it, exists (5 min at most; a disk may be mounted late). An empty mount point passes for the disk, so mount it
  without `nofail`: ssh comes up after it then.
- **The address** replaces `HostName` of the alias for ssh, rsync and git; user and key stay in `~/.ssh/config`. The host key is
  known by the alias, so a new address asks nothing. A machine that gets new host keys at each start needs
  `StrictHostKeyChecking no` and `UserKnownHostsFile /dev/null` in its entry.
- **Starts** happen only by `host start` or for a recovery. `host stop` refuses while trainings run there.
  `host rm` stops the machine first, and its provider and fields cannot change while it runs.
- **Idle stop** is done by the server, after N minutes without a training or a queued one. Before, it asks `nvidia-smi`
  for processes of others and waits while there are any. If the machine gives no answer, it is stopped. With the server
  offline nothing stops it, unless `guest_shutdown_ends_billing`.
- A stopped VM can still cost money, for its disks and a reserved address. expmgr does not delete machines.

The plugin for Google Cloud is in [plugins/gcp](plugins/gcp/README.md); it is also an example of the protocol.

### Colab hosts (`--kind colab`)

A Colab runtime as a host, started and stopped with the Colab CLI (`uv tool install google-colab-cli`, signed in):

```sh
expmgr host add colab1 --kind colab --session pf1 --gpu T4 --workdir /content/expmgr
expmgr host start colab1     # colab new -s pf1 --gpu T4 (billed per hour)
expmgr host stop colab1      # its R2 credentials deleted there, then colab stop -s pf1
```

The ssh alias stays yours, in `~/.ssh/config`:

```
Host colab1
    ProxyCommand ~/.local/bin/colab ssh --proxy-mode -s pf1 -i ~/.ssh/colab.pub
    User root
    IdentityFile ~/.ssh/colab
    IdentitiesOnly yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
```

The key is one Colab accepts: Ed25519 or ECDSA (its server refuses RSA), the `.pub` beside the private file, and without a
passphrase unless your ssh-agent holds it, since expmgr cannot type one. The add dialog of the Hosts page lists those
you have that Colab takes; `ssh-keygen -t ed25519 -f ~/.ssh/colab` makes one.

The alias is this entry's name, and its `-s` names the session of the host: a session is any name you choose. It cannot
change while its runtime runs, no two hosts share one, and removing a host stops its runtime first (it would go on,
billed and unseen). An alias whose entry names another session than the host is refused.

- **No runtime unasked.** The ProxyCommand creates a runtime for a missing session (billed). So expmgr asks the CLI
  (`colab sessions`, afresh) before every new connection to a colab host and opens none to a session that is not
  running; an open shared connection needs no check. A small window remains: a runtime that ends between that answer
  and the connect is created anew by it. A missing session means its runs are lost (not unreachable); an answer of the
  CLI that is not understood is an error, not "no sessions". Runtimes start only by `host start` (also the Hosts page)
  or by a recovery under the restart policy below. While `host stop` runs, no training is placed on the host, and it
  closes the shared connection after `colab stop`, so the next connection is checked again.
- **Everything on the runtime**: the environment and the extension are built per runtime (cold prepare about 8 min, then
  cached in /content until the runtime ends). The stream cache is `<workdir>/cache` (or `--stream-cache`): the
  adapter's `[adapter.stream]` keys (`streaming_cache_dir`, `streaming_cache_size`) are set in the host's config copy,
  sized to keep every chunk; each new runtime downloads the stream again. Checkpoints stay in the run directory there
  and come here by the pull policy (`ckpt_pull`, default `new`).
- **Recovery** (opt-in per experiment: `--option restart_policy=restart-from-checkpoint`, which needs `ckpt_pull`
  `new`): a lost run is queued first (with its end, in one transaction), and it resumes from the newest checkpoint
  pulled here (the rolling one included), uploaded to the new runtime. That checkpoint is chosen first: without one the run fails and no runtime
  is started. Then a new runtime is started for it (the policy is your consent to that spend; at most 3 recoveries
  without a new checkpoint in between); a failed `colab new` is tried again after a growing pause, 3 times at most, with its error on the experiment.
  **Pause**: `expmgr stop NAME`, then `expmgr host stop ALIAS`; later `expmgr host start ALIAS` and `expmgr resume NAME`,
  which uploads the newest checkpoint pulled here (a resume by hand starts no runtime, and is not one of the 3).
  Stop on a queued recovery leaves it interrupted; Stop while it waits for its runtime starts none, but a `colab new`
  already under way goes on to its end (killed, it could leave a billed runtime unseen): the idle stop below or
  `host stop` ends that runtime; Restart drops the recovery and its count. The store
  here is uploaded before the resume (the launcher truncates after the checkpoint's step), and the log here goes on
  after a marker line. A sync never replaces the store here by one that lacks its logged steps: it keeps it and says so
  on the experiment.
- **Idle stop**: `--idle-shutdown-min N` stops the runtime from this machine (`colab stop`) after N minutes without a
  training or a queued one for it; the on-host watchdog is off for colab hosts (a runtime cannot end its billing).
- The Hosts page shows the session (running for how long) and the account's compute units (`colab usage`, asked
  every minute) with Start/Stop buttons.
- One `colab ssh` connection at a time (a second gets HTTP 429): one master connection per host carries every ssh,
  rsync and git push. Uploads through the bridge run at about 2.2 MB/s; rsync resumes dropped transfers.

### R2 credentials for a host's stream

A training whose stream root (`[adapter.stream] root`, e.g. `streaming_data_root: s3://bucket/prefix`) is in R2 gets
read-only credentials for that prefix only, minted on this machine per prepare (Cloudflare's temporary access
credentials, 6 h, renewed at half their life while a run of that scope goes on; a failed renewal is tried again after a
minute). Each run directory names its scope (`.expmgr-r2-scope`, the key only), so only the scopes of runs that go on
are renewed; the host deletes the files of a scope an hour after it expired. The parent token never leaves this machine:

```sh
# 1. In Cloudflare (R2 > Manage R2 API Tokens): an Account R2 API token with Object Read on the bucket; note its Access Key ID (the parent)
# 2. An Account API token (Start from scratch > Start with an Account policy) with Workers R2 Storage > Edit, for the account
security add-generic-password -s expmgr-r2-mint -a <account_id>:<parent_access_key_id> -w   # prompts for token 2
```

Verified on 2026-12-22 against `temp-access-credentials` with `Account > Workers R2 Storage > Edit` (step-by-step: `map/processes/setup-r2-mint.md`).

On the host the credentials go on stdin into `<workdir>/.expmgr-secrets/r2-<hash>.json` (0600), read through an AWS
profile (`credential_process = cat …`, `endpoint_url`, `region = auto`); the training gets only `AWS_CONFIG_FILE` and
`AWS_PROFILE=expmgr-r2`. Without the Keychain item nothing is minted, the training gets none of these variables, and
the host's own AWS configuration applies (said in the build log).

A job on this machine gets the same profile, whose `credential_process` is the hidden command `expmgr r2-credentials`: it
mints when the AWS client asks, so again when they expire, and nothing secret is stored.

## CLI (JSON output; for scripts and agents)

```sh
expmgr init plain|torch|huggingface|jax|lightning   # the files of a new project, here; needs no server
expmgr ls                                   # table; --json for everything
expmgr show GROUP/NAME                      # experiments are addressed by their id <group>/<name>
expmgr new GROUP/NAME --from PARENT [--base REF | --fetch REF | --here [--untracked include|skip]] [--config overlay.yaml ...] [--description ...] [--option K=V ...] --wait
expmgr edit GROUP/NAME [--description ...] [--option K=V ...] [--archive|--unarchive] [--owner USER]   # K= removes an option; not while it runs; --owner "": nobody's
expmgr groups ; expmgr baseline GROUP/NAME [--clear]
expmgr config-diff GROUP/NAME [--against ID]  # changed values (default: against the group's baseline)
expmgr config NAME > f.yaml ; expmgr set-config NAME f.yaml ; expmgr validate NAME   # the file in its own format (YAML, JSON, TOML)
expmgr start NAME [--no-validate] [--ignore-external] [--wait] [--on ALIAS|local|any-remote]   # --on: where it runs (kept)
expmgr place NAME ALIAS|local|any-remote     # draft/queued: change where it runs (a queued one keeps its place)
expmgr rebase NAME [--onto REF] ; expmgr rebase --group GROUP   # draft/queued: move the base (default main)
expmgr stop NAME                            # running: the stop signal (SIGINT), SIGTERM after 120 s, SIGKILL 30 s later (again: SIGTERM now); preparing: no training starts; queued: back to draft (a queued resume or recovery: interrupted)
expmgr resume NAME [--on local]             # interrupted/failed/stopped: continue from the newest checkpoint (--on local: a pulled one, host gone)
expmgr pull NAME [--ckpt last|best|all|PATH] [--tb]   # a host's run: copy checkpoints (and event files) here in the background
expmgr restart NAME                         # interrupted/failed/stopped: start over (old run kept aside), back to draft
expmgr queue [NAME ...]                     # show / set the order
expmgr hold ; expmgr continue [--resume]    # hold the queue / continue it (--resume: the interrupted trainings first)
expmgr tags NAME ; expmgr scalars NAME --tags Metric/NDS/val,Loss/sum/val
expmgr log NAME [--build] ; expmgr diff NAME ; expmgr checkpoints NAME
expmgr render NAME --ckpt lightning_logs/version_0/checkpoints/last.ckpt [--indices "0 fd84203967684... random"] [--code WORKTREE]
                                            # indices, sample tokens or random (default: one random sample); --code: run in that worktree
expmgr import [RUN ...] ; expmgr jobs ; expmgr system ; expmgr reload
expmgr watch [--until KINDS] [--kinds KINDS] [--experiment ID] [--after ID] [--timeout S]   # events as JSON lines
expmgr job-cancel ID ; expmgr storage ; expmgr restore RUN ; expmgr group-new NAME
expmgr group-delete NAME [--with-run] [--yes CODE [--wait]]   # an empty group; else lists its experiments and the CODE that deletes exactly these
expmgr ledgers [NAME] ; expmgr ledger NAME --ckpt CKPT [--split val] [--frames 600] [--no-probes] [--code WORKTREE] [--wait]
expmgr pointclouds-delete NAME --tag TAG ; expmgr artifacts-delete NAME --media-type TYPE
expmgr view-spec                            # for a coding agent: how to log any data and show it with a custom view (needs no server)
expmgr plugin-spec                          # for a coding agent: how to write a plugin for a provider's machines (needs no server)
expmgr plugin test FOLDER --set FIELD=VALUE ... [--start-stop]   # check a plugin before it is installed (needs no server)
expmgr datasets [FAMILY/VERSION]           # dataset descriptors; one with its snapshots
expmgr datasets-refresh [--full] [--wait]  # run the project's describe command
expmgr job-kinds ; expmgr job-check KIND [--experiment ID] [--ckpt C] [--param N=V ...]
expmgr job-run KIND [--experiment ID] [--ckpt C] [--param N=V ...] [--wait] ; expmgr job-log ID [--tail BYTES]
expmgr pair [--label NAME] [--user NAME] ; expmgr devices ; expmgr revoke ID
expmgr login URL [CODE] ; expmgr logout URL   # use a server on another machine (see From another machine)
    # stop, resume, restart, rebase, set-config, edit, delete, group-delete, job-cancel, pointclouds-delete and artifacts-delete take --force: do it although it belongs to another user (on a server with admins only they can)
expmgr host add ALIAS --workdir /abs/path [--gpus N] [--slots N] [--build-env NAME=VALUE ...]   # a remote machine by its ~/.ssh/config alias (only the alias is stored)
expmgr host set ALIAS [--workdir /abs/path] [--gpus N | --clear-gpus] [--slots N] [--enable | --disable] [--build-env NAME=VALUE ... | --clear-build-env]   # change only what is given
    # add and set also take [--bwlimit-kbps N] [--idle-shutdown-min N] [--idle-poll-hours H] [--shutdown-cmd "ARGV"]; on set, 0 or "" goes back to the default (off)
expmgr host ls ; expmgr host check ALIAS ; expmgr host rm ALIAS   # rm stops a colab runtime or a plugin's machine first (--leave-runtime: not); check: GPUs, CUDA arch, nvcc, git, uv, python3, rsync, free disk
expmgr host add ALIAS --kind colab --session NAME [--gpu T4] [--stream-cache /abs] --workdir /content/expmgr   # set takes --session and --gpu too; --gpu "" forgets the GPU
expmgr host add ALIAS --provider PLUGIN --set FIELD=VALUE ... --workdir /abs/path   # a machine that a plugin starts and stops; set takes both too
expmgr host start ALIAS ; expmgr host stop ALIAS   # a colab host's runtime or a plugin's machine (start may be billed)
expmgr plugin add|update FOLDER ; expmgr plugin ls ; expmgr plugin check|remove NAME   # on the server's machine only
```

Hosts are reached with `ssh -o BatchMode=yes`; `ssh ALIAS true` must work without a prompt (key in ssh-agent). A dead
host fails within ~30 s (`ConnectTimeout=30`, enough for a proxied first connect such as Colab's; `ServerAliveInterval=15`,
`ServerAliveCountMax=4`). On Linux and macOS the connections are shared (ControlMaster, `ControlPersist=10m`; ssh, rsync
and git alike, and one master per host is opened under a lock, since a Colab runtime takes one connection only), with
their sockets in `$XDG_RUNTIME_DIR/expmgr-ssh/` on Linux and else in `/tmp/expmgr-<uid>/` (mode 0700, owned by you; a
socket path must stay under 104 bytes); Windows' OpenSSH has no connection sharing, so there every command opens its
own connection. The host's login shell gets one quoted command line, so it must be a POSIX shell (sh, bash, zsh). The
alias `local` is taken (the executor on this machine). Trainings run there with `start --on` (see "Trainings on a
host").

Options (`--option`, Overview → Options): `EXPMGR_VAL_SAMPLES`, `EXPMGR_TRAIN_PC_EVERY` and `EXPMGR_MAX_POINTS` are
deprecated and ignored (the launcher prints a note): frames are configured in the experiment's config, point-frustums:
`trainer.callbacks` → `point_frustums.logging.LogFrames` (`val_samples`, `train_every_n_steps`, `max_points`).

`EXPMGR_URL` / `EXPMGR_TOKEN` (its CLI key) point the CLI at another instance on this machine; for one elsewhere, log in.
`--wait` waits until the job ends (a job held by a data lock can wait for hours); `--wait-timeout SECONDS` (or
`EXPMGR_WAIT_TIMEOUT`) gives up earlier, leaving the job running. A server restart meanwhile is ridden out (up to
two minutes without a connection).

## For agents

Use the CLI (or the HTTP API it wraps) rather than editing files of other experiments:

- Create with `expmgr new GROUP/NAME --from PARENT --wait`; change code only inside that experiment's worktree
  (`expmgr show ID` → `worktree`) and the config through `set-config`; check `expmgr config-diff ID` (against the
  group's baseline) and `expmgr validate ID` before `start`.
- Read results with `expmgr scalars`/`tags` (validation metrics are logged every `check_val_every_n_epoch` epochs),
  progress and ETA with `expmgr show` (`progress`), failures with `expmgr log` (before the training started: `--build`).
- Do not stop or reorder experiments you did not start unless asked. A refusal "belongs to USER" is for the user to
  decide: `--force` only when asked to.
- Wait for what happens with `expmgr watch` instead of polling: `expmgr watch --until
  experiment.finished,experiment.failed,experiment.interrupted,job.failed` blocks until the first such event, prints
  it as one JSON line and exits (`--experiment ID` for one experiment, `--timeout S` gives up with exit code 3,
  `--after ID` catches up on what happened since an earlier event). Run it in the background: the wait costs nothing
  until something significant happens.

## HTTP API

All under `/api`, JSON unless noted. What would interrupt or destroy another user's experiment answers 423 with its owner
(`{error}`) unless the request has `?force=1`; on a server with admins everybody else gets 403, forced or not (see A
shared server for a team):

| Method | Path | |
|---|---|---|
| GET, POST | `/experiments` | list with progress and key metrics (`?archived=1`; `owner`: whose it is, or null; `metrics_error`: why they are missing, else null; `summary.<key>`: `{last, best, n, vs_baseline?}`, where `vs_baseline` is `{epoch, value, baseline}` at the last common epoch, 0-based, `{step, value, baseline}` if one of the two trains without epochs, or `{reason}` without a common one) / create: `{group, name, parent?, base_ref?, fetch?, config_files?, config_text?, description?, options?}` → `{name, job, commit}` (`fetch`: get `base_ref`, a branch, tag or full commit id, from the git remote first; `commit`: what was fetched, else null) |
| GET, PATCH, DELETE | `/experiments/{group}/{name}` | details (+ jobs, meta, `adapter`: the one stored at its start, null for one not started, `datasets`: the run's datasets resolved against the snapshots, null if not recorded, and `environment`: the run's environment and its changes from the group's baseline) / `{description?, archived?, options? (merged: only the keys named change, `null` removes one; `resume_from` and the launcher's paths are the server's), group? (imported runs), owner? ("": nobody's)}` / delete (`?run=1` with the run dir) |
| GET, PUT | `/experiments/{group}/{name}/config` | the complete config file (text; YAML, JSON or TOML) |
| GET, PUT | `/experiments/{group}/{name}/view` | the web UI's view settings (a JSON object the UI owns) |
| POST | `/experiments/{group}/{name}/validate` | validate the config → `{job}`, whose result is `{"valid": true \| false \| null}` (null: the adapter names no check) |
| POST | `/experiments/{group}/{name}/start` | queue it (`?validate=0`, `&ignore_external=1`, `&on=ALIAS`, `local` or `any-remote`: where it runs, kept) |
| POST | `/experiments/{group}/{name}/place` | `{on: ALIAS \| local \| any-remote}`: where a draft or queued one runs (`placement` in its JSON; `executor`: where it runs or ran) |
| POST | `/experiments/{group}/{name}/stop` | the adapter's stop signal (SIGINT), then SIGTERM and SIGKILL by age; preparing: ends the preparation, no training starts |
| POST | `/experiments/{group}/{name}/resume` | resume from the newest checkpoint (queued first) → `{checkpoint}`; `?on=local`: from the newest pulled checkpoint here (host gone) |
| POST | `/experiments/{group}/{name}/pull` | `{ckpt: last\|best\|all\|<path>, tb?}`: copy a host run's checkpoints (and event files) here in the background → `{queued, pull}` |
| POST | `/experiments/{group}/{name}/restart` | start over: the run is kept aside, the experiment is a draft again → `{old_run}` |
| POST | `/experiments/{group}/{name}/rebase` | `{onto?}`: move a draft's or queued experiment's branch onto the newest base |
| GET | `/experiments/{group}/{name}/diff` | the code diff against its base |
| GET | `/experiments/{group}/{name}/log` | the tail of the training's log, or of the preparation's (`?file=build`), of `?bytes=`; `logs`: which there are, `current`: the latest attempt's |
| GET | `/experiments/{group}/{name}/tags` | the logged scalar tags with their newest value and the better direction, if the run logged it |
| GET | `/experiments/{group}/{name}/scalars` | `?tags=a,b&max_points=` |
| GET | `/experiments/{group}/{name}/events` | the run's events (launched, validations, exceptions, ...) |
| GET | `/experiments/{group}/{name}/checkpoints` | its checkpoint entries (path, bytes, modified, step, complete, `where`: remote/local/both, `pulling`) |
| GET, DELETE | `/experiments/{group}/{name}/pointclouds` | the point cloud frames / delete those of `?tag=` |
| DELETE | `/experiments/{group}/{name}/pointclouds/{id}` | delete one frame |
| GET | `/experiments/{group}/{name}/pointclouds/{id}/points` | its points (zlib, `Content-Encoding: deflate`) |
| GET | `/experiments/{group}/{name}/pointclouds/{id}/boxes` | its boxes |
| GET | `/experiments/{group}/{name}/images` | imported TensorBoard images |
| GET | `/experiments/{group}/{name}/images/{id}` | one image |
| GET, DELETE | `/experiments/{group}/{name}/artifacts` | the run's artifacts: `{types: {media type: count}, skipped, artifacts: [{id, media_type, key, step, wall_time, meta, bytes}]}`, the newest steps first (`?media_type=a,b&limit=`, at most 2000; `skipped`: the last one left out for its size, and how many, else null) / delete those of `?media_type=` |
| GET, DELETE | `/experiments/{group}/{name}/artifacts/{id}` | its bytes, always as an `application/octet-stream` download (`X-Expmgr-Media-Type`: its media type) / delete it |
| GET | `/views` | the project's custom views: `[{id, title, media_types, supports_compare, error}]` (a broken one: `id` and `error` only) |
| GET | `/views/{id}/document` | a view's document, in a sandbox by its headers |
| POST | `/experiments/{group}/{name}/render` | `{ckpt, indices? (dataset indices, sample tokens or `random`; empty: one random sample), split?, code? (the worktree to run with)}` → `{job}` |
| GET | `/experiments/{group}/{name}/render-info` | the default code of renders and ledgers: `{code, main (the main checkout), jobs: {"frames/v1" / "ledger/v1": {lacks (what `code` lacks to run it, null: nothing), worktrees (the others that can)}}, data (where they read the data of a run that trained from a bucket, else null: {source: "local", root, uri}, {source: "bucket", root, bytes: {split: n}} or {source: null, root, error})}` |
| GET, POST | `/experiments/{group}/{name}/ledgers` | object ledgers / `{ckpt, split?, frames? (600), probes? (true), code? (the worktree to run with)}` → `{job}` |
| GET, DELETE | `/experiments/{group}/{name}/ledgers/{file}` | objects and detections (centres; `level` if the ledger has it) as columns / delete it |
| GET | `/experiments/{group}/{name}/ledgers/{file}/frames/{idx}` | one frame's boxes |
| GET | `/experiments/{group}/{name}/ledgers/{file}/frames/{idx}/points` | its points (deflate) |
| GET | `/experiments/{group}/{name}/config-from` | a config to start from, `?source=ID` or `?file=PATH` (in the repository; output paths rewritten; not saved); refused if what it starts from is in another format than its config |
| GET | `/experiments/{group}/{name}/config-docs` | parameter descriptions `{path: text}` |
| POST | `/config-tree` | `{id, text?, against?}` → the foldable diff tree of the experiment's config, or of `text` in its format; `logged`: these are configs that the runs logged, not their files |
| GET | `/config-table` | `?names=a,b`: the keys in which these configs differ, `{rows: [{path, values: {ID: value}}], errors: {ID: reason}}` (an experiment without the key is missing in `values`, one whose config cannot be read is in `errors`); `logged` as above |
| GET | `/ledgers` | the ledgers of all experiments |
| GET | `/camera-file` | a camera image a ledger frame names (`?path=`, below a `[[file_roots]]` entry that allows it) |
| POST | `/submissions` | create an experiment from a client's code: `?request=` (JSON as for `POST /experiments`) `&commit=` (its full id), the body a git bundle whose only head it is, or empty if the server has the commit → `{name, job, commit}`; 413: too large |
| POST | `/submissions/known` | `{commits: [full ids]}` → `{known (those the server has), max_bytes}`: what the bundle can leave out |
| GET, POST | `/groups` | groups / `{name, description?}` |
| PATCH, DELETE | `/groups/{group}` | `{baseline?: ID or "", description?}` / delete an empty group |
| GET, POST | `/groups/{group}/deletion` | what deleting the group with its experiments takes: `{experiments, frees, frees_with_run, refusals, affected, confirm, deleting}` (`deleting`: the job that does it now) / `{confirm, with_run?}`: delete exactly what `confirm` was given for → `{job}`, whose `result` is `{group_deleted, deleted, failed, left}` |
| POST | `/groups/{group}/rebase` | rebase the group's drafts and queued experiments |
| GET | `/storage` | sizes per experiment, ignored legacy runs, free disk |
| DELETE | `/ignored-runs/{run}` | import a removed legacy run again |
| PUT | `/queue` | `{order: [all queued names]}` |
| POST, DELETE | `/queue/hold` | hold the queue / continue it (`?resume=1`: resume the interrupted trainings of the hold first) |
| GET, POST | `/jobs` | creation, validation, rendering, ledgers, import, manifest jobs (`?experiment=`; `progress` while running) / `{kind, experiment?, ckpt?, params}` → `{job}` (a job of the manifest; its check must pass) |
| GET | `/jobs/{id}` | one job with its `spec` |
| GET | `/jobs/{id}/log` | the tail of a job's log (`?tail=`, also while it runs) |
| POST | `/jobs/{id}/cancel` | cancel a detached job: a waiting one never starts, a running one gets SIGTERM, its process group SIGKILL after `kill_after_s`; `out` and `out.partial` are removed → `{status: cancelled \| stopping}` |
| GET | `/job-kinds` | the manifest's `[[jobs]]` |
| POST | `/job-kinds/{kind}/check` | `{experiment?, ckpt?, params}` → the check result (a dry run) with `blocked_by` (the locks it would wait for) and `disk_check` |
| POST | `/import` | `{runs?, if_changed?}` |
| GET | `/datasets` | the dataset descriptors (per copy and split: items, fingerprint, the whole split; `locks`: the jobs that write the copy; invalid ones with `error`) |
| POST | `/datasets/refresh` | run `[datasets].describe` (job `datasets.describe`, `?full=1`) → `{job}` |
| GET | `/datasets/{family}/{version}` | one descriptor with its `snapshots` and the `runs` that trained on it (name, stream, splits) |
| GET, POST | `/hosts` | the hosts with their last check (`cuda_arch`, `last_seen`, `last_status`), `slots`, `enabled`, the cost keys, and now: `unreachable_since`, `running`, `queued`, `idle_since`, `gpus_now` and `answered_at` (the last poll's GPUs with `utilization`), and for a colab host `colab: {session_running, running_since, usage, asked_at, error}`, for one of a plugin `provider`, `provider_fields`, `machine: {state, since, details, disk, offline_stop, note, error}` / `{alias, provider?, provider_fields?, workdir, gpus?, slots?, build_env?, bwlimit_kbps?, idle_shutdown_min?, idle_poll_hours?, shutdown_cmd?, kind?, colab_session?, colab_gpu?, stream_cache?}` |
| PATCH, DELETE | `/hosts/{alias}` | `{workdir?, gpus?, slots?, enabled?, build_env?, bwlimit_kbps?, idle_shutdown_min?, idle_poll_hours?, shutdown_cmd?, provider?, provider_fields?}` (only those named change; the last two not while the machine runs; `gpus: null` and a null transfer key clear it; `build_env` replaces the set) / remove it (refused while trainings are queued for it or run there); DELETE stops the host's machine first, a colab runtime or a plugin's (`?leave_runtime=true`: not), `{ok, runtime_stopped}` |
| GET | `/ssh-entries` | the entries of this machine's `~/.ssh/config` for the add dialog: `{entries: [{alias, colab_session}], keys: [{path, colab}]}` (`keys`: the key pairs there and in its directories, `colab` if Colab accepts one), nothing else of the file (not the entries of an `Include`) |
| POST | `/hosts/{alias}/check` | probe it over ssh in one round trip and record the result; unreachable: 502 with the fix, the error kept as `last_status` |
| POST | `/hosts/{alias}/start` | start the machine: a colab host's runtime (`colab new`, billed; `{started, session}`) or the one of a plugin (`{started}`, once it runs) |
| POST | `/hosts/{alias}/stop` | delete the secrets there (the R2 credentials), stop the machine (a colab runtime, or by the plugin); refused while trainings run on it; `{stopped}` |
| GET | `/plugins` | the installed plugins: `{name, version, dir, runs, machine, fields}`, or `{name, error}` of one that cannot be read; installing is the CLI's alone |
| GET | `/system` | trainings outside of expmgr, versions, disk, the queue (`queue_owners`: `{ID: owner}` of those that have one; `queue_policy`: `time`, `turns` or `fifo`) |
| GET | `/events` | the event feed: `?after=ID&kinds=a,b&experiment=&wait=S&limit=` → `{events, last}` (long polling: waits up to `wait` s, at most 120, for a matching event; `last` is the `after` of the next request) |
| POST | `/reload` | read `expmgr.toml` again |
| GET | `/refs` | branches and commits to create from |
| GET | `/config-files` | the config files of the repository in the format of the base config |
| GET | `/compare` | `?names=a,b&tags=x,y&max_points=&time=`: per run `{steps_per_epoch, without_epochs, time_from, series: {tag: [[step, wall_time, value, elapsed], ...]}}`; `elapsed` (with `time=true`, else null): seconds trained (null without a usable wall time), counted from `time_from`: `launch`, `first_point` or null |
| GET | `/environments` | `?names=a,b`: per run Python, platform, key packages, lock, the number of packages and the `changes` from the first recorded run (`against`); null: not recorded |
| POST | `/pair` | `{label?, user?}` → `{code, user, expires, urls, qr_svg, qr_text}` (only from this machine) |
| GET | `/sessions` | paired devices and the CLI key, each with its `user`; `user`: who asks, `admin`: whether as an admin (`serve --admin`) |
| DELETE | `/sessions/{id}` | end a device's session |

A test (`every_api_route_is_documented_and_guarded`) compares this table with the router.

## Layout

```
tools/expmgr/
  src/        server: api/ (HTTP, one module per area: experiments, rundata, analysis, jobs, groups, hosts, queue, system, access, assets), auth.rs (pairing, sessions, networks), users.rs (names, the guard for another user's experiment), app/ (one module per area: create, submit, queue, fair (whose turn it is), lifecycle, rebase, extcache, legacy, analysis, storage, group_delete), jobs/ (detached jobs; runner.rs: the runner), locks.rs (locks, disk check), datasets.rs (dataset descriptors), environment.rs (what two runs' environments differ in), executor/ (where processes run: local/, ssh_host/), ssh.rs (transport: an argv on a host, over ssh or locally), hosts.rs (hosts, `host check`), db.rs (central DB, groups), configtree.rs (config diff tree, table of several configs), configformat.rs (YAML, JSON, TOML: reading and editing in place), metrics.rs (run stores,
              progress/ETA), summary.rs (key metrics, comparison with the baseline), charts.rs (`[[charts]]`), artifacts.rs and views.rs (artifacts and the project's views of them), git.rs (worktrees, snapshot), procs/ (processes: unix.rs, windows.rs), cli.rs and cli/ (init.rs, login.rs, submit.rs, ...), main.rs
  templates/  a project per framework: what `expmgr init` writes (embedded into the binary)
  schema/     dataset-1.json (the dataset descriptor, expmgr.dataset/1)
  view-spec/  SKILL.md (what `expmgr view-spec` prints), heatmap.py and heatmap/ (its example)
  plugin-spec/  SKILL.md (what `expmgr plugin-spec` prints) and cloud/ (its example)
  web/        the UI (plain HTML/JS: ES modules in web/js, one per page, entry main.js; viewclient.js: the bridge in a custom view; embedded into the binary; EXPMGR_WEB_DIR=web serves it from disk)
  python/expmgr/  store.py (SQLite schema), record.py (`expmgr.run`: what a training reports, in any framework), plain.py (any config as JSON values), huggingface.py (`Trainer` callback), artifacts.py (what an artifact may be, its limits), rundata.py (the datasets a run trains on), lightning.py (logger, callback), launch.py, external_runs.py (ids of W&B and MLflow
              runs), environment.py (the environment of a launch), importer.py (TensorBoard events),
              pointcloud.py (frame encoding), configdocs.py (parameter descriptions), job.py (progress and result of a job), remote.py (agent
              on a remote host, stdlib only: launch, status, snapshot, stop, ckpts)
  dev/        browser.py (headless Chrome over CDP: screenshots, phone emulation, touch), ui_check.py
training_logs/expmgr/        expmgr.db (and its expmgr.db.auto-backup-*), cli-key, ext/ (compiled extension per csrc version), imported/<run>/metrics.db, uploads/ (submissions while they are checked)
training_logs/experiments/<group>/<name>/{code,run}   (config: code/experiments/<group>/<name>/config.yaml)
```

The compiled extension (`point_frustums/_C*.so`) of a new worktree comes from a cache keyed by the git hashes of
`point_frustums/ops/csrc` and `setup.py`; if the sources changed it is built at start (`run/build.log`). All three
are `[build]` in `expmgr.toml`.

## Tests

```sh
cargo test                                               # unit tests + end-to-end lifecycle with a toy model + ssh_host (a host over the Local transport)
../../.venv/bin/python -m pytest python/tests            # store, encoding, launcher end to end, importer, templates (those whose libraries are installed; CI runs all)
python dev/ui_check.py http://127.0.0.1:8770 "$(cat ../../training_logs/expmgr/cli-key)" /tmp/shots   # every page, phone + desktop, fails on JS errors and on cards or tables cut off or squeezed
cargo test --test lifecycle -- --ignored web_pages       # the same against a test server with a finished toy run (needs Chrome; CI)
cargo test --test group_delete -- --ignored web_pages    # the dialog that deletes a group (needs Chrome; CI)
```
