//! The experiment lifecycle: create (worktree, branch, config), validate, start (queue), the scheduler that launches
//! the next queued experiment, monitoring, stopping, deleting; importing legacy runs; rendering point clouds.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::adapter::Adapter;
use crate::db::{Db, Experiment, Status, now, split_id, validate_name};
use crate::executor::{BuildSpec, Executor, Executors, Handle, LaunchSpec, LocalExecutor, ProcSpec, RunState, Signal, step_argv};
use crate::manifest::Manifest;
use crate::procs::{self, Output};
use crate::settings::Settings;
use crate::users::Actor;
use crate::{git, metrics};


mod configs;
mod create;
mod submit;
mod queue;
mod fair;
pub use fair::QueuePolicy;
mod lifecycle;
mod preparation;
mod rebase;
mod extcache;
mod legacy;
mod analysis;
mod storage;
mod group_delete;
mod runs;
mod ckpts;
mod hosts;
mod pull;
mod colab;
mod recovery;
pub use hosts::{ANY_REMOTE, placement_of};

pub use create::{CreateRequest, check_client_options, check_policies};
pub use legacy::IGNORED_RUNS;
pub use lifecycle::run_record;
pub use runs::RestartPolicy;
pub use pull::PullPolicy;
pub use ckpts::Listing;
pub(crate) use runs::FinalSync;
pub(crate) use runs::{build_log, run_log};
pub use storage::tree_size;
pub use submit::BUNDLE;
pub use group_delete::group_deletion_job;

pub const SNAPSHOT_MESSAGE: &str = "expmgr: snapshot at start of experiment";

/// Cached progress for one metrics store, with the timestamp it was computed at for TTL expiry
pub(super) struct CachedProgress {
    pub(super) stamp: u128,
    pub(super) alive: Option<bool>,
    pub(super) cached_at: f64,
    pub(super) progress: metrics::Progress,
}

pub struct App {
    pub settings: Settings,
    /// The project manifest in effect (re-read by POST /reload)
    manifest: RwLock<Arc<Manifest>>,
    pub db: Mutex<Db>,
    pub auth: crate::auth::Auth,
    /// Where trainings and jobs run, by the id stored with each (`local`: this machine)
    pub(crate) executors: Executors,
    /// The last state the executor reported per active experiment (the API reads it instead of asking the executor)
    run_states: Mutex<HashMap<String, RunState>>,
    /// The checkpoint listing per run (the API reads it instead of waiting on the executor)
    ckpts: ckpts::CkptCache,
    /// Pulls of runs elsewhere: their workers, and what a running run's last listing found
    pulls: pull::Pulls,
    /// `base_behind` per (base commit, base ref), with the branch refs' stamp it was counted at (see `refs_stamp`)
    behind_cache: Mutex<HashMap<(String, String), (Vec<f64>, Option<Value>)>>,
    /// Stopping trainings: how far the stop signals went (0 SIGINT, 1 SIGTERM, 2 SIGKILL). Only a memo against sending
    /// one twice; the stage itself follows from `stop_requested_at`, so a restart continues where it was
    stop_sent: Mutex<HashMap<String, usize>>,
    /// Experiments with a creation, validation, preparation or deletion in flight
    busy: Mutex<HashSet<String>>,
    /// Per host alias, what its executors share (its runs' watch, the backoff while it does not answer)
    host_states: Mutex<HashMap<String, Arc<crate::executor::ssh_host::HostState>>>,
    wake: tokio::sync::Notify,
    /// A stop was requested (the DB says for which experiment): wakes the preparations
    stop_asked: tokio::sync::Notify,
    last_reimport: Mutex<f64>,
    /// Legacy runs that were training at the last re-import (imported once more when they end)
    last_running: Mutex<HashSet<String>>,
    /// One import at a time (overlapping imports of the same run would write the same files)
    import_lock: tokio::sync::Mutex<()>,
    /// Cache of progress per metrics store path, with stamp, alive flag and computation time
    progress_cache: Mutex<HashMap<String, CachedProgress>>,
    /// Cache of each run's `datasets` meta entry per metrics store: path -> (db+WAL stamp, datasets value)
    pub(crate) run_datasets_cache: Mutex<HashMap<String, (crate::datasets::MetricsStamp, Option<Value>)>>,
    /// Detached jobs (jobs/) whose start is in flight (they hold their slot)
    pub(crate) job_starting: Mutex<HashSet<i64>>,
    /// Serializes the synchronous gate + reserve / post-check spec update in `jobs/runner.rs` (never held across `.await`)
    pub(crate) job_gate_lock: Mutex<()>,
    /// Jobs whose slot is free but the pre-start hook said wait: the reason
    pub(crate) job_waiting: Mutex<HashMap<i64, String>>,
    pub(crate) pre_start: RwLock<Vec<crate::jobs::PreStartHook>>,
    pub(crate) job_wake: tokio::sync::Notify,
    /// The queue head and why it waits (a job writes what it reads: locks.rs)
    queue_waiting: Mutex<Option<(String, String)>>,
    /// What the Colab CLI said of the colab hosts' sessions and the account (the Hosts page reads it)
    colab: colab::ColabView,
}

/// A list of paths in the platform's PATH form (`:`-separated on Unix, `;` on Windows)
fn path_list(paths: &[&Path]) -> String {
    std::env::join_paths(paths).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|_| {
        paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(if cfg!(windows) { ";" } else { ":" })
    })
}

fn s(v: impl Into<String>) -> rusqlite::types::Value {
    rusqlite::types::Value::Text(v.into())
}

fn f(v: f64) -> rusqlite::types::Value {
    rusqlite::types::Value::Real(v)
}

fn null() -> rusqlite::types::Value {
    rusqlite::types::Value::Null
}

/// The scheduler state key of the queue hold (see Db::state)
pub const QUEUE_HOLD: &str = "queue_hold";

fn busy_message(name: &str) -> String {
    format!("{name} is busy (creation, validation, preparation or deletion in progress); wait for its end")
}

pub(crate) struct BusyGuard<'a> {
    app: &'a App,
    name: String,
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.app.busy.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.name);
    }
}

/// A busy mark moved into a background task: released when the task ends, also if it panics
pub(super) struct TaskBusy {
    app: Arc<App>,
    name: String,
}

impl Drop for TaskBusy {
    fn drop(&mut self) {
        self.app.busy.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.name);
    }
}

impl App {
    pub fn new(settings: Settings) -> Result<Arc<Self>> {
        Self::with_executors(settings, vec![])
    }

    /// With executors besides the local one (one named `local` replaces it)
    pub fn with_executors(settings: Settings, extra: Vec<Arc<dyn Executor>>) -> Result<Arc<Self>> {
        std::fs::create_dir_all(&settings.state)?;
        std::fs::create_dir_all(&settings.experiments)?;
        let db = Db::open(&settings.db_path())?;
        // One executor per host, then the given ones (a test's executor may stand in for a host)
        let mut host_states = HashMap::new();
        let mut hosts = vec![];
        for h in db.hosts()? {
            let state: Arc<crate::executor::ssh_host::HostState> = Arc::default();
            host_states.insert(h.alias.clone(), state.clone());
            hosts.push(crate::executor::ssh_host::for_host(&h, &settings, state));
        }
        let executors = Executors::new(Arc::new(LocalExecutor::new(settings.caffeinate)), hosts.into_iter().chain(extra).collect());
        db.fail_orphaned_jobs()?;
        // Submissions the previous server was receiving
        let _ = std::fs::remove_dir_all(settings.uploads_dir());
        // Creations/validations of a previous server process will not finish (preparations: see recover)
        for e in db.with_status(Status::Creating)? {
            db.update(&e.name, &[("status", s("error")), ("error", s("server restarted during creation"))])?
        }
        // Before anything can reload an edited manifest; a preview acts on no run and writes nothing for them
        if !settings.read_only {
            let pinned = db.pin_adapters(&serde_json::to_string(&settings.manifest.adapter)?)?;
            if pinned > 0 {
                tracing::info!("{pinned} runs from before the adapter was stored with each keep the present [adapter] of {}", crate::manifest::FILE);
            }
        }
        let auth = crate::auth::Auth::open(&settings.db_path())?;
        auth.ensure_cli_key(&settings.cli_key_path())?;
        auth.name_cli_key(settings.user.as_deref())?;
        let app = Arc::new(Self {
            manifest: RwLock::new(Arc::new(settings.manifest.clone())),
            settings,
            db: Mutex::new(db),
            auth,
            executors,
            run_states: Mutex::new(HashMap::new()),
            ckpts: Default::default(),
            pulls: Default::default(),
            behind_cache: Mutex::new(HashMap::new()),
            stop_sent: Mutex::new(HashMap::new()),
            busy: Mutex::new(HashSet::new()),
            host_states: Mutex::new(host_states),
            wake: tokio::sync::Notify::new(),
            stop_asked: tokio::sync::Notify::new(),
            last_reimport: Mutex::new(0.0),
            last_running: Mutex::new(HashSet::new()),
            import_lock: tokio::sync::Mutex::new(()),
            progress_cache: Mutex::new(HashMap::new()),
            run_datasets_cache: Mutex::new(HashMap::new()),
            job_starting: Mutex::new(HashSet::new()),
            job_gate_lock: Mutex::new(()),
            job_waiting: Mutex::new(HashMap::new()),
            pre_start: RwLock::new(vec![]),
            job_wake: tokio::sync::Notify::new(),
            queue_waiting: Mutex::new(None),
            colab: Default::default(),
        });
        app.add_pre_start_hook(crate::locks::hook(&app));
        Ok(app)
    }

    pub fn db(&self) -> std::sync::MutexGuard<'_, Db> {
        self.db.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, name: &str) -> Result<Experiment> {
        self.db().must_get(name)
    }

    pub(super) fn mark_busy_for_task(self: &Arc<Self>, name: &str) -> Result<TaskBusy> {
        if !self.busy.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string()) {
            bail!(busy_message(name));
        }
        Ok(TaskBusy { app: self.clone(), name: name.to_string() })
    }

    pub(crate) fn mark_busy(&self, name: &str) -> Result<BusyGuard<'_>> {
        if !self.busy.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string()) {
            bail!(busy_message(name));
        }
        Ok(BusyGuard { app: self, name: name.to_string() })
    }

    pub fn is_busy(&self, name: &str) -> bool {
        self.busy.lock().unwrap_or_else(|e| e.into_inner()).contains(name)
    }

    pub fn manifest(&self) -> Arc<Manifest> {
        self.manifest.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The adapter of an experiment's run: the one it started with, whatever the manifest says since; the manifest's for
    /// one without a run of its own (not started yet, imported). A stored one that cannot be read is an error, never
    /// the manifest's: another checkpoint rule or stop signal could lose what was trained
    pub(crate) fn adapter_of(&self, e: &Experiment) -> Result<Adapter> {
        let Some(stored) = &e.adapter else { return Ok(self.manifest().adapter.clone()) };
        Adapter::from_stored(stored).with_context(|| {
            format!("{0}: the adapter stored at its start cannot be read; use the expmgr version that started it, or train it \
                     from the beginning with the present one (expmgr restart {0})", e.name)
        })
    }

    /// Read the manifest again. The [project] paths (python, state, experiments) are resolved once at start: a change
    /// there needs a restart, which the result says
    pub fn reload_manifest(&self) -> Result<Value> {
        let new = Manifest::load(&self.settings.repo)?;
        let paths = |p: &crate::manifest::Project| (p.python.clone(), p.state.clone(), p.experiments.clone());
        let restart = paths(&self.manifest().project) != paths(&new.project);
        *self.manifest.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(new);
        Ok(json!({"reloaded": true, "restart_needed": restart}))
    }

    /// The variables of the server's environment that child processes get: all, or BASE_ENV and `[env].pass`
    pub(crate) fn env_pass(&self) -> Option<Vec<String>> {
        let pass = self.manifest().env.pass.clone()?;
        Some(crate::manifest::BASE_ENV.iter().map(|s| s.to_string()).chain(pass).collect())
    }

    pub(crate) fn python_env(&self, worktree: &Path, run_dir: Option<&Path>) -> Vec<(&'static str, String)> {
        let mut env = vec![
            ("PYTHONPATH", path_list(&[worktree, &self.settings.pylib])),
            ("PYTHONUNBUFFERED", "1".to_string()),
            // The main checkout (its untracked files locate the data, e.g. the camera images)
            ("EXPMGR_REPO", self.settings.repo.display().to_string()),
        ];
        if let Some(run) = run_dir {
            env.push(("EXPMGR_RUN_DIR", run.display().to_string()));
        }
        env
    }

    /// The placeholders every adapter command knows
    fn adapter_vars(&self, worktree: &Path) -> HashMap<String, String> {
        HashMap::from([
            ("python".to_string(), self.settings.python.display().to_string()),
            ("module".into(), self.manifest().train.module.clone()),
            ("worktree".into(), worktree.display().to_string()),
        ])
    }

    /// Resolve config files with the adapter's resolver, in order, on top of the base config: the complete config
    /// (stdout), or why it is invalid (stderr). Without a resolver a single file is taken as given
    async fn resolve_config(&self, worktree: &Path, files: &[&str]) -> Result<Output> {
        let m = self.manifest();
        let all: Vec<&str> = std::iter::once(m.train.base_config.as_str()).chain(files.iter().copied()).collect();
        let Some(argv) = m.adapter.resolve_argv(&self.adapter_vars(worktree), &all)? else {
            let [file] = all[..] else {
                bail!("the adapter has no config resolver ([adapter].resolve), so configs cannot be combined: start from \
                       one config file, another experiment's config or a config text")
            };
            let text = std::fs::read_to_string(worktree.join(file)).with_context(|| format!("read the config {file}"))?;
            return Ok(Output { ok: true, code: Some(0), stdout: text, stderr: String::new() });
        };
        self.run_in(worktree, &argv).await
    }

    /// Run a command of the adapter in a worktree
    async fn run_in(&self, worktree: &Path, argv: &[String]) -> Result<Output> {
        let env = self.python_env(worktree, None);
        let args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
        procs::run_with(&argv[0], &args, worktree, &env, self.env_pass().as_deref()).await
    }

    async fn python(&self, worktree: &Path, args: &[&str]) -> Result<Output> {
        let env = self.python_env(worktree, None);
        let python = self.settings.python.to_string_lossy().to_string();
        let mut all = vec!["-P"];
        all.extend_from_slice(args);
        procs::run_with(&python, &all, worktree, &env, self.env_pass().as_deref()).await
    }
}
