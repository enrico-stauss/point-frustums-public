//! The experiment lifecycle: create (worktree, branch, config), validate, start (queue), the scheduler that launches
//! the next queued experiment, monitoring, stopping, deleting; importing legacy runs; rendering point clouds.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::db::{Db, Experiment, Status, now, split_id, validate_name};
use crate::executor::{Executor, Handle, LaunchSpec, LocalExecutor, ProcSpec, RunState};
use crate::manifest::Manifest;
use crate::procs::{self, Output};
use crate::settings::Settings;
use crate::{git, metrics};

pub const SNAPSHOT_MESSAGE: &str = "expmgr: snapshot at start of experiment";

pub struct App {
    pub settings: Settings,
    /// The project manifest in effect (re-read by POST /reload)
    manifest: RwLock<Arc<Manifest>>,
    pub db: Mutex<Db>,
    pub auth: crate::auth::Auth,
    /// Where trainings run (this machine)
    executor: Arc<dyn Executor>,
    /// The last state the executor reported per active experiment (the API reads it instead of asking the executor)
    run_states: Mutex<HashMap<String, RunState>>,
    /// Experiments whose process is monitored by a task of this server (others are adopted: polled by pid)
    owned: Mutex<HashSet<String>>,
    /// Experiments with a creation, validation or preparation in flight
    busy: Mutex<HashSet<String>>,
    wake: tokio::sync::Notify,
    last_reimport: Mutex<f64>,
    /// Legacy runs that were training at the last re-import (imported once more when they end)
    last_running: Mutex<HashSet<String>>,
    /// One import at a time (overlapping imports of the same run would write the same files)
    import_lock: tokio::sync::Mutex<()>,
    /// Cache of progress per metrics store: (mtime of the store and its WAL, alive) -> progress
    progress_cache: Mutex<HashMap<String, ((u128, Option<bool>), metrics::Progress)>>,
    /// Cancellable jobs (render, ledger) in flight: the pid of their process group once it runs
    job_procs: Mutex<HashMap<i64, Option<i64>>>,
    /// Jobs cancelled while in flight
    cancelled_jobs: Mutex<HashSet<i64>>,
    /// Jobs in flight: when they got their slot and started running (a job may wait for its slot first)
    job_started: Mutex<HashMap<i64, f64>>,
    /// Jobs whose progress is the number of frames in a partial ledger: (the .partial file, the frames in total)
    job_frames: Mutex<HashMap<i64, (PathBuf, u32)>>,
}

#[derive(Deserialize, Debug, Default)]
pub struct CreateRequest {
    /// The name within the group
    pub name: String,
    /// The group (default: the parent's, else `default`)
    pub group: Option<String>,
    #[serde(default)]
    pub description: String,
    /// Fork: base the branch on this experiment (its snapshot, or its branch and uncommitted changes) and copy its
    /// config; for an imported run only the config is taken
    pub parent: Option<String>,
    /// The commit/branch to create the experiment branch from (default: the parent's, else main)
    pub base_ref: Option<String>,
    /// Resolve the config from the base config and these overlay files (paths relative to the repository)
    #[serde(default)]
    pub config_files: Vec<String>,
    /// Use this complete config text
    pub config_text: Option<String>,
    /// Launcher environment overrides (EXPMGR_VAL_SAMPLES, EXPMGR_TRAIN_PC_EVERY, ...)
    #[serde(default)]
    pub options: Value,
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
/// The scheduler state key of the legacy runs removed from expmgr (JSON list of run names)
pub const IGNORED_RUNS: &str = "ignored_runs";

/// The run's own record says it is still running: its process ended without the launcher recording an exit (killed,
/// machine crash or reboot)
fn ended_unexpectedly(e: &Experiment) -> bool {
    let recorded = e
        .metrics_db
        .as_deref()
        .and_then(|p| metrics::open(Path::new(p)).ok())
        .and_then(|c| metrics::meta(&c).ok())
        .unwrap_or_default();
    let status = recorded.get("status").and_then(Value::as_str).unwrap_or("");
    recorded.get("exit_code").is_none() && matches!(status, "" | "running")
}

/// Bytes and files of a directory tree; `filter` selects the files counted (by path)
pub fn tree_size(dir: &Path, filter: &dyn Fn(&Path) -> bool) -> (u64, u64) {
    let (mut bytes, mut files) = (0, 0);
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for entry in entries.flatten() {
            let Ok(t) = entry.file_type() else { continue };
            if t.is_dir() {
                stack.push(entry.path());
            } else if t.is_file() && filter(&entry.path()) {
                bytes += entry.metadata().map_or(0, |m| m.len());
                files += 1;
            }
        }
    }
    (bytes, files)
}

/// A directory tree without files (only empty directories)
fn only_empty_dirs(dir: &Path) -> bool {
    std::fs::read_dir(dir).map_or(false, |entries| {
        entries.flatten().all(|e| e.file_type().is_ok_and(|t| t.is_dir()) && only_empty_dirs(&e.path()))
    })
}

/// The newest checkpoint of a run directory (relative path, modification time)
pub fn newest_checkpoint(run_dir: &Path) -> Option<(PathBuf, f64)> {
    let mut best: Option<(PathBuf, f64)> = None;
    let mut stack = vec![run_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|x| x == "ckpt") {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0.0, |d| d.as_secs_f64());
                // Ties (best and last of the same epoch): prefer last.ckpt
                let last = path.file_name().is_some_and(|n| n == "last.ckpt");
                let better = best.as_ref().is_none_or(|(p, t)| {
                    mtime > *t + 1.0 || ((mtime - *t).abs() <= 1.0 && last && p.file_name().is_none_or(|n| n != "last.ckpt"))
                });
                if better {
                    best = Some((path.strip_prefix(run_dir).unwrap_or(&path).to_path_buf(), mtime));
                }
            }
        }
    }
    best
}

impl App {
    pub fn new(settings: Settings) -> Result<Arc<Self>> {
        let executor = Arc::new(LocalExecutor::new(settings.caffeinate));
        Self::with_executor(settings, executor)
    }

    pub fn with_executor(settings: Settings, executor: Arc<dyn Executor>) -> Result<Arc<Self>> {
        std::fs::create_dir_all(&settings.state)?;
        std::fs::create_dir_all(&settings.experiments)?;
        let db = Db::open(&settings.db_path())?;
        db.fail_orphaned_jobs()?;
        // Creations/validations of a previous server process will not finish (preparations: see recover)
        for e in db.with_status(Status::Creating)? {
            db.update(&e.name, &[("status", s("error")), ("error", s("server restarted during creation"))])?
        }
        let auth = crate::auth::Auth::open(&settings.db_path())?;
        auth.ensure_cli_key(&settings.cli_key_path())?;
        // The shared token of earlier versions is no longer accepted
        let _ = std::fs::remove_file(settings.legacy_token_path());
        Ok(Arc::new(Self {
            manifest: RwLock::new(Arc::new(settings.manifest.clone())),
            settings,
            db: Mutex::new(db),
            auth,
            executor,
            run_states: Mutex::new(HashMap::new()),
            owned: Mutex::new(HashSet::new()),
            busy: Mutex::new(HashSet::new()),
            wake: tokio::sync::Notify::new(),
            last_reimport: Mutex::new(0.0),
            last_running: Mutex::new(HashSet::new()),
            import_lock: tokio::sync::Mutex::new(()),
            progress_cache: Mutex::new(HashMap::new()),
            job_procs: Mutex::new(HashMap::new()),
            cancelled_jobs: Mutex::new(HashSet::new()),
            job_started: Mutex::new(HashMap::new()),
            job_frames: Mutex::new(HashMap::new()),
        }))
    }

    /// Before the first tick: the trainings of a previous server process. A preparation that did not get to start
    /// its process is queued again; a training that died while no server watched it (crash or reboot of the machine)
    /// holds the queue, so that the user resumes it first or continues without it (it is finalized by the first tick)
    async fn recover(&self) -> Result<()> {
        let mut interrupted = vec![];
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        for e in active {
            let gone = !matches!(self.poll(&e).await, RunState::Alive | RunState::Unreachable { .. });
            match e.status {
                Status::Preparing if gone => self.db().set_status(&e.name, Status::Queued)?,
                Status::Running | Status::Stopping if !e.stop_requested && gone && ended_unexpectedly(&e) => {
                    interrupted.push(e.name.clone())
                }
                _ => {}
            }
        }
        if !interrupted.is_empty() {
            self.db()
                .set_state(QUEUE_HOLD, Some(&json!({"reason": "interrupted", "experiments": interrupted, "since": now()})))?;
            tracing::warn!("trainings interrupted while the server was down: {interrupted:?}; the queue is on hold");
        }
        Ok(())
    }

    /// The executor's state of an experiment's training (Gone without a process), remembered for `alive`
    async fn poll(&self, e: &Experiment) -> RunState {
        let state = match Handle::of(e) {
            Some(h) => self.executor.poll(&h).await,
            None => RunState::Gone { exit: None },
        };
        self.run_states.lock().unwrap().insert(e.name.clone(), state);
        state
    }

    pub fn db(&self) -> std::sync::MutexGuard<'_, Db> {
        self.db.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, name: &str) -> Result<Experiment> {
        self.db().must_get(name)
    }

    fn mark_busy(&self, name: &str) -> Result<BusyGuard<'_>> {
        if !self.busy.lock().unwrap().insert(name.to_string()) {
            bail!("{name} is busy (creation, validation or preparation in progress)");
        }
        Ok(BusyGuard { app: self, name: name.to_string() })
    }

    pub fn is_busy(&self, name: &str) -> bool {
        self.busy.lock().unwrap().contains(name)
    }

    pub fn manifest(&self) -> Arc<Manifest> {
        self.manifest.read().unwrap_or_else(|e| e.into_inner()).clone()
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
    fn env_pass(&self) -> Option<Vec<String>> {
        let pass = self.manifest().env.pass.clone()?;
        Some(crate::manifest::BASE_ENV.iter().map(|s| s.to_string()).chain(pass).collect())
    }

    fn python_env(&self, worktree: &Path, run_dir: Option<&Path>) -> Vec<(&'static str, String)> {
        let mut env = vec![
            ("PYTHONPATH", format!("{}:{}", worktree.display(), self.settings.pylib.display())),
            ("PYTHONUNBUFFERED", "1".to_string()),
            // The main checkout (its .data-root.yaml locates the nuScenes data, e.g. the camera images)
            ("EXPMGR_REPO", self.settings.repo.display().to_string()),
        ];
        if let Some(run) = run_dir {
            env.push(("EXPMGR_RUN_DIR", run.display().to_string()));
        }
        env
    }

    async fn python(&self, worktree: &Path, args: &[&str]) -> Result<Output> {
        let env = self.python_env(worktree, None);
        let python = self.settings.python.to_string_lossy().to_string();
        let mut all = vec!["-P"];
        all.extend_from_slice(args);
        procs::run_with(&python, &all, worktree, &env, self.env_pass().as_deref()).await
    }

    // --- cancellable jobs ----------------------------------------------------------------------------------------------
    /// Run a Python helper (`python -P <args>` in the worktree) as a cancellable job in the background, after waiting
    /// for a slot if given; `on_cancel` is a file to remove if the job is cancelled, `result` what a finished job
    /// records. Returns the job id.
    pub fn spawn_python_job(
        self: &Arc<Self>,
        experiment: Option<&str>,
        kind: &str,
        worktree: PathBuf,
        args: &[&str],
        slot: Option<&'static tokio::sync::Semaphore>,
        on_cancel: Option<PathBuf>,
        result: Option<Value>,
    ) -> Result<i64> {
        let job = self.db().job_start(experiment, kind)?;
        self.job_procs.lock().unwrap().insert(job, None);
        let app = self.clone();
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        tokio::spawn(async move {
            let _slot = match slot {
                Some(s) => Some(s.acquire().await),
                None => None,
            };
            app.job_started.lock().unwrap().insert(job, now());
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let (ok, log) = match app.python_job(job, &worktree, &args).await {
                Ok(o) => (o.ok, format!("code: {}\n{}", worktree.display(), o.log())),
                Err(e) => (false, format!("{e:#}")),
            };
            if let Some(path) = on_cancel.filter(|_| app.job_is_cancelled(job)) {
                let _ = std::fs::remove_file(path);
            }
            app.job_finish(job, ok, &log, result.as_ref());
        });
        Ok(job)
    }

    /// The progress of a running job: {started} once it runs (null while it waits for its slot), and for a ledger
    /// {done, total, seconds_per_frame, eta} from the frames already in its partial file
    pub fn job_progress(&self, job: i64) -> Option<Value> {
        let started = self.job_started.lock().unwrap().get(&job).copied();
        let frames = self.job_frames.lock().unwrap().get(&job).cloned();
        if started.is_none() && frames.is_none() {
            return None;
        }
        let mut v = json!({ "started": started });
        if let Some((partial, total)) = frames {
            let done = crate::ledger::partial_frames(&partial).unwrap_or(0);
            v["done"] = json!(done);
            v["total"] = json!(total);
            if let (Some(t0), true) = (started, done > 0) {
                let rate = (now() - t0) / done as f64;
                v["seconds_per_frame"] = json!((rate * 100.0).round() / 100.0);
                v["eta"] = json!((rate * total.saturating_sub(done as u32) as f64).round());
            }
        }
        Some(v)
    }

    fn job_is_cancelled(&self, job: i64) -> bool {
        self.cancelled_jobs.lock().unwrap().contains(&job)
    }

    /// Run a job's Python helper in its own process group, unless the job was cancelled before it got to run
    async fn python_job(&self, job: i64, worktree: &Path, args: &[&str]) -> Result<procs::Output> {
        if self.job_is_cancelled(job) {
            bail!("cancelled before it started");
        }
        let env = self.python_env(worktree, None);
        let python = self.settings.python.to_string_lossy().to_string();
        let mut all = vec!["-P"];
        all.extend_from_slice(args);
        let out = procs::run_in_group(&python, &all, worktree, &env, self.env_pass().as_deref(), |pid| {
            self.job_procs.lock().unwrap().insert(job, Some(pid));
        })
        .await;
        self.job_procs.lock().unwrap().remove(&job);
        out
    }

    /// End a job: done/failed, or cancelled if it was
    fn job_finish(&self, job: i64, ok: bool, log: &str, result: Option<&serde_json::Value>) {
        self.job_procs.lock().unwrap().remove(&job);
        self.job_started.lock().unwrap().remove(&job);
        self.job_frames.lock().unwrap().remove(&job);
        let cancelled = self.cancelled_jobs.lock().unwrap().remove(&job);
        let _ = if cancelled {
            self.db().job_cancelled(job, Some(&format!("cancelled\n{}", procs::tail(log, 6000))))
        } else {
            self.db().job_end(job, ok, &procs::tail(log, 6000), result)
        };
    }

    /// Cancel a render or ledger job: one still waiting for its turn ends now, a running one gets SIGTERM (its whole
    /// process group), SIGKILL 5 s later if it is still there
    pub fn cancel_job(self: &Arc<Self>, job: i64) -> Result<String> {
        let pid = match self.job_procs.lock().unwrap().get(&job) {
            None => bail!("job {job} is not a running render or ledger job"),
            Some(pid) => *pid,
        };
        self.cancelled_jobs.lock().unwrap().insert(job);
        let Some(pid) = pid else {
            self.db().job_cancelled(job, Some("cancelled before it started"))?;
            return Ok("cancelled".into());
        };
        procs::signal_group(pid, libc::SIGTERM);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            if procs::alive(pid) {
                procs::signal_group(pid, libc::SIGKILL);
            }
        });
        Ok("stopping".into())
    }

    // --- create --------------------------------------------------------------------------------------------------------
    /// Register the experiment and prepare it in the background; returns the job id
    pub fn create(self: &Arc<Self>, req: CreateRequest) -> Result<i64> {
        validate_name(&req.name)?;
        let group = match (&req.group, &req.parent) {
            (Some(g), _) if !g.is_empty() => g.clone(),
            (_, Some(p)) => split_id(p)?.0.to_string(),
            _ => "default".into(),
        };
        validate_name(&group)?;
        let id = format!("{group}/{}", req.name);
        // Everything an experiment writes into its branch lives under its own path: branches of different
        // experiments merge without conflicts
        let config_rel = format!("experiments/{id}/config.yaml");
        let branch = format!("exp/{id}");
        let dir = self.settings.experiment_dir(&id);
        let (worktree, run_dir) = (dir.join("code"), dir.join("run"));
        {
            let db = self.db();
            if db.get(&id)?.is_some() {
                bail!("an experiment {id} exists already");
            }
            // Empty directories (left by a deleted draft) do not count; files do (the run of a deleted experiment)
            if dir.exists() && !only_empty_dirs(&dir) {
                bail!("{dir:?} exists already and holds files (the run of a deleted experiment?): choose another name, or delete it");
            }
            if dir.exists() {
                std::fs::remove_dir_all(&dir)?;
            }
            if let Some(parent) = &req.parent {
                db.must_get(parent)?;
            }
            let base = req.base_ref.clone().or_else(|| req.parent.clone()).unwrap_or_else(|| "main".into());
            let options = if req.options.is_object() { req.options.clone() } else { json!({}) };
            db.insert_managed(
                &id,
                &config_rel,
                &req.description,
                req.parent.as_deref(),
                &base,
                &branch,
                &worktree.to_string_lossy(),
                &run_dir.to_string_lossy(),
                &options,
            )?;
        }
        let job = self.db().job_start(Some(&id), "create")?;
        let guard_name = id.clone();
        self.busy.lock().unwrap().insert(guard_name.clone());
        let app = self.clone();
        tokio::spawn(async move {
            let result = app.create_inner(&req, &id, &worktree, &run_dir, &config_rel).await;
            let db = app.db();
            match result {
                Ok(log) => {
                    let _ = db.update(&id, &[("status", s("draft")), ("error", null())]);
                    let _ = db.job_end(job, true, &log, None);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    let _ = db.update(&id, &[("status", s("error")), ("error", s(msg.clone()))]);
                    let _ = db.job_end(job, false, &msg, None);
                }
            }
            app.busy.lock().unwrap().remove(&guard_name);
        });
        Ok(job)
    }

    async fn create_inner(
        &self,
        req: &CreateRequest,
        id: &str,
        worktree: &Path,
        run_dir: &Path,
        config_rel: &str,
    ) -> Result<String> {
        let repo = &self.settings.repo;
        let mut log = String::new();
        let parent = match &req.parent {
            Some(p) => Some(self.get(p)?),
            None => None,
        };
        // An imported parent ran with the code of a legacy worktree (training_logs/code-*): its config only validates
        // against that code, so the fork starts from it (main may lack options the run used)
        let legacy_code = parent.as_ref().filter(|p| p.kind == "imported").and_then(|p| self.legacy_code_dir(p));
        let explicit = req.base_ref.as_deref().is_some_and(|r| !r.is_empty());
        // The commit to branch from: an explicit ref, else the parent's code (managed: its snapshot or branch;
        // imported: the HEAD of the worktree it ran in), else main
        let base_ref = match (&req.base_ref, &parent, &legacy_code) {
            (Some(r), _, _) if !r.is_empty() => r.clone(),
            (_, Some(p), _) if p.kind == "managed" => {
                p.snapshot_commit.clone().or_else(|| p.branch.clone()).context("parent has no branch")?
            }
            (_, Some(_), Some(dir)) => git::resolve_commit(dir, "HEAD").await.with_context(|| format!("HEAD of {}", dir.display()))?,
            _ => "main".into(),
        };
        let base_commit = git::resolve_commit(repo, &base_ref).await.with_context(|| format!("resolve {base_ref}"))?;
        if let (false, Some(dir)) = (explicit, &legacy_code) {
            log += &format!("code of the imported parent: {} ({base_commit})\n", dir.display());
        }
        self.db().update(id, &[("base_commit", s(base_commit.clone()))])?;
        std::fs::create_dir_all(run_dir)?;
        git::add_worktree(repo, worktree, &format!("exp/{id}"), &base_commit).await?;
        log += &format!("worktree {} on exp/{id} at {base_ref} ({base_commit})\n", worktree.display());

        // ... with the uncommitted changes of that legacy worktree
        if let (false, Some(dir)) = (explicit, &legacy_code) {
            let patch = git::uncommitted_patch(dir).await?;
            if !patch.trim().is_empty() {
                git::apply_patch(worktree, &patch).await?;
                log += &format!("applied the uncommitted changes of {}\n", dir.display());
            }
        }

        // Uncommitted code changes of a parent that has not run yet are carried over
        if let Some(p) = parent.as_ref().filter(|p| p.kind == "managed" && p.snapshot_commit.is_none()) {
            if req.base_ref.as_deref().is_none_or(str::is_empty) {
                if let Some(pw) = &p.worktree {
                    let patch = git::uncommitted_patch(Path::new(pw)).await?;
                    if !patch.trim().is_empty() {
                        git::apply_patch(worktree, &patch).await?;
                        log += "applied the uncommitted changes of the parent\n";
                    }
                }
            }
        }

        // Links to machine specific files of the main checkout that git ignores (e.g. the data root)
        let manifest = self.manifest();
        for rel in &manifest.worktree.link {
            let source = repo.join(rel);
            if source.exists() {
                let target = worktree.join(rel);
                let _ = std::fs::remove_file(&target);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::os::unix::fs::symlink(&source, &target)?;
            }
        }
        // The compiled extension, if cached for this version of the sources
        match self.ext_from_cache(worktree, &base_commit).await? {
            Some(file) => log += &format!("extension {file} from the cache\n"),
            None => log += "extension: not cached for these sources, it is built at start\n",
        }

        // The config
        let config = if let Some(text) = &req.config_text {
            text.clone()
        } else if let Some(p) = &parent {
            if p.kind == "managed" {
                let path = self.config_path(p)?;
                std::fs::read_to_string(&path).with_context(|| format!("read {path:?}"))?
            } else {
                let conn = metrics::open(Path::new(p.metrics_db.as_deref().context("parent has no metrics")?))?;
                metrics::meta(&conn)?
                    .get("config")
                    .and_then(Value::as_str)
                    .context("the imported run has no saved config")?
                    .to_string()
            }
        } else {
            let mut args = vec!["-m", manifest.train.module.as_str(), "fit", "--config", manifest.train.base_config.as_str()];
            let files: Vec<String> = req
                .config_files
                .iter()
                .map(|f| if Path::new(f).is_absolute() { f.clone() } else { repo.join(f).display().to_string() })
                .collect();
            for file in &files {
                args.extend(["--config", file.as_str()]);
            }
            args.push("--print_config");
            let out = self.python(worktree, &args).await?.check("resolving the config (print_config)")?;
            out.stdout
        };
        let config = rewrite_output_paths(&config, run_dir);
        let path = worktree.join(config_rel);
        std::fs::create_dir_all(path.parent().context("config path")?)?;
        std::fs::write(&path, config)?;
        log += &format!("config written to {}\n", path.display());
        Ok(log)
    }

    // --- config ---------------------------------------------------------------------------------------------------------
    pub fn config_path(&self, e: &Experiment) -> Result<PathBuf> {
        Ok(Path::new(e.worktree.as_deref().context("no worktree (imported run)")?).join(&e.config_rel))
    }

    pub fn read_config(&self, name: &str) -> Result<String> {
        let e = self.get(name)?;
        if e.kind == "imported" {
            let conn = metrics::open(Path::new(e.metrics_db.as_deref().context("no metrics")?))?;
            return Ok(metrics::meta(&conn)?.get("config").and_then(Value::as_str).unwrap_or("").to_string());
        }
        Ok(std::fs::read_to_string(self.config_path(&e)?)?)
    }

    pub fn write_config(&self, name: &str, text: &str) -> Result<()> {
        let e = self.get(name)?;
        if e.kind != "managed" || !e.status.editable() {
            bail!("the config of {name} cannot be edited in status {}", e.status.as_str());
        }
        let path = self.config_path(&e)?;
        let tmp = path.with_extension("yaml.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// A config to start from for `target` (shown in its editor, saved only by the user): the config of another
    /// experiment, or overlay files resolved onto the base config with the target's code; output paths point at the
    /// target's run directory
    pub async fn config_from(&self, target: &str, source: Option<&str>, file: Option<&str>) -> Result<String> {
        let e = self.get(target)?;
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run dir")?);
        let text = match (source, file) {
            (Some(source), _) => self.read_config(source)?,
            (None, Some(file)) => {
                let worktree = PathBuf::from(e.worktree.as_deref().context("resolving files needs a worktree")?);
                let path = if Path::new(file).is_absolute() { PathBuf::from(file) } else { self.settings.repo.join(file) };
                if !path.exists() {
                    bail!("no such file {file}");
                }
                let path = path.display().to_string();
                let m = self.manifest();
                let args = ["-m", m.train.module.as_str(), "fit", "--config", m.train.base_config.as_str(), "--config", &path, "--print_config"];
                self.python(&worktree, &args).await?.check("resolving the config (print_config)")?.stdout
            }
            _ => bail!("give a source experiment or a file"),
        };
        if text.trim().is_empty() {
            bail!("the source has no config");
        }
        Ok(rewrite_output_paths(&text, &run_dir))
    }

    /// Parameter descriptions of an experiment's config, derived from its own code (python/expmgr/configdocs.py),
    /// cached per config and commit. Imported runs use the code of the main checkout.
    pub async fn config_docs(&self, id: &str) -> Result<Value> {
        let e = self.get(id)?;
        let text = self.read_config(id)?;
        let (cwd, head) = match e.worktree.as_deref().filter(|w| Path::new(w).exists()) {
            Some(w) => (PathBuf::from(w), git::git_ok(Path::new(w), &["rev-parse", "HEAD"]).await.unwrap_or_default()),
            None => (self.settings.repo.clone(), "main".into()),
        };
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (text.as_str(), head.as_str(), cwd.as_path()).hash(&mut h);
        let cache = self.settings.state.join("docs").join(format!("{:016x}.json", h.finish()));
        if let Ok(cached) = std::fs::read_to_string(&cache) {
            if let Ok(v) = serde_json::from_str(&cached) {
                return Ok(v);
            }
        }
        std::fs::create_dir_all(cache.parent().unwrap())?;
        let config = cache.with_extension("yaml");
        std::fs::write(&config, &text)?;
        let out = self.python(&cwd, &["-m", "expmgr.configdocs", "--config", &config.display().to_string()]).await;
        let _ = std::fs::remove_file(&config);
        let out = out?.check("deriving the parameter descriptions")?;
        let value: Value = serde_json::from_str(out.stdout.trim()).context("configdocs output")?;
        std::fs::write(&cache, value.to_string())?;
        Ok(value)
    }

    /// Validate the config with LightningCLI (--print_config parses and type-checks all of it)
    pub async fn validate(&self, name: &str) -> Result<(bool, String)> {
        let e = self.get(name)?;
        let worktree = PathBuf::from(e.worktree.as_deref().context("no worktree")?);
        let config = self.config_path(&e)?.display().to_string();
        let module = self.manifest().train.module.clone();
        let out = self.python(&worktree, &["-m", &module, "fit", "--config", &config, "--print_config"]).await?;
        Ok((out.ok, if out.ok { "valid".into() } else { procs::tail(&out.stderr, 6000) }))
    }

    pub fn validate_job(self: &Arc<Self>, name: &str, then_enqueue: bool) -> Result<i64> {
        let e = self.get(name)?;
        if e.kind != "managed" || !e.status.editable() {
            bail!("{name} cannot be validated/started in status {}", e.status.as_str());
        }
        if then_enqueue && e.status == Status::Queued {
            bail!("{name} is queued already");
        }
        let guard = self.mark_busy(name)?;
        std::mem::forget(guard); // released by the task
        let job = self.db().job_start(Some(name), if then_enqueue { "start" } else { "validate" })?;
        let app = self.clone();
        let name = name.to_string();
        tokio::spawn(async move {
            let result = app.validate(&name).await;
            {
                let db = app.db();
                match result {
                    Ok((true, log)) => {
                        let _ = db.job_end(job, true, &log, Some(&json!({"valid": true})));
                        if then_enqueue {
                            if let Ok(e) = db.must_get(&name) {
                                if e.status.editable() && e.status != Status::Queued {
                                    let _ = db.enqueue(&name);
                                }
                            }
                        }
                    }
                    Ok((false, log)) => {
                        let _ = db.job_end(job, false, &log, Some(&json!({"valid": false})));
                    }
                    Err(e) => {
                        let _ = db.job_end(job, false, &format!("{e:#}"), None);
                    }
                }
            }
            app.busy.lock().unwrap().remove(&name);
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// Queue without validation (API option; the validation costs ~15 s)
    pub fn enqueue_now(&self, name: &str) -> Result<()> {
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Error) {
            bail!("{name} cannot be started in status {}", e.status.as_str());
        }
        if e.status == Status::Error && !self.config_path(&e).is_ok_and(|p| p.exists()) {
            bail!("{name} failed during creation; delete and recreate it");
        }
        self.db().enqueue(name)?;
        self.wake.notify_one();
        Ok(())
    }

    // --- rebase ---------------------------------------------------------------------------------------------------------
    /// Only experiments that have not run can move to another base: a resume must run the code it ran with
    fn check_rebase(&self, e: &Experiment) -> Result<()> {
        if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Queued) {
            bail!("{} cannot be rebased in status {} (only drafts and queued experiments)", e.name, e.status.as_str());
        }
        if e.snapshot_commit.is_some() || e.options.get("resume_from").is_some() {
            bail!("{} has run already (a resume keeps its code)", e.name);
        }
        if e.base_commit.is_none() || !e.worktree.as_deref().is_some_and(|w| Path::new(w).exists()) {
            bail!("{} has no worktree or base commit", e.name);
        }
        Ok(())
    }

    /// How far the base of a draft or queued experiment is behind its base ref (if that is a branch), else main
    pub fn base_behind(&self, e: &Experiment) -> Option<Value> {
        if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Queued) || e.snapshot_commit.is_some() {
            return None;
        }
        let base = e.base_commit.as_deref()?;
        let repo = &self.settings.repo;
        // A fork's base ref is its parent's id, a pinned commit is no branch either: those compare with main
        let is_branch = |r: &str| git::count_commits(repo, &format!("refs/heads/{r}"), &format!("refs/heads/{r}")).is_some();
        let reference = e.base_ref.as_deref().filter(|r| is_branch(r)).unwrap_or("main");
        let behind = git::count_commits(repo, base, &format!("refs/heads/{reference}"))?;
        Some(json!({"ref": reference, "commits": behind}))
    }

    /// Rebase an experiment onto `onto` (default main) in the background; returns the job id (its result: the report)
    pub fn rebase_job(self: &Arc<Self>, name: &str, onto: Option<&str>) -> Result<i64> {
        self.check_rebase(&self.get(name)?)?;
        let onto = onto.filter(|o| !o.is_empty()).unwrap_or("main").to_string();
        // Busy from now on: the scheduler does not launch a queued experiment while it is rebased
        std::mem::forget(self.mark_busy(name)?); // released by the task
        let job = self.db().job_start(Some(name), "rebase")?;
        let (app, name) = (self.clone(), name.to_string());
        tokio::spawn(async move {
            let result = app.rebase(&name, &onto).await;
            app.busy.lock().unwrap().remove(&name);
            let _ = match result {
                Ok(report) => app.db().job_end(job, report["ok"] == true, &rebase_log(&report), Some(&report)),
                Err(e) => app.db().job_end(job, false, &format!("{e:#}"), None),
            };
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// Rebase every draft and queued experiment of a group, one after the other; returns the job id (its result: a
    /// report per experiment)
    pub fn rebase_group_job(self: &Arc<Self>, group: &str, onto: Option<&str>) -> Result<i64> {
        let names: Vec<String> = self
            .db()
            .list(false)?
            .into_iter()
            .filter(|e| e.group == group && e.kind == "managed" && matches!(e.status, Status::Draft | Status::Queued))
            .map(|e| e.name)
            .collect();
        if names.is_empty() {
            bail!("{group} has no draft or queued experiments");
        }
        let onto = onto.filter(|o| !o.is_empty()).unwrap_or("main").to_string();
        // All busy until their turn: none is launched with the old base meanwhile
        let names: Vec<(String, bool)> = names.into_iter().map(|n| (n.clone(), self.busy.lock().unwrap().insert(n))).collect();
        let job = self.db().job_start(None, "rebase")?;
        let (app, group) = (self.clone(), group.to_string());
        tokio::spawn(async move {
            let (mut reports, mut log, mut ok) = (vec![], String::new(), true);
            for (name, marked) in names {
                let report = if marked {
                    let r = app.rebase(&name, &onto).await;
                    app.busy.lock().unwrap().remove(&name);
                    r.unwrap_or_else(|e| json!({"name": name, "ok": false, "error": format!("{e:#}")}))
                } else {
                    json!({"name": name, "ok": false, "error": format!("{name} is busy")})
                };
                ok &= report["ok"] == true;
                log += &format!("### {name}\n{}\n", rebase_log(&report));
                reports.push(report);
            }
            let _ = app.db().job_end(job, ok, &log, Some(&json!({"group": group, "experiments": reports})));
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// The rebase itself (the caller holds the busy mark): git, then the database, the extension, the defaults that
    /// changed between the bases, and the validation of the (unchanged) config
    async fn rebase(&self, name: &str, onto: &str) -> Result<Value> {
        let e = self.get(name)?;
        self.check_rebase(&e)?;
        let worktree = PathBuf::from(e.worktree.as_deref().context("no worktree")?);
        let old = e.base_commit.clone().context("no base commit")?;
        let repo = &self.settings.repo;
        let new = git::resolve_commit(repo, onto).await.with_context(|| format!("resolve {onto}"))?;
        let mut report = json!({"name": name, "onto": onto, "old_base": old, "new_base": new, "ok": true});
        if new == old {
            report["result"] = json!("unchanged: the base is already at that commit");
            return Ok(report);
        }
        report["new_commits"] = json!(git::count_commits(repo, &old, &new));
        let config_path = self.config_path(&e)?;
        let config = std::fs::read(&config_path).with_context(|| format!("read {config_path:?}"))?;
        // The defaults as this experiment's code resolves them, before and after (its own changes are in both)
        let defaults_before = self.resolve_defaults(&worktree).await;

        let conflicts = git::rebase_worktree(&worktree, &old, &new).await?;
        if !conflicts.is_empty() {
            report["ok"] = json!(false);
            report["result"] = json!("conflict: rebase aborted, nothing changed");
            report["conflicts"] = json!(conflicts);
            return Ok(report);
        }
        // Untracked, so the rebase cannot touch it; made sure of anyway
        if std::fs::read(&config_path).ok().as_deref() != Some(config.as_slice()) {
            std::fs::write(&config_path, &config)?;
        }
        self.db().update(name, &[("base_ref", s(onto)), ("base_commit", s(new.clone()))])?;
        report["result"] = json!("rebased");

        // The extension, like at creation: from the cache if its sources changed, else built at start
        report["extension"] = json!(if self.ext_key(&worktree, &old).await == self.ext_key(&worktree, &new).await {
            "sources unchanged".to_string()
        } else {
            match self.ext_from_cache(&worktree, &new).await? {
                Some(file) => format!("{file} from the cache"),
                None => "not cached for the new sources: it is built at start".to_string(),
            }
        });

        let defaults_after = self.resolve_defaults(&worktree).await;
        report["default_changes"] = match (defaults_before, defaults_after) {
            (Ok(a), Ok(b)) => {
                let (a, b) = (crate::configtree::parse(&a)?, crate::configtree::parse(&b)?);
                let tree = crate::configtree::tree(&b, Some(&a));
                let changes: Vec<Value> = crate::configtree::differences(&tree)
                    .into_iter()
                    .map(|(path, status, old, new)| json!({"path": path, "status": status, "old": old, "new": new}))
                    .collect();
                json!(changes)
            }
            (Err(e), _) | (_, Err(e)) => json!({"error": format!("{e:#}")}),
        };

        let (valid, log) = self.validate(name).await?;
        if !valid && self.get(name)?.status == Status::Queued {
            self.db().update(name, &[("status", s("draft")), ("queue_pos", null()), ("error", s(log.clone()))])?;
        }
        report["validation"] = if valid { json!({"valid": true}) } else { json!({"valid": false, "log": log}) };
        report["status"] = json!(self.get(name)?.status.as_str());
        Ok(report)
    }

    /// The base config resolved by the code in `worktree` (as at creation)
    async fn resolve_defaults(&self, worktree: &Path) -> Result<String> {
        let m = self.manifest();
        let args = ["-m", m.train.module.as_str(), "fit", "--config", m.train.base_config.as_str(), "--print_config"];
        Ok(self.python(worktree, &args).await?.check("resolving the base config (print_config)")?.stdout)
    }

    // --- stop / unqueue / delete ------------------------------------------------------------------------------------------
    pub fn stop(self: &Arc<Self>, name: &str) -> Result<String> {
        let e = self.get(name)?;
        match e.status {
            Status::Queued => {
                let mut options = e.options.clone();
                // An unqueued resume is not resumed by a later Start
                let resumed = options.as_object_mut().and_then(|o| o.remove("resume_from")).is_some();
                let status = if resumed { "interrupted" } else { "draft" };
                self.db().update(name, &[("status", s(status)), ("queue_pos", null()), ("options", options.to_string().into())])?;
                Ok(if resumed { "resume cancelled".into() } else { "unqueued".into() })
            }
            Status::Preparing => {
                self.db().update(name, &[("stop_requested", 1.into())])?;
                Ok("stop requested (preparing)".into())
            }
            Status::Running | Status::Stopping => {
                let handle = Handle::of(&e).context("no process")?;
                self.db().update(name, &[("stop_requested", 1.into()), ("status", s("stopping"))])?;
                let app = self.clone();
                let name = name.to_string();
                tokio::spawn(async move {
                    if let Err(err) = app.executor.signal(&handle, libc::SIGINT).await {
                        tracing::error!("{name}: SIGINT: {err:#}");
                    }
                    // Lightning shuts down gracefully on SIGINT; escalate if it does not exit
                    for (wait, signal) in [(120, libc::SIGTERM), (30, libc::SIGKILL)] {
                        tokio::time::sleep(Duration::from_secs(wait)).await;
                        if matches!(app.executor.poll(&handle).await, RunState::Gone { .. }) {
                            break;
                        }
                        tracing::warn!("{name}: still running, sending signal {signal}");
                        if let Err(err) = app.executor.signal(&handle, signal).await {
                            tracing::error!("{name}: signal {signal}: {err:#}");
                        }
                    }
                    app.wake.notify_one();
                });
                Ok("stopping (SIGINT)".into())
            }
            other => bail!("{name} is not queued or running ({})", other.as_str()),
        }
    }

    // --- resume / queue hold ---------------------------------------------------------------------------------------------
    /// Resume an interrupted, failed or stopped training from the newest checkpoint of its run: it is queued first and
    /// continues in the same log directory (see expmgr.launch, EXPMGR_RESUME). Returns the checkpoint.
    pub fn resume(&self, name: &str) -> Result<String> {
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Interrupted | Status::Failed | Status::Stopped) {
            bail!("{name} cannot be resumed in status {}", e.status.as_str());
        }
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run directory")?);
        let (ckpt, _) = newest_checkpoint(&run_dir).with_context(|| format!("{name} has no checkpoint to resume from"))?;
        let ckpt = ckpt.display().to_string();
        let mut options = if e.options.is_object() { e.options.clone() } else { json!({}) };
        options["resume_from"] = json!(ckpt);
        self.db().update(name, &[("options", options.to_string().into())])?;
        self.db().enqueue_front(name)?;
        self.wake.notify_one();
        tracing::info!("{name}: resume from {ckpt} (queued first)");
        Ok(ckpt)
    }

    /// The queue hold: set after a restart that found interrupted trainings (or by the user); nothing starts while it
    /// is set
    pub fn queue_hold(&self) -> Result<Option<Value>> {
        self.db().state(QUEUE_HOLD)
    }

    pub fn hold_queue(&self) -> Result<()> {
        self.db().set_state(QUEUE_HOLD, Some(&json!({"reason": "user", "experiments": [], "since": now()})))
    }

    /// Lift the hold; with `resume` the interrupted trainings of the hold are resumed first (in their order)
    pub fn release_queue(&self, resume: bool) -> Result<Value> {
        let hold = self.queue_hold()?;
        let names: Vec<String> = hold
            .as_ref()
            .and_then(|h| h.get("experiments"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let (mut resumed, mut errors) = (vec![], vec![]);
        if resume {
            // Each resume goes to the head of the queue: in reverse, so that the first ends up first
            for name in names.iter().rev() {
                match self.get(name) {
                    Ok(e) if e.status == Status::Interrupted => match self.resume(name) {
                        Ok(ckpt) => resumed.push(json!({"name": name, "checkpoint": ckpt})),
                        Err(err) => errors.push(json!({"name": name, "error": format!("{err:#}")})),
                    },
                    _ => {}
                }
            }
            resumed.reverse();
        }
        self.db().set_state(QUEUE_HOLD, None)?;
        self.wake.notify_one();
        Ok(json!({"resumed": resumed, "errors": errors}))
    }

    /// Legacy runs removed from expmgr (their files kept): not imported again
    pub fn ignored_runs(&self) -> Vec<String> {
        self.db()
            .state(IGNORED_RUNS)
            .ok()
            .flatten()
            .and_then(|v| v.as_array().map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()))
            .unwrap_or_default()
    }

    fn set_ignored_runs(&self, runs: &[String]) -> Result<()> {
        let value = json!(runs);
        self.db().set_state(IGNORED_RUNS, if runs.is_empty() { None } else { Some(&value) })
    }

    /// Import a removed legacy run again
    pub async fn restore_run(&self, run: &str) -> Result<Value> {
        let mut runs = self.ignored_runs();
        if !runs.iter().any(|r| r == run) {
            bail!("{run} was not removed");
        }
        runs.retain(|r| r != run);
        self.set_ignored_runs(&runs)?;
        self.import(Some(vec![run.to_string()]), false).await
    }

    /// The legacy run directory of an imported experiment, if it is one that may be deleted: directly under the
    /// legacy logs, a TensorBoard run (lightning_logs inside), not a code/config/state directory
    fn legacy_run_dir(&self, e: &Experiment) -> Option<PathBuf> {
        let dir = PathBuf::from(e.run_dir.as_deref()?);
        let name = dir.file_name()?.to_string_lossy().to_string();
        let ok = dir.parent() == Some(self.settings.legacy_logs.as_path())
            && !["code-", "configs-", "expmgr", "experiments", "dashboard"].iter().any(|p| name.starts_with(p))
            && dir.join("lightning_logs").is_dir();
        ok.then_some(dir)
    }

    /// Remove an imported run: its import (metrics store) and its entry; it is not imported again. With
    /// `delete_files` its legacy run directory (TensorBoard logs, checkpoints, ledgers) is deleted as well.
    async fn delete_imported(&self, e: &Experiment, delete_files: bool) -> Result<()> {
        let run = e.run_dir.as_deref().and_then(|d| Path::new(d).file_name()).map(|n| n.to_string_lossy().to_string());
        let run = run.context("imported run without a run directory")?;
        if self.running_legacy_runs().contains(&run) {
            bail!("{} is still training", e.name);
        }
        let store = self.settings.imported_dir().join(&run);
        if store.starts_with(self.settings.imported_dir()) && store.is_dir() {
            std::fs::remove_dir_all(&store)?;
        }
        if delete_files {
            let dir = self.legacy_run_dir(e).with_context(|| format!("{}: not a legacy run directory that can be deleted", e.name))?;
            std::fs::remove_dir_all(&dir).with_context(|| format!("delete {}", dir.display()))?;
            tracing::info!("{}: deleted {}", e.name, dir.display());
        }
        let mut runs = self.ignored_runs();
        if !runs.contains(&run) {
            runs.push(run);
            self.set_ignored_runs(&runs)?;
        }
        self.db().delete(&e.name)?;
        Ok(())
    }

    /// Disk use per experiment (archived ones included), largest first
    pub fn storage(&self) -> Result<Value> {
        let mut rows = vec![];
        for e in self.db().list(true)? {
            let run = e.run_dir.as_deref().map(PathBuf::from);
            let size = |f: &dyn Fn(&Path) -> bool| run.as_ref().map_or((0, 0), |r| tree_size(r, f));
            let (run_bytes, _) = size(&|_| true);
            let (ckpt_bytes, ckpts) = size(&|p| p.extension().is_some_and(|x| x == "ckpt"));
            let (ledger_bytes, ledgers) = size(&|p| p.extension().is_some_and(|x| x == "db") && p.parent().is_some_and(|d| d.ends_with("ledgers")));
            // The metrics store (imported runs: in the state directory; managed: inside the run directory)
            let store_bytes = match e.kind.as_str() {
                "imported" => e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map_or(0, |d| tree_size(d, &|_| true).0),
                _ => 0,
            };
            // Only an experiment's own worktree (imported runs name a shared legacy code directory)
            let worktree_bytes = e.worktree.as_deref().filter(|_| e.kind == "managed").map_or(0, |w| tree_size(Path::new(w), &|p| !p.components().any(|c| c.as_os_str() == ".git")).0);
            rows.push(json!({
                "name": e.name, "group": e.group, "kind": e.kind, "status": e.status.as_str(), "archived": e.archived,
                "total": run_bytes + store_bytes + worktree_bytes, "run": run_bytes, "checkpoints": ckpt_bytes, "n_checkpoints": ckpts,
                "ledgers": ledger_bytes, "n_ledgers": ledgers, "store": store_bytes, "worktree": worktree_bytes,
                "deletable_files": e.kind == "managed" || self.legacy_run_dir(&e).is_some(),
                // Where it lives on disk
                "run_dir": e.run_dir, "worktree_dir": e.worktree,
                "store_dir": if e.kind == "imported" { e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map(|d| d.display().to_string()) } else { None },
            }));
        }
        rows.sort_by(|a, b| b["total"].as_u64().cmp(&a["total"].as_u64()));
        Ok(json!({"experiments": rows, "ignored_runs": self.ignored_runs(), "disk_free": procs::disk_free_bytes(&self.settings.experiments)}))
    }

    pub async fn delete(&self, name: &str, delete_run: bool) -> Result<()> {
        let e = self.get(name)?;
        if e.kind == "imported" {
            return self.delete_imported(&e, delete_run).await;
        }
        if e.status.active() || e.status == Status::Creating || self.is_busy(name) {
            bail!("{name} is {}; stop it first", e.status.as_str());
        }
        if e.kind == "managed" {
            if let Some(wt) = &e.worktree {
                git::remove_worktree(&self.settings.repo, Path::new(wt)).await?;
            }
            let dir = self.settings.experiment_dir(name);
            // The run directory goes with `delete_run`, or when nothing was written to it (a draft that never ran)
            if dir.starts_with(&self.settings.experiments) && dir.exists() && (delete_run || only_empty_dirs(&dir)) {
                std::fs::remove_dir_all(&dir)?;
                // The group's directory, once empty
                if let Some(group_dir) = dir.parent().filter(|p| *p != self.settings.experiments) {
                    let _ = std::fs::remove_dir(group_dir);
                }
            }
            // The branch stays when it holds snapshots (the code the experiment ran); without commits of its own
            // (a draft) it goes, so that the name can be used again
            if let Some(branch) = &e.branch {
                match git::delete_redundant_branch(&self.settings.repo, branch).await {
                    Ok(true) => tracing::info!("{name}: deleted branch {branch} (no commits of its own)"),
                    Ok(false) => {}
                    Err(err) => tracing::warn!("{name}: branch {branch}: {err:#}"),
                }
            }
        }
        self.db().delete(name)?;
        Ok(())
    }

    // --- extension cache -------------------------------------------------------------------------------------------------
    /// The cache key of the extension sources at `commit`: their git hashes (empty without the first key path, or with
    /// no build configured)
    async fn ext_key(&self, cwd: &Path, commit: &str) -> String {
        let mut parts = vec![];
        for (i, path) in self.manifest().build.key_paths.iter().enumerate() {
            let hash = git::tree_hash(cwd, commit, path).await;
            if i == 0 && hash.is_empty() {
                return String::new();
            }
            parts.push(hash[..12.min(hash.len())].to_string());
        }
        parts.join("-")
    }

    async fn ext_from_cache(&self, worktree: &Path, commit: &str) -> Result<Option<String>> {
        let key = self.ext_key(worktree, commit).await;
        if key.is_empty() {
            return Ok(None);
        }
        let dir = self.settings.ext_cache().join(&key);
        let Ok(entries) = std::fs::read_dir(&dir) else { return Ok(None) };
        let manifest = self.manifest();
        // The cache is flat: a file goes back to the directory of the artifact pattern it matches
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some((rel, _)) = manifest.artifacts().find(|(_, pattern)| crate::manifest::glob_match(pattern, &name)) {
                std::fs::copy(entry.path(), worktree.join(rel).join(&name))?;
                return Ok(Some(name));
            }
        }
        Ok(None)
    }

    /// The built artifacts in a worktree
    fn ext_artifacts(&self, worktree: &Path) -> Vec<PathBuf> {
        let manifest = self.manifest();
        let mut files = vec![];
        for (rel, pattern) in manifest.artifacts() {
            let Ok(entries) = std::fs::read_dir(worktree.join(rel)) else { continue };
            files.extend(
                entries.flatten().filter(|e| crate::manifest::glob_match(pattern, &e.file_name().to_string_lossy())).map(|e| e.path()),
            );
        }
        files
    }

    fn ext_to_cache(&self, worktree: &Path, key: &str) -> Result<()> {
        let dir = self.settings.ext_cache().join(key);
        for path in self.ext_artifacts(worktree) {
            let name = path.file_name().context("artifact name")?.to_string_lossy().to_string();
            std::fs::create_dir_all(&dir)?;
            let tmp = dir.join(format!("{name}.tmp"));
            std::fs::copy(&path, &tmp)?;
            std::fs::rename(&tmp, dir.join(&name))?;
        }
        Ok(())
    }

    /// Fill the cache from the existing worktrees whose extension sources are unmodified
    pub async fn seed_ext_cache(&self) -> Result<usize> {
        let key_paths = self.manifest().build.key_paths.clone();
        if key_paths.is_empty() {
            return Ok(0);
        }
        let mut added = 0;
        for (path, head) in git::worktrees(&self.settings.repo).await? {
            let wt = PathBuf::from(&path);
            if self.ext_artifacts(&wt).is_empty() {
                continue;
            }
            let mut args = vec!["status", "--porcelain", "--"];
            args.extend(key_paths.iter().map(String::as_str));
            let dirty = git::git(&wt, &args).await;
            if !dirty.map(|o| o.ok && o.stdout.trim().is_empty()).unwrap_or(false) {
                continue;
            }
            let key = self.ext_key(&wt, &head).await;
            if key.is_empty() || self.settings.ext_cache().join(&key).exists() {
                continue;
            }
            if self.ext_to_cache(&wt, &key).is_ok() {
                added += 1;
            }
        }
        Ok(added)
    }

    // --- scheduler -----------------------------------------------------------------------------------------------------
    pub async fn scheduler(self: Arc<Self>) {
        if let Err(e) = self.recover().await {
            tracing::error!("recover: {e:#}");
        }
        loop {
            if let Err(e) = self.tick().await {
                tracing::error!("scheduler: {e:#}");
            }
            tokio::select! {
                _ = tokio::time::sleep(self.settings.tick) => {}
                _ = self.wake.notified() => {}
            }
        }
    }

    /// Training processes that this server did not start
    pub fn external_processes(&self) -> Vec<procs::TrainingProcess> {
        let ours: HashSet<i64> = self
            .db()
            .list(true)
            .unwrap_or_default()
            .into_iter()
            .filter(|e| e.status.active())
            .filter_map(|e| e.pid)
            .map(procs::pgid_of)
            .collect();
        procs::training_processes(&self.manifest()).into_iter().filter(|p| !ours.contains(&p.pgid)).collect()
    }

    pub async fn tick(self: &Arc<Self>) -> Result<()> {
        // Adopted processes (started by a previous server process): finalize when gone
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        for e in &active {
            let owned = self.owned.lock().unwrap().contains(&e.name);
            if !owned && e.status != Status::Preparing {
                if let RunState::Gone { exit } = self.poll(e).await {
                    self.finalize(&e.name, exit)?;
                }
            }
        }
        let active = self.db().list(true)?.into_iter().any(|e| e.status.active());
        let held = self.db().state(QUEUE_HOLD)?.is_some();
        if !active && !held {
            // Trainings (or queue scripts) outside of expmgr block the queue, except for experiments marked to ignore
            // them (e.g. a small CPU debug run next to a GPU training)
            let blocked = self.settings.block_on_external && !self.external_processes().is_empty();
            let ignores = |e: &Experiment| e.options.get("ignore_external").and_then(Value::as_bool) == Some(true);
            let next = self.db().with_status(Status::Queued)?.into_iter().find(|e| !blocked || ignores(e));
            {
                if let Some(next) = next {
                    if !self.is_busy(&next.name) {
                        self.db().update(&next.name, &[("status", s("preparing")), ("error", null())])?;
                        let app = self.clone();
                        tokio::spawn(async move {
                            if let Err(e) = app.clone().launch(&next.name).await {
                                tracing::error!("launch {}: {e:#}", next.name);
                                let _ = app.db().update(
                                    &next.name,
                                    &[("status", s("failed")), ("error", s(format!("{e:#}"))), ("ended", f(now()))],
                                );
                            }
                            app.busy.lock().unwrap().remove(&next.name);
                        });
                    }
                }
            }
        }
        // Keep the imports of running legacy runs fresh
        let due = now() - *self.last_reimport.lock().unwrap() >= self.settings.reimport_every.as_secs_f64();
        if due {
            *self.last_reimport.lock().unwrap() = now();
            // Running runs (also new ones, started by the shell queue), plus the runs that ended since the last
            // re-import, so that their import is complete
            let running = self.running_legacy_runs();
            let mut runs = running.clone();
            runs.extend(std::mem::replace(&mut *self.last_running.lock().unwrap(), running));
            if !runs.is_empty() {
                let app = self.clone();
                tokio::spawn(async move {
                    let _ = app.import(Some(runs.into_iter().collect()), false).await;
                });
            }
        }
        Ok(())
    }

    /// Legacy runs (directory names under the legacy logs) with a live training process, imported or not yet
    pub fn running_legacy_runs(&self) -> HashSet<String> {
        let trainings: Vec<_> = procs::training_processes(&self.manifest()).into_iter().filter(|p| p.kind == "training").collect();
        procs::legacy_run_names(&trainings)
            .into_iter()
            .filter(|name| self.settings.legacy_logs.join(name).join("lightning_logs").is_dir())
            .collect()
    }

    /// Snapshot, extension, spawn, monitor
    async fn launch(self: Arc<Self>, name: &str) -> Result<()> {
        self.busy.lock().unwrap().insert(name.to_string());
        let e = self.get(name)?;
        let worktree = PathBuf::from(e.worktree.as_deref().context("no worktree")?);
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run dir")?);
        std::fs::create_dir_all(&run_dir)?;
        let commit = git::snapshot(&worktree, &format!("{SNAPSHOT_MESSAGE} {name}")).await?;
        self.db().update(name, &[("snapshot_commit", s(commit.clone()))])?;

        // The extension: from the cache, else built in the worktree (and cached)
        let key = self.ext_key(&worktree, &commit).await;
        if !key.is_empty() && self.ext_from_cache(&worktree, &commit).await?.is_none() {
            let argv = self.manifest().build_argv(&self.settings.python.to_string_lossy());
            let args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
            let env = self.python_env(&worktree, None);
            let out = procs::run_with(&argv[0], &args, &worktree, &env, self.env_pass().as_deref()).await?;
            std::fs::write(run_dir.join("build.log"), out.log())?;
            out.check("building the extension (see run/build.log)")?;
            self.ext_to_cache(&worktree, &key)?;
        }
        if self.get(name)?.stop_requested {
            self.db().update(name, &[("status", s("stopped")), ("ended", f(now())), ("stop_requested", 0.into())])?;
            return Ok(());
        }

        // Detached (see LocalExecutor): the training survives the server, however the server is stopped, and is
        // adopted by the next one
        let log = run_dir.join("run.log");
        // A resume: the checkpoint (relative to the run directory) for the launcher, used once
        let resume = e.options.get("resume_from").and_then(Value::as_str).map(|c| run_dir.join(c));
        let python = self.settings.python.to_string_lossy().to_string();
        let config = self.config_path(&e)?.display().to_string();
        let argv = vec![python, "-P".into(), "-m".into(), self.settings.launch_module.clone(), "fit".into(), "--config".into(), config];
        let mut env: Vec<(String, String)> = self.python_env(&worktree, Some(&run_dir)).into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        if let Some(ckpt) = &resume {
            env.push(("EXPMGR_RESUME".into(), ckpt.display().to_string()));
        }
        if let Some(options) = e.options.as_object() {
            for (k, v) in options {
                if k.starts_with("EXPMGR_") {
                    env.push((k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())));
                }
            }
        }
        let proc = ProcSpec { argv, cwd: worktree.clone(), env, pass: self.env_pass(), log, keep_awake: true };
        let spec = LaunchSpec { commit: commit.clone(), run_dir: run_dir.clone(), proc };
        let handle = self.executor.launch(&e, &spec).await?;
        let pid = handle.pid;
        self.db().update(
            name,
            &[
                ("status", s("running")),
                ("pid", pid.into()),
                ("started", f(handle.started)),
                ("ended", null()),
                ("exit_code", null()),
                ("error", null()),
                ("stop_requested", 0.into()),
                ("executor", s(handle.executor.clone())),
                ("executor_state", s(serde_json::to_string(&handle)?)),
            ],
        )?;
        self.run_states.lock().unwrap().insert(name.to_string(), RunState::Alive);
        if resume.is_some() {
            let mut options = self.get(name)?.options;
            if let Some(o) = options.as_object_mut() {
                o.remove("resume_from");
            }
            self.db().update(name, &[("options", options.to_string().into())])?;
        }
        self.owned.lock().unwrap().insert(name.to_string());
        self.busy.lock().unwrap().remove(name);
        tracing::info!("started {name} (pid {pid}, commit {commit}{})", resume.as_ref().map(|c| format!(", resumed from {}", c.display())).unwrap_or_default());
        // Not our child (no wait status): poll; an unreachable executor is not an end
        let exit = loop {
            if let RunState::Gone { exit } = self.poll(&self.get(name)?).await {
                break exit;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        };
        self.owned.lock().unwrap().remove(name);
        self.finalize(name, exit)?;
        self.wake.notify_one();
        Ok(())
    }

    /// The process is gone: derive the final status from the stop request and the run's own record
    fn finalize(&self, name: &str, code: Option<i32>) -> Result<()> {
        let e = self.get(name)?;
        let recorded = e
            .metrics_db
            .as_deref()
            .and_then(|p| metrics::open(Path::new(p)).ok())
            .and_then(|c| metrics::meta(&c).ok())
            .unwrap_or_default();
        let run_status = recorded.get("status").and_then(Value::as_str).unwrap_or("");
        // The launcher's own record first (as before the executor), else the code the executor recorded
        let code = recorded.get("exit_code").and_then(Value::as_i64).or(code.map(i64::from));
        let status = if e.stop_requested {
            Status::Stopped
        } else if run_status == "finished" && code.unwrap_or(0) == 0 {
            Status::Finished
        } else if ended_unexpectedly(&e) && e.status != Status::Preparing {
            Status::Interrupted
        } else {
            Status::Failed
        };
        let error = if status == Status::Interrupted {
            Some("interrupted: the training ended without shutting down (machine crash, reboot or killed); resume it from its newest checkpoint".to_string())
        } else {
            (status == Status::Failed).then(|| {
            e.metrics_db
                .as_deref()
                .and_then(|p| metrics::open(Path::new(p)).ok())
                .and_then(|c| metrics::events(&c).ok())
                .and_then(|ev| ev.into_iter().rev().find(|x| x.kind == "exception"))
                .and_then(|x| x.data.and_then(|d| d.get("message").and_then(Value::as_str).map(String::from)))
                .unwrap_or_else(|| {
                    // No exception recorded (e.g. the config was rejected before training): the end of the log
                    let log = e.run_dir.as_deref().and_then(|d| std::fs::read_to_string(Path::new(d).join("run.log")).ok());
                    let last: Vec<&str> = log.as_deref().unwrap_or("").lines().filter(|l| !l.trim().is_empty()).collect();
                    let last = last[last.len().saturating_sub(3)..].join("\n");
                    format!("exit code {code:?}: {}", procs::tail(&last, 600))
                })
            })
        };
        self.db().update(
            name,
            &[
                ("status", s(status.as_str())),
                ("ended", f(now())),
                ("exit_code", code.map_or(null(), |c| c.into())),
                ("error", error.map_or(null(), s)),
                ("stop_requested", 0.into()),
            ],
        )?;
        self.run_states.lock().unwrap().remove(name);
        tracing::info!("{name} ended: {} ({code:?})", status.as_str());
        Ok(())
    }

    // --- progress ------------------------------------------------------------------------------------------------------
    /// Whether the experiment's process is alive (None: unknown, decided by the heartbeat age)
    pub fn alive(&self, e: &Experiment, legacy_running: &HashSet<String>) -> Option<bool> {
        match e.kind.as_str() {
            "imported" => {
                // Legacy runs are known by the name of their directory (the id carries the group)
                let run = e.run_dir.as_deref().and_then(|d| Path::new(d).file_name()).map(|n| n.to_string_lossy().to_string());
                run.is_some_and(|r| legacy_running.contains(&r)).then_some(true)
            }
            // The executor's last answer (the scheduler polls every active training); before the first one a running
            // training counts as alive, a preparation not yet
            _ if !e.status.active() => Some(false),
            _ => match self.run_states.lock().unwrap().get(&e.name) {
                Some(RunState::Alive) => Some(true),
                Some(RunState::Gone { .. }) => Some(false),
                Some(RunState::Unreachable { .. }) => None,
                None => Some(e.status != Status::Preparing && e.pid.is_some()),
            },
        }
    }

    pub fn progress(&self, e: &Experiment, alive: Option<bool>) -> Option<metrics::Progress> {
        let path = e.metrics_db.as_deref()?;
        let mtime = |p: &str| {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos())
        };
        let stamp = mtime(path) ^ mtime(&format!("{path}-wal")).rotate_left(1);
        if stamp == 0 {
            return None;
        }
        // Cached until the store changes; a running ETA is recomputed at most every 10 s anyway
        {
            let cache = self.progress_cache.lock().unwrap();
            if let Some(((st, al), p)) = cache.get(path) {
                if *st == stamp && *al == alive {
                    return Some(p.clone());
                }
            }
        }
        let conn = metrics::open(Path::new(path)).ok()?;
        let p = metrics::progress(&conn, alive, now()).ok()?;
        self.progress_cache.lock().unwrap().insert(path.to_string(), ((stamp, alive), p.clone()));
        Some(p)
    }

    // --- import --------------------------------------------------------------------------------------------------------
    /// Import legacy TensorBoard runs (all, or the given ones) and register them
    pub async fn import(&self, runs: Option<Vec<String>>, if_changed: bool) -> Result<Value> {
        let _guard = self.import_lock.lock().await;
        let job = self.db().job_start(None, "import")?;
        let out_dir = self.settings.imported_dir();
        let logs = self.settings.legacy_logs.display().to_string();
        let out = out_dir.display().to_string();
        let mut args = vec!["-m", "expmgr.importer", "--logs", logs.as_str(), "--out", out.as_str()];
        if if_changed {
            args.push("--if-changed");
        }
        let runs = runs.unwrap_or_default();
        for r in &runs {
            args.extend(["--run", r.as_str()]);
        }
        let ignored = self.ignored_runs();
        for r in &ignored {
            args.extend(["--skip", r.as_str()]);
        }
        // The key metrics are logged once per validation: the first a run has marks its validation ends
        let manifest = self.manifest();
        for m in &manifest.summary {
            args.extend(["--val-tag", m.tag.as_str()]);
        }
        let repo = self.settings.repo.clone();
        let result = self.python(&repo, &args).await;
        let (ok, log, value) = match result {
            Ok(o) if o.ok => {
                let value: Value = serde_json::from_str(o.stdout.lines().last().unwrap_or("[]")).unwrap_or(json!([]));
                (true, o.log(), value)
            }
            Ok(o) => (false, o.log(), Value::Null),
            Err(e) => (false, format!("{e:#}"), Value::Null),
        };
        if let Some(items) = value.as_array() {
            let db = self.db();
            for item in items {
                if item.get("error").is_some() {
                    continue;
                }
                if let Some(run) = item.get("run").and_then(Value::as_str) {
                    if ignored.iter().any(|r| r == run) {
                        continue;
                    }
                    let db_path = out_dir.join(run).join("metrics.db");
                    if db_path.exists() {
                        let source = self.settings.legacy_logs.join(run);
                        db.upsert_imported(run, &source.to_string_lossy(), &db_path.to_string_lossy())?;
                    }
                }
            }
        }
        self.db().job_end(job, ok, &procs::tail(&log, 4000), Some(&value))?;
        if !ok {
            bail!("import failed: {}", procs::tail(&log, 2000));
        }
        Ok(value)
    }

    // --- render --------------------------------------------------------------------------------------------------------
    /// The code an imported (legacy) run ran with: the queue scripts (`training_logs/configs-*/run_*.sh`) name it as
    /// `<run>:code-<x>` or, in a script that mentions the run, as the only `training_logs/code-<x>` worktree
    pub fn legacy_code_dir(&self, e: &Experiment) -> Option<PathBuf> {
        // The worktree chosen for an earlier render of this run
        if let Some(w) = e.worktree.as_deref().map(PathBuf::from).filter(|w| w.is_dir()) {
            return Some(w);
        }
        let run = Path::new(e.run_dir.as_deref()?).file_name()?.to_string_lossy().to_string();
        let logs = &self.settings.legacy_logs;
        let mut scripts: Vec<PathBuf> = std::fs::read_dir(logs)
            .ok()?
            .flatten()
            .map(|d| d.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("configs-")))
            .flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()))
            .filter(|f| f.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("run_") && n.ends_with(".sh") }))
            .collect();
        scripts.sort();
        let word = |text: &str, at: usize, len: usize| {
            let ok = |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '-' || c == '_'));
            ok(text[..at].chars().next_back()) && ok(text[at + len..].chars().next())
        };
        let code_name = |s: &str| s.chars().take_while(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.')).collect::<String>();
        let mut fallback = None;
        for script in scripts {
            let Ok(text) = std::fs::read_to_string(&script) else { continue };
            // Without comments (they mention other runs)
            let text: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).map(|l| format!("{l}\n")).collect();
            let mentions: Vec<usize> = text.match_indices(&run).map(|(i, _)| i).filter(|&i| word(&text, i, run.len())).collect();
            for &i in &mentions {
                if let Some(rest) = text[i + run.len()..].strip_prefix(":code-") {
                    let dir = logs.join(format!("code-{}", code_name(rest)));
                    if dir.is_dir() {
                        return Some(dir);
                    }
                }
            }
            if !mentions.is_empty() && fallback.is_none() {
                let mut dirs: Vec<String> = text.match_indices("training_logs/code-").map(|(i, m)| code_name(&text[i + m.len()..])).collect();
                dirs.sort();
                dirs.dedup();
                if let [only] = dirs.as_slice() {
                    let dir = logs.join(format!("code-{only}"));
                    if dir.is_dir() {
                        fallback = Some(dir);
                    }
                }
            }
        }
        fallback
    }

    /// The worktrees of the repository (candidates for the code of a render)
    pub async fn worktrees(&self) -> Vec<PathBuf> {
        let out = procs::run("git", &["worktree", "list", "--porcelain"], &self.settings.repo, &[]).await;
        out.map(|o| o.stdout.lines().filter_map(|l| l.strip_prefix("worktree ")).map(PathBuf::from).collect()).unwrap_or_default()
    }

    /// Render frames from a checkpoint (CPU). `samples`: dataset indices or sample tokens separated by commas or
    /// whitespace; empty or `random`: a random sample. `code`: the worktree to run with (imported runs; default: the
    /// one the queue scripts name)
    pub async fn render_job(self: &Arc<Self>, name: &str, ckpt: &str, samples: &str, split: &str, code: Option<&str>) -> Result<i64> {
        let e = self.get(name)?;
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run dir")?);
        let ckpt_path = run_dir.join(ckpt);
        let ckpt_path = ckpt_path.canonicalize().with_context(|| format!("checkpoint {ckpt}"))?;
        if !ckpt_path.starts_with(run_dir.canonicalize()?) || !ckpt.ends_with(".ckpt") {
            bail!("the checkpoint must be a .ckpt file inside the run directory");
        }
        // Dataset indices, nuScenes sample tokens (32 hex digits) or `random`
        let valid = |i: &str| {
            i == "random" || i.parse::<u32>().is_ok() || (i.len() == 32 && i.chars().all(|c| c.is_ascii_hexdigit()))
        };
        let mut items: Vec<&str> = samples.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|i| !i.is_empty()).collect();
        if items.is_empty() {
            items.push("random");
        }
        if items.len() > 20 || !items.iter().all(|i| valid(i)) {
            bail!("samples: up to 20 dataset indices, sample tokens or `random`, separated by spaces or commas");
        }
        if !matches!(split, "val" | "train") {
            bail!("split must be val or train");
        }
        let (worktree, config) = match e.kind.as_str() {
            "managed" => {
                if code.is_some_and(|c| !c.is_empty()) {
                    bail!("a managed experiment renders with its own worktree");
                }
                (PathBuf::from(e.worktree.as_deref().context("no worktree")?), self.config_path(&e)?)
            }
            _ => {
                // The config LightningCLI saved next to the checkpoints of this version
                let config = ckpt_path.ancestors().map(|d| d.join("config.yaml")).find(|p| p.starts_with(&run_dir) && p.is_file());
                let config = config.context("no config.yaml next to the checkpoint")?;
                let worktree = match code.filter(|c| !c.is_empty()) {
                    Some(c) => {
                        let c = PathBuf::from(c);
                        if !self.worktrees().await.contains(&c) {
                            bail!("{} is not a worktree of the repository", c.display());
                        }
                        // Remembered as the code of this run
                        self.db().update(name, &[("worktree", s(c.display().to_string()))])?;
                        c
                    }
                    None => self.legacy_code_dir(&e).context("unknown code of this run: choose its worktree")?,
                };
                (worktree, config)
            }
        };
        let config = config.display().to_string();
        let db_path = e.metrics_db.clone().context("no metrics store")?;
        let (ckpt, samples) = (ckpt_path.display().to_string(), items.join(","));
        let args = [
            "-m", "expmgr.render", "--config", &config, "--ckpt", &ckpt, "--db", &db_path, "--indices", &samples,
            "--split", split,
        ];
        self.spawn_python_job(Some(name), "render", worktree, &args, None, None, None)
    }
}

/// One ledger at a time (each uses a few CPU threads next to a training); later requests wait in line
static LEDGER_SLOT: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

impl App {
    /// Build the object ledger of a checkpoint (`python -m expmgr.ledger`) into `<run dir>/ledgers/`
    pub async fn ledger_job(self: &Arc<Self>, name: &str, ckpt: &str, split: &str, frames: u32, probes: bool, code: Option<&str>) -> Result<i64> {
        let e = self.get(name)?;
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run dir")?);
        let ckpt_path = run_dir.join(ckpt).canonicalize().with_context(|| format!("checkpoint {ckpt}"))?;
        if !ckpt_path.starts_with(run_dir.canonicalize()?) || !ckpt.ends_with(".ckpt") {
            bail!("the checkpoint must be a .ckpt file inside the run directory");
        }
        if !matches!(split, "val" | "train") {
            bail!("split must be val or train");
        }
        if !(10..=6100).contains(&frames) {
            bail!("frames: 10 to 6100");
        }
        let (worktree, config) = match e.kind.as_str() {
            "managed" => (PathBuf::from(e.worktree.as_deref().context("no worktree")?), self.config_path(&e)?),
            _ => {
                let config = ckpt_path.ancestors().map(|d| d.join("config.yaml")).find(|p| p.starts_with(&run_dir) && p.is_file());
                let config = config.context("no config.yaml next to the checkpoint")?;
                // The code: given (a worktree of the repository; not remembered) or the guess of the run's worktree
                let worktree = match code.filter(|c| !c.is_empty()) {
                    Some(c) => {
                        let c = PathBuf::from(c);
                        if !self.worktrees().await.contains(&c) {
                            bail!("{} is not a worktree of the repository", c.display());
                        }
                        c
                    }
                    None => self.legacy_code_dir(&e).context("unknown code of this run: choose its worktree")?,
                };
                (worktree, config)
            }
        };
        let stem = ckpt_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let stem: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        let mtime = std::fs::metadata(&ckpt_path)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let dir = crate::ledger::dir(&run_dir);
        std::fs::create_dir_all(&dir)?;
        let out = dir.join(format!("{stem}-{split}-{frames}-{mtime}.db"));
        let split = split_static(split);
        let (config, ckpt, out) = (config.display().to_string(), ckpt_path.display().to_string(), out.display().to_string());
        let frames = frames.to_string();
        let mut args = vec![
            "-m", "expmgr.ledger", "--config", &config, "--ckpt", &ckpt, "--out", &out, "--split", split,
            "--frames", &frames, "--experiment", name,
        ];
        if !probes {
            args.push("--no-probes");
        }
        // A cancelled ledger leaves no partial file behind
        let partial = PathBuf::from(format!("{out}.partial"));
        let result = json!({"ledger": out});
        let total: u32 = frames.parse().unwrap_or(0);
        let job = self.spawn_python_job(Some(name), "ledger", worktree, &args, Some(&LEDGER_SLOT), Some(partial.clone()), Some(result))?;
        self.job_frames.lock().unwrap().insert(job, (partial, total));
        if !self.job_procs.lock().unwrap().contains_key(&job) {
            self.job_frames.lock().unwrap().remove(&job); // it ended already
        }
        Ok(job)
    }
}

/// A rebase report as plain text (the job log)
fn rebase_log(r: &Value) -> String {
    let mut out = format!(
        "{}: {} ({} -> {} {})\n",
        r["name"].as_str().unwrap_or(""),
        r["result"].as_str().or(r["error"].as_str()).unwrap_or(""),
        r["old_base"].as_str().unwrap_or("").get(..10).unwrap_or(""),
        r["onto"].as_str().unwrap_or(""),
        r["new_base"].as_str().unwrap_or("").get(..10).unwrap_or(""),
    );
    if let Some(files) = r["conflicts"].as_array() {
        out += "conflicting files:\n";
        files.iter().for_each(|f| out += &format!("  {}\n", f.as_str().unwrap_or("")));
    }
    if let Some(ext) = r["extension"].as_str() {
        out += &format!("extension: {ext}\n");
    }
    match &r["default_changes"] {
        Value::Array(changes) => {
            out += &format!("{} default config values changed between the bases\n", changes.len());
            for c in changes {
                out += &format!("  {} {}: {} -> {}\n", c["status"].as_str().unwrap_or(""), c["path"].as_str().unwrap_or(""), c["old"], c["new"]);
            }
        }
        Value::Object(o) => out += &format!("default config diff unavailable: {}\n", o.get("error").and_then(Value::as_str).unwrap_or("")),
        _ => {}
    }
    if r["validation"]["valid"] == false {
        out += &format!("the config is invalid on the new base (status now {}):\n{}\n", r["status"].as_str().unwrap_or(""), r["validation"]["log"].as_str().unwrap_or(""));
    } else if r["validation"]["valid"] == true {
        out += "the config is valid on the new base\n";
    }
    out
}

fn split_static(split: &str) -> &'static str {
    if split == "train" { "train" } else { "val" }
}

struct BusyGuard<'a> {
    app: &'a App,
    name: String,
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.app.busy.lock().unwrap().remove(&self.name);
    }
}

/// Point `default_root_dir` and every `save_dir` of the config at the run directory (the launcher enforces this as
/// well; rewriting keeps the stored config truthful)
pub fn rewrite_output_paths(config: &str, run_dir: &Path) -> String {
    let run = run_dir.display().to_string();
    let mut out: Vec<String> = config
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            for key in ["default_root_dir:", "save_dir:"] {
                if let Some(rest) = trimmed.strip_prefix(key) {
                    let value = rest.trim();
                    if !value.is_empty() && value != "null" {
                        let indent = &line[..line.len() - trimmed.len()];
                        return format!("{indent}{key} {run}");
                    }
                }
            }
            line.to_string()
        })
        .collect();
    if config.ends_with('\n') {
        out.push(String::new());
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_paths_are_rewritten() {
        let config = "trainer:\n  default_root_dir: /old\n  logger:\n  - class_path: X\n    init_args:\n      save_dir: /old/x\n      sub_dir: null\n  other: null\n";
        let out = rewrite_output_paths(config, Path::new("/new/run"));
        assert_eq!(
            out,
            "trainer:\n  default_root_dir: /new/run\n  logger:\n  - class_path: X\n    init_args:\n      save_dir: /new/run\n      sub_dir: null\n  other: null\n"
        );
    }
}
