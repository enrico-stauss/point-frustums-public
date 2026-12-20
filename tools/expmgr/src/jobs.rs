//! Detached jobs: commands that expmgr starts through the executor like a training (own process group, outlive the
//! server, adopted by the next one), in slots counted from the database per (executor, slot). A job is a `[[jobs]]`
//! entry of the manifest (validated parameters, an optional `check`), or a built-in job that builds its spec itself
//! (`datasets.describe`). The render and ledger routes start the manifest's jobs that produce their data types.
//!
//! The contract with the job's process (environment variables):
//! - `EXPMGR_PROGRESS`: a file the job rewrites atomically with `{done, total|null, unit, phase?, message?,
//!   safe_to_cancel?}`; the server adds started, seconds_per_unit and eta.
//! - `EXPMGR_RESULT`: a file with the JSON result, stored as the job's result when it ends.
//! - `EXPMGR_JOB_ID`, `EXPMGR_REPO`, `EXPMGR_RUN_DIR` (experiment scopes).
//! - Cancel: SIGTERM to the job's process alone (it stops its workers at a safe point), SIGKILL to its process group
//!   `kill_after_s` later. Exit code 3, or any end after a cancel request, is `cancelled`; 0 is `done`.
//!
//! Policy lives here (params, check, slots, the pre-start hook, cancel escalation, final status); the executor only
//! starts, polls and signals.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::app::App;
use crate::db::{Experiment, Job, now};
use crate::executor::{Handle, ProcSpec, RunState, Signal};
use crate::manifest::{JobDef, Piece, Scope, param_text};
use crate::procs;

/// What a detached job runs (stored as `jobs.spec`)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    pub kind: String,
    pub experiment: Option<String>,
    pub slot: Option<String>,
    pub executor: String,
    pub argv: Vec<String>,
    pub cwd: PathBuf,
    /// Set in the job's environment (besides the inherited `[env].pass` allowlist)
    pub env: Vec<(String, String)>,
    /// The check (expanded), run again right before the start with `params_path` appended
    #[serde(default)]
    pub check: Option<Vec<String>>,
    #[serde(default)]
    pub params_path: Option<PathBuf>,
    /// Removed (and `<out>.partial`) when the job is cancelled
    #[serde(default)]
    pub out: Option<PathBuf>,
    /// Locations it reads, writes and the space it needs (static, or from the check): for the pre-start hook
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    #[serde(default)]
    pub disk: Vec<DiskNeed>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub estimate_s: Option<f64>,
    pub kill_after_s: u64,
    pub log: PathBuf,
    pub progress: PathBuf,
    pub result: PathBuf,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DiskNeed {
    pub path: String,
    /// Checks written in Python may print a float (2.2e10)
    #[serde(deserialize_with = "bytes_from_number")]
    pub bytes: u64,
}

fn bytes_from_number<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let v = f64::deserialize(d)?;
    if !v.is_finite() || v < 0.0 {
        return Err(serde::de::Error::custom(format!("bytes: a number of bytes, not {v}")));
    }
    Ok(v.round() as u64)
}

/// What a check prints: whether the job may run, and what it would run and touch
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    pub ok: bool,
    #[serde(default)]
    pub errors: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Run this instead of the argv template
    #[serde(default)]
    pub argv: Option<Vec<String>>,
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    #[serde(default)]
    pub disk: Vec<DiskNeed>,
    #[serde(default)]
    pub estimate_s: Option<f64>,
}

/// The answer of a pre-start hook (locks, disk space: plan 3) for a job whose slot is free
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gate {
    Go,
    /// Not yet (the reason is shown while it waits); asked again at the next tick
    Wait(String),
    Fail(String),
}

/// Called with the job about to start and the jobs (id, spec) that hold a slot or run (on any slot)
pub type PreStartHook = Arc<dyn Fn(&JobSpec, &[(i64, JobSpec)]) -> Gate + Send + Sync>;

/// A job of the manifest to check or run
#[derive(Clone, Debug, Default, Deserialize)]
pub struct JobRequest {
    #[serde(default)]
    pub kind: String,
    pub experiment: Option<String>,
    /// A checkpoint, relative to the run directory (checkpoint scope)
    pub ckpt: Option<String>,
    #[serde(default)]
    pub params: Value,
    /// The worktree to run an imported run with (default: the one chosen before, or the queue scripts' guess)
    #[serde(default)]
    pub code: Option<String>,
}

/// The experiment, code, config and checkpoint a job runs against
#[derive(Default)]
pub struct Target {
    pub experiment: Option<Experiment>,
    pub worktree: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub ckpt: Option<PathBuf>,
}

/// The placeholder values of a job (missing ones are an error where they are used)
type Vars = HashMap<String, String>;

pub fn expand(template: &str, vars: &Vars) -> Result<String> {
    let mut out = String::new();
    for piece in crate::manifest::pieces(template)? {
        match piece {
            Piece::Text(t) => out.push_str(&t),
            Piece::Var(name) => {
                out.push_str(vars.get(name).with_context(|| format!("{{{name}}} is not known for this job ({template:?})"))?)
            }
        }
    }
    Ok(out)
}

fn expand_all(templates: &[String], vars: &Vars) -> Result<Vec<String>> {
    templates.iter().map(|t| expand(t, vars)).collect()
}

/// A checkpoint file name as it may appear in a file name
pub fn ckpt_stem(ckpt: &Path) -> String {
    let stem = ckpt.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

fn tail_of_file(path: &Path, chars: usize) -> String {
    std::fs::read(path).map(|b| procs::tail(&String::from_utf8_lossy(&b), chars)).unwrap_or_default()
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

impl App {
    fn jobs_dir(&self) -> PathBuf {
        self.settings.state.join("jobs")
    }

    pub fn add_pre_start_hook(&self, hook: PreStartHook) {
        self.pre_start.write().unwrap_or_else(|e| e.into_inner()).push(hook);
    }

    /// The experiment, its code and config, and the checkpoint (inside its run directory). `code`: the worktree to
    /// run an imported run with (default: the one the queue scripts name)
    pub async fn job_target(&self, experiment: Option<&str>, ckpt: Option<&str>, code: Option<&str>) -> Result<Target> {
        let Some(name) = experiment else {
            ensure!(ckpt.is_none(), "a checkpoint needs its experiment");
            return Ok(Target::default());
        };
        let e = self.get(name)?;
        let run_dir = e.run_path()?;
        let ckpt = match ckpt.filter(|c| !c.is_empty()) {
            Some(c) => {
                let path = crate::files::canonicalize(&self.fetch_checkpoint(&e, c).await?).with_context(|| format!("checkpoint {c}"))?;
                ensure!(path.starts_with(crate::files::canonicalize(&run_dir)?), "the checkpoint {c} resolves outside the run directory of {name}");
                Some(path)
            }
            None => None,
        };
        let code = code.filter(|c| !c.is_empty());
        let (worktree, config) = if e.kind == "managed" {
            ensure!(code.is_none(), "a managed experiment runs with its own worktree");
            (Some(e.worktree_dir()?), Some(self.config_path(&e)?))
        } else {
            // The config LightningCLI saved next to the checkpoints of this version
            let config = ckpt.as_ref().and_then(|c| c.ancestors().map(|d| d.join("config.yaml")).find(|p| p.starts_with(&run_dir) && p.is_file()));
            let worktree = match code {
                Some(c) => {
                    let c = PathBuf::from(c);
                    if !self.worktrees().await.contains(&c) {
                        bail!("{} is not a worktree of the repository", c.display());
                    }
                    Some(c)
                }
                None => self.legacy_code_dir(&e),
            };
            (worktree, config)
        };
        Ok(Target { experiment: Some(e), worktree, run_dir: Some(run_dir), config, ckpt })
    }

    /// The environment of a job's process (and of its check): PYTHONPATH with its code, EXPMGR_REPO/RUN_DIR
    pub(crate) fn job_base_env(&self, t: &Target) -> Vec<(String, String)> {
        let code = t.worktree.clone().unwrap_or_else(|| self.settings.repo.clone());
        self.python_env(&code, t.run_dir.as_deref()).into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    // --- manifest jobs -------------------------------------------------------------------------------------------------
    /// Validate a request against its `[[jobs]]` entry: the definition, the target, the values of the parameters and
    /// the placeholders known before the job exists
    async fn prepare_job(&self, req: &JobRequest) -> Result<(JobDef, Target, Value, Vars)> {
        let def = self.manifest().job(&req.kind).cloned().with_context(|| format!("no job kind {:?} in {}", req.kind, crate::manifest::FILE))?;
        self.executors.get(&def.executor).with_context(|| format!("job {}", def.kind))?;
        match def.scope {
            Scope::Global => ensure!(req.experiment.is_none() && req.ckpt.is_none(), "job {} takes no experiment", def.kind),
            Scope::Experiment => ensure!(req.experiment.is_some() && req.ckpt.is_none(), "job {} needs an experiment (and no checkpoint)", def.kind),
            Scope::Checkpoint => ensure!(req.experiment.is_some() && req.ckpt.is_some(), "job {} needs an experiment and a checkpoint", def.kind),
        }
        let given = match &req.params {
            Value::Null => serde_json::Map::new(),
            Value::Object(m) => m.clone(),
            _ => bail!("params: an object"),
        };
        let mut errors = vec![];
        for name in given.keys() {
            if !def.params.iter().any(|p| &p.name == name) {
                errors.push(format!("{name}: no such parameter"));
            }
        }
        let mut params = serde_json::Map::new();
        for p in &def.params {
            match p.value(given.get(&p.name)) {
                Ok(v) => {
                    params.insert(p.name.clone(), v);
                }
                Err(e) => errors.push(format!("{e:#}")),
            }
        }
        if !errors.is_empty() {
            bail!("{}", errors.join("; "));
        }
        let t = self.job_target(req.experiment.as_deref(), req.ckpt.as_deref(), req.code.as_deref()).await?;
        if def.scope != Scope::Global && def.cwd() == crate::manifest::Cwd::Worktree {
            ensure!(t.worktree.as_ref().is_some_and(|w| w.is_dir()), "unknown code of this run (no worktree)");
        }
        let mut vars = Vars::new();
        vars.insert("python".into(), self.settings.python.display().to_string());
        vars.insert("repo".into(), self.settings.repo.display().to_string());
        let path = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string());
        for (k, v) in [
            ("experiment", t.experiment.as_ref().map(|e| e.name.clone())),
            ("worktree", path(&t.worktree)),
            ("run_dir", path(&t.run_dir)),
            ("config", path(&t.config)),
            ("ckpt", path(&t.ckpt)),
            ("ckpt_stem", t.ckpt.as_deref().map(ckpt_stem)),
            ("metrics_db", t.experiment.as_ref().and_then(|e| e.metrics_db.clone())),
        ] {
            if let Some(v) = v {
                vars.insert(k.into(), v);
            }
        }
        if let Some(c) = &t.ckpt {
            let mtime = std::fs::metadata(c)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs();
            vars.insert("ckpt_mtime".into(), mtime.to_string());
        }
        for (k, v) in &params {
            vars.insert(format!("param.{k}"), param_text(v));
        }
        Ok((def, t, Value::Object(params), vars))
    }

    fn job_cwd(&self, def: &JobDef, t: &Target) -> PathBuf {
        match (def.cwd(), &t.worktree) {
            (crate::manifest::Cwd::Worktree, Some(w)) => w.clone(),
            _ => self.settings.repo.clone(),
        }
    }

    /// Run a check: `check + [params file]` in the job's cwd; its stdout is the result
    async fn run_check(&self, check: &[String], cwd: &Path, env: &[(String, String)], params: &Path) -> Result<CheckResult> {
        let mut args: Vec<&str> = check[1..].iter().map(String::as_str).collect();
        let params = params.display().to_string();
        args.push(&params);
        let env: Vec<(&str, String)> = env.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let pass = self.env_pass();
        let run = procs::run_with(&check[0], &args, cwd, &env, pass.as_deref());
        let out = tokio::time::timeout(std::time::Duration::from_secs(120), run).await.context("the check took over 120 s")??;
        let parsed: Result<CheckResult, _> = serde_json::from_str(out.stdout.trim());
        match parsed {
            Ok(r) if out.ok => Ok(r),
            _ => bail!("the check failed ({:?}): {}", out.code, procs::tail(&out.log(), 2000)),
        }
    }

    /// Run a check with the parameters in a temporary file (removed after)
    async fn check_with_params(&self, check: &[String], cwd: &Path, env: &[(String, String)], params: &Value) -> Result<CheckResult> {
        let file = tempfile_path(&self.jobs_dir(), "check")?;
        std::fs::write(&file, serde_json::to_vec(params)?)?;
        let r = self.run_check(check, cwd, env, &file).await;
        let _ = std::fs::remove_file(&file);
        r
    }

    /// Check a job without running it: the parameters, and the project's check if it has one (else the command it
    /// would run). Invalid parameters are a result with errors, not an error
    pub async fn check_job(&self, req: &JobRequest) -> Result<CheckResult> {
        let (def, t, params, mut vars) = match self.prepare_job(req).await {
            Ok(p) => p,
            Err(e) if self.manifest().job(&req.kind).is_some() => {
                return Ok(CheckResult { ok: false, errors: vec![format!("{e:#}")], ..Default::default() });
            }
            Err(e) => return Err(e),
        };
        let cwd = self.job_cwd(&def, &t);
        if let Some(check) = &def.check {
            return self.check_with_params(&expand_all(check, &vars)?, &cwd, &self.job_base_env(&t), &params).await;
        }
        vars.insert("job_id".into(), "{job_id}".into());
        if let Some(out) = &def.out {
            vars.insert("out".into(), cwd.join(expand(out, &vars)?).display().to_string());
        }
        Ok(CheckResult {
            ok: true,
            argv: Some(expand_all(&def.argv, &vars)?),
            reads: expand_all(&def.reads, &vars)?,
            writes: expand_all(&def.writes, &vars)?,
            ..Default::default()
        })
    }

    /// Queue a job of the manifest (it starts when its slot is free); its check must pass first. The same request
    /// (kind, experiment, parameters) as a job that is queued or running, or whose check is in flight, is refused: a
    /// second click must not start the work twice
    pub async fn run_job(&self, req: &JobRequest) -> Result<i64> {
        let (def, t, params, mut vars) = self.prepare_job(req).await?;
        let experiment = t.experiment.as_ref().map(|e| e.name.clone());
        let same = |j: &crate::db::Job| j.kind == def.kind && j.experiment == experiment && j.params.as_ref() == Some(&params);
        if let Some(j) = self.db().detached_jobs()?.iter().find(|j| same(j)) {
            bail!("job {} ({}) with these parameters is already {}; wait for it or cancel it", j.id, j.kind, if j.started.is_some() { "running" } else { "queued" });
        }
        // The same request while its check runs (a busy mark, released when this returns)
        let key = format!("job {} {} {params}", def.kind, experiment.as_deref().unwrap_or(""));
        let _checking = self.mark_busy(&key).map_err(|_| anyhow::anyhow!("a {} job with these parameters is being submitted already (its check runs)", def.kind))?;
        let cwd = self.job_cwd(&def, &t);
        let env = self.job_base_env(&t);
        let check = def.check.as_ref().map(|c| expand_all(c, &vars)).transpose()?;
        let checked = match &check {
            Some(c) => {
                let r = self.check_with_params(c, &cwd, &env, &params).await?;
                ensure!(r.ok, "the check refused: {}", r.errors.join("; "));
                // Locations that are none, or space that is missing now, refuse it; locks only make it wait
                self.refuse_job(&JobSpec { reads: r.reads.clone(), writes: r.writes.clone(), disk: r.disk.clone(), ..Default::default() })?;
                Some(r)
            }
            None => None,
        };
        let id = self.db().job_insert(experiment.as_deref(), &def.kind, def.slot.as_deref(), &def.executor, &params)?;
        let spec = (|| -> Result<JobSpec> {
            vars.insert("job_id".into(), id.to_string());
            let out = def.out.as_ref().map(|o| expand(o, &vars).map(|o| cwd.join(o))).transpose()?;
            if let Some(o) = &out {
                vars.insert("out".into(), o.display().to_string());
            }
            let params_path = self.jobs_dir().join(format!("{id}.params.json"));
            std::fs::create_dir_all(self.jobs_dir())?;
            std::fs::write(&params_path, serde_json::to_vec(&params)?)?;
            let mut spec = JobSpec {
                kind: def.kind.clone(),
                experiment: experiment.clone(),
                slot: def.slot.clone(),
                executor: def.executor.clone(),
                argv: expand_all(&def.argv, &vars)?,
                cwd: cwd.clone(),
                env: env.clone(),
                check: check.clone(),
                params_path: Some(params_path),
                out,
                reads: expand_all(&def.reads, &vars)?,
                writes: expand_all(&def.writes, &vars)?,
                kill_after_s: def.kill_after_s,
                ..Default::default()
            };
            if let Some(r) = checked.clone() {
                apply_check(&mut spec, r);
            }
            let invalid: Vec<String> = spec.reads.iter().chain(&spec.writes).flat_map(|l| crate::locks::invalid(std::slice::from_ref(l))).collect();
            ensure!(invalid.is_empty(), "{}", invalid.join("; "));
            Ok(spec)
        })();
        self.register_job(id, spec)
    }

    // --- built-in and common -------------------------------------------------------------------------------------------
    /// Queue a job whose spec its caller built (`datasets.describe`): the runner fills in its files and environment
    pub fn submit_job(&self, mut spec: JobSpec) -> Result<i64> {
        if spec.executor.is_empty() {
            spec.executor = "local".into();
        }
        let id = self.db().job_insert(spec.experiment.as_deref(), &spec.kind, spec.slot.as_deref(), &spec.executor, &json!({}))?;
        self.register_job(id, Ok(spec))
    }

    /// Give an inserted job its files and environment and store its spec (a job whose spec failed is failed)
    fn register_job(&self, id: i64, spec: Result<JobSpec>) -> Result<i64> {
        let dir = self.jobs_dir();
        let spec = spec.and_then(|mut spec| {
            std::fs::create_dir_all(&dir)?;
            spec.log = dir.join(format!("{id}.log"));
            spec.progress = dir.join(format!("{id}.progress.json"));
            spec.result = dir.join(format!("{id}.result.json"));
            spec.env.extend([
                ("EXPMGR_JOB_ID".to_string(), id.to_string()),
                ("EXPMGR_PROGRESS".to_string(), spec.progress.display().to_string()),
                ("EXPMGR_RESULT".to_string(), spec.result.display().to_string()),
            ]);
            self.db().job_set_spec(id, &serde_json::to_value(&spec)?, &spec.log.display().to_string(), &spec.progress.display().to_string())?;
            Ok(spec)
        });
        if let Err(e) = spec {
            self.db().job_finish(id, "failed", &format!("{e:#}"), None)?;
            return Err(e);
        }
        self.job_wake.notify_one();
        Ok(id)
    }

    pub fn job_spec(j: &Job) -> Option<JobSpec> {
        serde_json::from_value(j.spec.clone()?).ok()
    }

    fn job_handle(j: &Job) -> Option<Handle> {
        serde_json::from_value(j.executor_state.clone()?).ok()
    }

    /// The executor of a started job; one this server lacks is logged, and the job keeps its slot (it may run on)
    fn job_executor(&self, j: &Job) -> Option<Arc<dyn crate::executor::Executor>> {
        self.executors.get(&j.executor).inspect_err(|err| tracing::error!("job {}: {err:#}", j.id)).ok()
    }

    // --- runner --------------------------------------------------------------------------------------------------------
    pub async fn job_runner(self: Arc<Self>) {
        if let Err(e) = self.recover_jobs().await {
            tracing::error!("jobs: recover: {e:#}");
        }
        loop {
            if let Err(e) = self.jobs_tick().await {
                tracing::error!("jobs: {e:#}");
            }
            tokio::select! {
                _ = tokio::time::sleep(self.settings.tick) => {}
                _ = self.job_wake.notified() => {}
            }
        }
    }

    /// Jobs a previous server process was starting (`started` set, no handle stored): the process may run, so adopt it
    /// by its log if the executor finds one started since; only if not, the job failed. Before, such a job was failed
    /// while its process could run on, and its locks were released for a second writer of the same data
    async fn recover_jobs(&self) -> Result<()> {
        let jobs = self.db().detached_jobs()?;
        for j in jobs.iter().filter(|j| j.executor_state.is_none()) {
            let (Some(started), Some(spec)) = (j.started, Self::job_spec(j)) else { continue };
            let Some(x) = self.job_executor(j) else { continue };
            match x.adopt(&spec.log, started).await {
                Some(h) => {
                    self.db().job_started(j.id, &serde_json::to_value(&spec)?, &serde_json::to_value(&h)?, h.started)?;
                    tracing::warn!("job {} ({}): adopted its process ({}), started before the server went down", j.id, spec.kind, x.describe(&h));
                }
                None => self.db().job_finish(j.id, "failed", "(server restarted while starting it; no process was found)", None)?,
            }
        }
        Ok(())
    }

    /// Poll started jobs (finish gone ones, escalate cancels) and return `(pending, finished_ids)`
    async fn poll_running_jobs<'a>(&self, jobs: &'a [Job]) -> (Vec<&'a Job>, HashSet<i64>) {
        let (mut pending, mut finished) = (vec![], HashSet::new());
        for j in jobs {
            let Some(h) = Self::job_handle(j) else {
                pending.push(j);
                continue;
            };
            let Some(x) = self.job_executor(j) else { continue };
            let state = x.poll(&h).await.state;
            if matches!(state, RunState::Alive | RunState::Gone { .. }) {
                if let Err(err) = x.sync(&h, &self.jobs_dir()).await {
                    tracing::warn!("job {}: sync: {err:#}", j.id);
                }
            }
            let result = match state {
                RunState::Gone { exit } => self.finish_job(j, &*x, &h, exit).await.map(|()| {
                    finished.insert(j.id);
                }),
                RunState::Alive => {
                    let kill_after = Self::job_spec(j).map_or(5, |s| s.kill_after_s) as f64;
                    if j.cancelled_at.is_some_and(|t| now() >= t + kill_after) {
                        x.signal(&h, Signal::Kill).await.map(|_| ())
                    } else {
                        Ok(())
                    }
                }
                // A host that does not answer, or a queue of the executor's own: the job keeps its slot
                RunState::Unreachable { .. } | RunState::Pending { .. } => Ok(()),
            };
            if let Err(err) = result {
                tracing::error!("job {}: {err:#}", j.id);
            }
        }
        (pending, finished)
    }

    /// Finish the jobs whose process ended, escalate cancels, and start waiting jobs whose slot is free. An error with
    /// one job is logged and the others go on (it would otherwise stop every later job from finishing or starting)
    pub async fn jobs_tick(self: &Arc<Self>) -> Result<()> {
        let jobs: Vec<Job> = self.db().detached_jobs()?;
        let (pending, finished) = self.poll_running_jobs(&jobs).await;
        let slots = self.manifest().slots();
        let mut used: HashMap<String, u32> = HashMap::new();
        {
            let starting = self.job_starting.lock().unwrap();
            for j in jobs.iter().filter(|j| !finished.contains(&j.id) && (j.executor_state.is_some() || starting.contains(&j.id))) {
                if let Some(s) = &j.slot {
                    *used.entry(s.clone()).or_default() += 1;
                }
            }
        }
        // Gate and reserve each pending job sequentially (oldest first by id) before inserting into `job_starting`, so
        // concurrent starts across slots cannot see each other as blockers and livelock or double-count disk needs
        for j in pending {
            if self.job_starting.lock().unwrap().contains(&j.id) {
                continue;
            }
            if j.cancelled_at.is_some() {
                if let Err(err) = self.db().job_finish(j.id, "cancelled", "cancelled before it started", None) {
                    tracing::error!("job {}: {err:#}", j.id);
                }
                self.job_waiting.lock().unwrap().remove(&j.id);
                continue;
            }
            if j.slot.as_ref().is_some_and(|s| used.get(s).copied().unwrap_or(0) >= slots.get(s).copied().unwrap_or(1)) {
                continue;
            }
            let Some(spec) = Self::job_spec(j) else {
                let _ = self.db().job_finish(j.id, "failed", "the job has no spec", None);
                continue;
            };
            let (app, id) = (self.clone(), j.id);
            let go = match tokio::task::spawn_blocking(move || app.reserve(id, &spec)).await {
                Ok(Ok(go)) => go,
                Ok(Err(err)) => {
                    // DB error while checking gates: log and retry next tick rather than permanently failing the job
                    // (real gate refusals return `Gate::Fail` and fail the job inside `apply_gate`)
                    tracing::error!("job {}: {err:#}", j.id);
                    false
                }
                Err(err) => {
                    tracing::error!("job {}: gate task failed: {err}", j.id);
                    false
                }
            };
            if !go {
                continue;
            }
            if let Some(s) = &j.slot {
                *used.entry(s.clone()).or_default() += 1;
            }
            let (app, id) = (self.clone(), j.id);
            tokio::spawn(async move {
                let _starting = StartingGuard { app: app.clone(), id };
                if let Err(e) = app.start_job(id).await {
                    app.job_waiting.lock().unwrap().remove(&id);
                    let _ = app.db().job_finish(id, "failed", &format!("{e:#}"), None);
                }
            });
        }
        Ok(())
    }

    /// The other jobs (id and spec) that hold a slot or run
    pub(crate) fn active_jobs(&self, except: i64) -> Result<Vec<(i64, JobSpec)>> {
        let starting = self.job_starting.lock().unwrap().clone();
        Ok(self
            .db()
            .detached_jobs()?
            .iter()
            .filter(|j| j.id != except && (j.executor_state.is_some() || starting.contains(&j.id)))
            .filter_map(|j| Some((j.id, Self::job_spec(j)?)))
            .collect())
    }

    fn gate(&self, id: i64, spec: &JobSpec) -> Result<Gate> {
        let others = self.active_jobs(id)?;
        for hook in self.pre_start.read().unwrap_or_else(|e| e.into_inner()).iter() {
            match hook(spec, &others) {
                Gate::Go => {}
                other => return Ok(other),
            }
        }
        Ok(Gate::Go)
    }

    /// Apply `gate()` for `id`: returns `true` on `Go`, records `job_waiting` on `Wait`, and fails the job on `Fail`
    fn apply_gate(&self, id: i64, spec: &JobSpec) -> Result<bool> {
        match self.gate(id, spec)? {
            Gate::Go => {
                self.job_waiting.lock().unwrap().remove(&id);
                Ok(true)
            }
            Gate::Wait(reason) => {
                self.job_waiting.lock().unwrap().insert(id, reason);
                Ok(false)
            }
            Gate::Fail(reason) => {
                self.job_waiting.lock().unwrap().remove(&id);
                self.db().job_finish(id, "failed", &reason, None)?;
                Ok(false)
            }
        }
    }

    /// Gate a pending job and insert it into `job_starting` atomically (serialized with `regate_after_check`)
    fn reserve(&self, id: i64, spec: &JobSpec) -> Result<bool> {
        let _guard = self.job_gate_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.job_starting.lock().unwrap().contains(&id) {
            return Ok(false);
        }
        let Some(cur) = self.db().job(id)? else { return Ok(false) };
        if cur.status != "running" || cur.cancelled_at.is_some() || cur.executor_state.is_some() {
            return Ok(false);
        }
        if !self.apply_gate(id, spec)? {
            return Ok(false);
        }
        self.job_starting.lock().unwrap().insert(id);
        Ok(true)
    }

    /// Persist a check-refreshed spec and re-gate under `job_gate_lock`, releasing `job_starting` unless it passes
    fn regate_after_check(&self, id: i64, spec: &JobSpec) -> Result<bool> {
        let _guard = self.job_gate_lock.lock().unwrap_or_else(|e| e.into_inner());
        let active = self.db().job(id)?.is_some_and(|cur| cur.status == "running" && cur.cancelled_at.is_none());
        if active {
            self.db().job_update_spec(id, &serde_json::to_value(spec)?)?;
            if self.apply_gate(id, spec)? {
                return Ok(true);
            }
        }
        self.job_starting.lock().unwrap().remove(&id);
        Ok(false)
    }

    /// Its slot is free and it passed the initial gate: re-run its check (if any) and re-gate, then start the process
    async fn start_job(self: &Arc<Self>, id: i64) -> Result<()> {
        let j = self.db().job(id)?.with_context(|| format!("job {id} was deleted while it was starting"))?;
        if j.status != "running" || j.cancelled_at.is_some() {
            return Ok(()); // the next tick ends it
        }
        let mut spec = Self::job_spec(&j).context("the job has no spec")?;
        if let (Some(check), Some(params)) = (spec.check.clone(), spec.params_path.clone()) {
            let base: Vec<(String, String)> = spec.env.iter().filter(|(k, _)| !k.starts_with("EXPMGR_JOB") && k != "EXPMGR_PROGRESS" && k != "EXPMGR_RESULT").cloned().collect();
            let r = self.run_check(&check, &spec.cwd, &base, &params).await?;
            ensure!(r.ok, "the check before the start refused: {}", r.errors.join("; "));
            apply_check(&mut spec, r);
            // Persist the refreshed locations/disk before re-gating and spawning so concurrent gates see them
            let (app, updated) = (self.clone(), spec.clone());
            let go = tokio::task::spawn_blocking(move || app.regate_after_check(id, &updated))
                .await
                .context("re-gate task panicked")??;
            if !go {
                return Ok(());
            }
        }
        self.job_waiting.lock().unwrap().remove(&id);
        let j = self.db().job(id)?.with_context(|| format!("job {id} was deleted while it was starting"))?;
        if j.status != "running" || j.cancelled_at.is_some() {
            return Ok(());
        }
        self.db().job_starting(id)?;
        if let Some(parent) = spec.out.as_ref().and_then(|o| o.parent()) {
            std::fs::create_dir_all(parent)?;
        }
        let header = format!("cwd: {}\n$ {}\n", spec.cwd.display(), spec.argv.join(" "));
        std::fs::write(&spec.log, header)?;
        let proc = ProcSpec {
            argv: spec.argv.clone(),
            cwd: spec.cwd.clone(),
            env: spec.env.clone(),
            pass: self.env_pass(),
            log: spec.log.clone(),
            keep_awake: false,
        };
        let x = self.executors.get(&j.executor)?;
        let handle = x.spawn(&proc).await?;
        self.db().job_started(id, &serde_json::to_value(&spec)?, &serde_json::to_value(&handle)?, handle.started)?;
        tracing::info!("job {id} ({}) started ({})", spec.kind, x.describe(&handle));
        // Cancelled while it was being started
        if self.db().job(id)?.is_some_and(|j| j.cancelled_at.is_some()) {
            x.signal_main(&handle, Signal::Term).await?;
        }
        Ok(())
    }

    /// The process ended: the status from its exit code and a cancel request, its log and result
    async fn finish_job(&self, j: &Job, x: &dyn crate::executor::Executor, h: &Handle, exit: Option<i32>) -> Result<()> {
        let spec = Self::job_spec(j).unwrap_or_default();
        let cancelled = j.cancelled_at.is_some() || exit == Some(3);
        let status = match exit {
            _ if cancelled => "cancelled",
            Some(0) => "done",
            _ => "failed",
        };
        let mut log = tail_of_file(&spec.log, 20000);
        match (status, exit) {
            ("failed", Some(code)) => log += &format!("\n(exit code {code})"),
            ("failed", None) => log += "\n(lost: the process ended without recording its exit code: killed, or the machine went down)",
            ("cancelled", _) => log += "\n(cancelled)",
            _ => {}
        }
        if cancelled {
            if let Some(out) = &spec.out {
                let _ = std::fs::remove_file(out);
                let _ = std::fs::remove_file(format!("{}.partial", out.display()));
            }
            // Workers that outlived the job's process
            let _ = x.signal(h, Signal::Kill).await;
        }
        let result = read_json(&spec.result);
        self.db().job_finish(j.id, status, &log, result.as_ref())?;
        tracing::info!("job {} ({}) ended: {status} ({exit:?})", j.id, j.kind);
        if let Err(e) = self.datasets_after_job(&spec, status, &log, result.as_ref()) {
            tracing::warn!("datasets after job {}: {e:#}", j.id);
        }
        Ok(())
    }

    /// Cancel a job: one that waits for its slot ends now; a running one gets SIGTERM (its process alone), its process
    /// group SIGKILL `kill_after_s` later
    pub async fn cancel_job(&self, id: i64) -> Result<String> {
        let j = self.db().job(id)?.with_context(|| format!("no job {id}"))?;
        ensure!(j.status == "running", "job {id} is not running");
        ensure!(j.spec.is_some(), "job {id} ({}) runs inside the server and cannot be cancelled", j.kind);
        self.db().job_cancel_requested(id)?;
        if let Some(h) = Self::job_handle(&j) {
            self.executors.get(&j.executor)?.signal_main(&h, Signal::Term).await?;
            return Ok("stopping".into());
        }
        if self.job_starting.lock().unwrap().contains(&id) {
            return Ok("stopping".into());
        }
        self.db().job_finish(id, "cancelled", "cancelled before it started", None)?;
        self.job_waiting.lock().unwrap().remove(&id);
        // An earlier job on the same copies left their describe to this one
        if let Err(e) = self.datasets_after_job(&Self::job_spec(&j).unwrap_or_default(), "cancelled", "", None) {
            tracing::warn!("datasets after job {id}: {e:#}");
        }
        Ok("cancelled".into())
    }

    /// The progress of a running detached job (its files are in the local jobs directory for every executor: `sync`
    /// brings a remote job's there): {started: null, waiting?} until it runs, then {started} with what the
    /// job reports (done, total, unit, phase, message, safe_to_cancel) and the rate and time left derived from it
    pub fn job_progress(&self, j: &Job) -> Option<Value> {
        let spec = Self::job_spec(j)?;
        if j.executor_state.is_none() {
            let waiting = self.job_waiting.lock().unwrap().get(&j.id).cloned();
            return Some(json!({"started": null, "waiting": waiting}));
        }
        let started = j.started?;
        let mut v = json!({"started": started});
        if let Some(Value::Object(p)) = read_json(&spec.progress) {
            for key in ["done", "total", "unit", "phase", "message", "safe_to_cancel"] {
                if let Some(x) = p.get(key) {
                    v[key] = x.clone();
                }
            }
        }
        let done = v["done"].as_f64().unwrap_or(0.0);
        if done > 0.0 {
            let rate = (now() - started) / done;
            v["seconds_per_unit"] = json!((rate * 100.0).round() / 100.0);
            if let Some(total) = v["total"].as_f64() {
                v["eta"] = json!((rate * (total - done).max(0.0)).round());
            }
        }
        Some(v)
    }

    /// The tail of a job's log: its file while it runs (and after), else what the database holds
    pub fn job_log(&self, id: i64, bytes: u64) -> Result<Value> {
        use std::io::{Read, Seek, SeekFrom};
        let j = self.db().job(id)?.with_context(|| format!("no job {id}"))?;
        let Some(path) = j.log_path.as_deref().map(PathBuf::from).filter(|p| p.is_file()) else {
            return Ok(json!({"text": j.log, "size": j.log.len()}));
        };
        let mut file = std::fs::File::open(&path)?;
        let size = file.metadata()?.len();
        file.seek(SeekFrom::Start(size.saturating_sub(bytes)))?;
        let mut buf = vec![];
        file.read_to_end(&mut buf)?;
        Ok(json!({"text": String::from_utf8_lossy(&buf), "size": size, "path": path}))
    }
}

/// Releases `job_starting` and wakes the runner when a `start_job` task ends (even on panic)
struct StartingGuard {
    app: Arc<App>,
    id: i64,
}

impl Drop for StartingGuard {
    fn drop(&mut self) {
        self.app.job_starting.lock().unwrap().remove(&self.id);
        self.app.job_wake.notify_one();
    }
}

fn apply_check(spec: &mut JobSpec, r: CheckResult) {
    if let Some(argv) = r.argv.filter(|a| !a.is_empty()) {
        spec.argv = argv;
    }
    spec.reads = r.reads;
    spec.writes = r.writes;
    spec.disk = r.disk;
    spec.warnings = r.warnings;
    spec.estimate_s = r.estimate_s;
}

/// A fresh file name in `dir`
fn tempfile_path(dir: &Path, prefix: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    Ok(dir.join(format!("{prefix}-{}-{}.json", std::process::id(), rand::random::<u64>())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_are_expanded() {
        let vars: Vars = [("repo", "/r"), ("param.n", "3")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert_eq!(expand("{repo}/x-{param.n}.db", &vars).unwrap(), "/r/x-3.db");
        assert_eq!(expand("plain", &vars).unwrap(), "plain");
        assert_eq!(expand("print({{'a': {param.n}}})", &vars).unwrap(), "print({'a': 3})");
        assert!(expand("a { b", &vars).is_err() && expand("a } b", &vars).is_err());
        assert!(expand("{config}", &vars).unwrap_err().to_string().contains("{config}"));
        assert_eq!(ckpt_stem(Path::new("/a/epoch=3-step=10.ckpt")), "epoch_3-step_10");
    }

    #[test]
    fn a_check_result_needs_only_ok() {
        let r: CheckResult = serde_json::from_str(r#"{"ok": true}"#).unwrap();
        assert!(r.ok && r.argv.is_none() && r.errors.is_empty());
        let mut spec = JobSpec { argv: vec!["a".into()], ..Default::default() };
        let r: CheckResult = serde_json::from_str(r#"{"ok": true, "argv": ["b", "c"], "writes": ["/x"], "disk": [{"path": "/x", "bytes": 5}]}"#).unwrap();
        apply_check(&mut spec, r);
        assert_eq!((spec.argv, spec.writes, spec.disk[0].bytes), (vec!["b".to_string(), "c".into()], vec!["/x".to_string()], 5));
    }
}

