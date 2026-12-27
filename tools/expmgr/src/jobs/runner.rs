//! The job runner: adopts jobs after a restart, polls the started ones (finish, cancel escalation), gates and starts
//! the waiting ones as their slots free up, and reports progress and logs

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::{Gate, JobSpec, apply_check, read_json, tail_of_file};
use crate::app::{App, FinalSync};
use crate::db::{Job, now};
use crate::executor::{Handle, ProcSpec, RunState, Signal};
use crate::users::Actor;

/// The scheduler state key of a job's failed final sync
fn job_final_sync_key(id: i64) -> String {
    format!("final_sync:job:{id}")
}

impl App {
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

    /// Poll started jobs (finish gone ones, escalate cancels) and return `(pending, finished_ids)`. Their polls and
    /// syncs run at once (a slow host delays only its own jobs); finishing and cancelling stay in order
    async fn poll_running_jobs<'a>(self: &Arc<Self>, jobs: &'a [Job]) -> (Vec<&'a Job>, HashSet<i64>) {
        let (mut pending, mut finished) = (vec![], HashSet::new());
        let mut polls = tokio::task::JoinSet::new();
        for (i, j) in jobs.iter().enumerate() {
            let Some(h) = Self::job_handle(j) else {
                pending.push(j);
                continue;
            };
            let Some(x) = self.job_executor(j) else { continue };
            let (app, j) = (self.clone(), j.clone());
            polls.spawn(async move {
                let state = app.poll_job(&j, &*x, &h).await;
                (i, x, h, state)
            });
        }
        let mut polled = vec![];
        while let Some(p) = polls.join_next().await {
            match p {
                Ok(p) => polled.push(p),
                Err(err) => tracing::error!("jobs: a poll failed: {err}"),
            }
        }
        polled.sort_by_key(|p| p.0);
        for (i, x, h, state) in polled {
            let j = &jobs[i];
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
                // A host that does not answer, a queue of the executor's own, or a final sync that failed: the job
                // keeps its slot
                RunState::Unreachable { .. } | RunState::Pending { .. } => Ok(()),
            };
            if let Err(err) = result {
                tracing::error!("job {}: {err:#}", j.id);
            }
        }
        (pending, finished)
    }

    /// A started job's state, its files synced into its own directory. An ended job whose final sync fails is
    /// Unreachable until a sync succeeds or `FINAL_SYNC_BOUND` passed (as a training's)
    async fn poll_job(&self, j: &Job, x: &dyn crate::executor::Executor, h: &Handle) -> RunState {
        let state = x.poll(h).await.state;
        if !matches!(state, RunState::Alive | RunState::Gone { .. }) {
            return state;
        }
        let dir = Self::job_spec(j).and_then(|s| s.log.parent().map(PathBuf::from)).unwrap_or_else(|| self.job_dir(j.id));
        let synced = x.sync(h, &dir).await;
        let RunState::Gone { .. } = state else {
            if let Err(err) = synced {
                tracing::warn!("job {}: sync: {err:#}", j.id);
            }
            return state;
        };
        match self.final_sync(&job_final_sync_key(j.id), synced) {
            Ok(FinalSync::Done) => state,
            Ok(FinalSync::Retry { since, error }) => {
                tracing::warn!("job {}: finishing: final sync failed: {error}", j.id);
                RunState::Unreachable { since }
            }
            Err(err) => {
                tracing::error!("job {}: final sync: {err:#}", j.id);
                RunState::Unreachable { since: now() }
            }
        }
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
        // Its results name the code it was submitted with
        if let Some(c) = &spec.code {
            ensure!(c.worktree.exists(), "the worktree {} was deleted while the job waited: start it again with other code", c.worktree.display());
            let version = crate::git::code_version(&c.worktree).await?;
            ensure!(version == c.version, "the code in {} changed while the job waited ({} is now {version}): start it again", c.worktree.display(), c.version);
        }
        if let (Some(check), Some(params)) = (spec.check.clone(), spec.params_path.clone()) {
            let base: Vec<(String, String)> = spec.env.iter().filter(|(k, _)| !k.starts_with("EXPMGR_JOB") && k != "EXPMGR_PROGRESS" && k != "EXPMGR_RESULT").cloned().collect();
            let r = self.run_check(&check, &spec.cwd, &base, &params).await?;
            ensure!(r.ok, "the check before the start refused: {}", r.errors.join("; "));
            apply_check(&mut spec, r);
        }
        let data = self.provide_stream(&mut spec).await?;
        if spec.check.is_some() || data.is_some() {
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
        let data = data.map(|note| note + "\n").unwrap_or_default();
        let header = format!("cwd: {}\n$ {}\n{data}", spec.cwd.display(), spec.argv.join(" "));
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
        if let Some(note) = self.take_final_sync_failure(&job_final_sync_key(j.id))? {
            log += &format!("\n({note})");
        }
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
        if status == "done" {
            if let Err(e) = self.record_ledger_code(&spec).await {
                tracing::warn!("job {}: {e:#}", j.id);
            }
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
    pub async fn cancel_job(&self, id: i64, by: &Actor) -> Result<String> {
        let j = {
            let db = self.db();
            let j = db.job(id)?.with_context(|| format!("no job {id}"))?;
            ensure!(j.status == "running", "job {id} is not running");
            ensure!(j.spec.is_some(), "job {id} ({}) runs inside the server and cannot be cancelled", j.kind);
            let of = j.experiment.as_deref().map(|name| db.get(name)).transpose()?.flatten();
            by.may("cancel its job", &of)?;
            db.job_cancel_requested(id)?;
            j
        };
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

    /// The progress of a running group deletion or detached job (its files are in the local jobs directory for every
    /// executor: `sync` brings a remote job's there): {started: null, waiting?} until it runs, then {started} with what
    /// the job reports (done, total, unit, phase, message, safe_to_cancel) and the rate and time left derived from it
    pub fn job_progress(&self, j: &Job) -> Option<Value> {
        let Some(spec) = Self::job_spec(j) else { return self.group_deletion_progress(j).map(with_rate) };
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
        Some(with_rate(v))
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

/// A progress with the time per unit and the time left, from its start and what is done
fn with_rate(mut v: Value) -> Value {
    let done = v["done"].as_f64().unwrap_or(0.0);
    if let Some(started) = v["started"].as_f64().filter(|_| done > 0.0) {
        let rate = (now() - started) / done;
        v["seconds_per_unit"] = json!((rate * 100.0).round() / 100.0);
        if let Some(total) = v["total"].as_f64() {
            v["eta"] = json!((rate * (total - done).max(0.0)).round());
        }
    }
    v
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
