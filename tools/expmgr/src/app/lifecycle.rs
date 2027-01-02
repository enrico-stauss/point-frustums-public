//! A training's life: launch, monitor, finalize, stop, resume, and its liveness and progress

use super::*;

/// Recompute time-dependent progress (running/stalled phase and ETA) after this many seconds without a store write
const PROGRESS_CACHE_TTL: f64 = 10.0;

/// The run's own record (the `meta` table of its metrics store: status, exit code, config, ...); empty without one
pub fn run_record(e: &Experiment) -> std::collections::BTreeMap<String, Value> {
    e.metrics_db
        .as_deref()
        .filter(|p| Path::new(p).exists())
        .and_then(|p| metrics::open(Path::new(p)).ok())
        .and_then(|c| metrics::meta(&c).ok())
        .unwrap_or_default()
}

/// The run's own record says it is still running: its process ended without the launcher recording an exit (killed,
/// machine crash or reboot)
fn ended_unexpectedly(e: &Experiment) -> bool {
    let recorded = run_record(e);
    let status = recorded.get("status").and_then(Value::as_str).unwrap_or("");
    recorded.get("exit_code").is_none() && matches!(status, "" | "running")
}

/// Bytes and files of a directory tree; `filter` selects the files counted (by path)
/// Whether an exit without the launcher's record looks like an outside stop that a resume continues (no exit code:
/// killed hard or a reboot; or a stop signal: hang-up, interrupt, kill, terminate), rather than a crash of the
/// training itself (a plain non-zero code, or a signal such as SIGSEGV or SIGABRT), which a resume would repeat
fn stopped_from_outside(code: Option<i64>) -> bool {
    match code {
        None => true,
        Some(c) => Signal::from_exit_code(c).is_some(),
    }
}

/// Effective stop stage (0 adapter signal, 1 SIGTERM, 2 SIGKILL) given the explicitly requested stage, when that
/// stage began (`at`), the current time (`now_t`), and `[term_grace, kill_grace]`
fn stop_stage_at(requested_stage: u8, at: f64, now_t: f64, [term, kill]: [std::time::Duration; 2]) -> usize {
    let age = (now_t - at).max(0.0);
    match requested_stage {
        0 if age >= (term + kill).as_secs_f64() => 2,
        0 if age >= term.as_secs_f64() => 1,
        0 => 0,
        1 if age >= kill.as_secs_f64() => 2,
        1 => 1,
        _ => 2,
    }
}

impl App {
    /// Before the first tick: the trainings of a previous server process. A preparation that did not get to start
    /// its process is queued again; a training that died while no server watched it (crash or reboot of the machine)
    /// holds the queue, so that the user resumes it first or continues without it (it is finalized by the first tick)
    pub(super) async fn recover(&self) -> Result<()> {
        if let Err(err) = self.recover_rebases().await {
            tracing::error!("recover: rebases: {err:#}");
        }
        let mut interrupted = vec![];
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        for mut e in active {
            // Preparing: the server may have gone down after the spawn but before it stored the handle. Reload and
            // fall through so an adopted training whose process died (e.g. a reboot) still triggers the queue hold
            if e.status == Status::Preparing {
                if !self.adopt_launch(&e).await? {
                    if !self.stop_before_spawn(&e.name)? {
                        self.note_preparation(&e, "interrupted: the server went down; the experiment is queued again");
                        let mut fields = vec![("status", s("queued"))];
                        // No run started by the stored adapter; one that is to be resumed keeps its own
                        if !super::recovery::resumes(&e.options) {
                            fields.push(("adapter", null()));
                        }
                        self.db().update(&e.name, &fields)?;
                    }
                    continue;
                }
                e = self.get(&e.name)?;
            }
            let RunState::Gone { exit } = self.poll(&e).await else { continue };
            match e.status {
                Status::Running | Status::Stopping
                    if !e.stop_requested && ended_unexpectedly(&e) && stopped_from_outside(exit.map(i64::from)) =>
                {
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

    /// Record the training a launch started if its handle was never stored: the executor finds it by the run's log
    /// and the time the experiment was queued. Without this, the experiment went back to the queue while its training
    /// ran on, and could be launched a second time into the same run directory
    async fn adopt_launch(&self, e: &Experiment) -> Result<bool> {
        let Some(run_dir) = e.run_dir.as_deref() else { return Ok(false) };
        // Unknown: the launch fails again with the reason, after the experiment went back to the queue
        let x = match self.executors.get(&e.executor) {
            Ok(x) => x,
            Err(err) => {
                tracing::error!("{}: {err:#}", e.name);
                return Ok(false);
            }
        };
        let Some(handle) = x.adopt(&run_log(Path::new(run_dir)), e.queued_at.unwrap_or(f64::INFINITY)).await else { return Ok(false) };
        // A resume's checkpoint was used by this launch (launch removes it after the spawn)
        let db = self.db();
        // Read again: a Stop may have come while the executor was asked
        let e = db.must_get(&e.name)?;
        let mut options = e.options.clone();
        super::recovery::drop_pending_resume(&mut options, false);
        let status = if e.stop_requested { "stopping" } else { "running" };
        let stop_at = e.stop_requested.then(|| e.stop_requested_at.unwrap_or_else(now)).map_or(null(), f);
        db.update(
            &e.name,
            &[
                ("status", s(status)),
                ("pid", null()),
                ("started", f(handle.started)),
                ("ended", null()),
                ("exit_code", null()),
                ("error", null()),
                ("stop_requested_at", stop_at),
                ("executor", s(handle.executor.clone())),
                ("executor_state", s(serde_json::to_string(&handle)?)),
                ("options", options.to_string().into()),
            ],
        )?;
        tracing::warn!("{}: adopted its training ({}), started before the server went down", e.name, x.describe(&handle));
        Ok(true)
    }

    /// Snapshot, preparation, spawn (caller holds the busy mark)
    pub(super) async fn launch(self: Arc<Self>, name: &str) -> Result<()> {
        let e = self.get(name)?;
        let x = self.executors.get(&e.executor).with_context(|| format!("{name}: its placement"))?;
        let worktree = e.worktree_dir()?;
        let run_dir = e.run_path()?;
        std::fs::create_dir_all(&run_dir)?;
        // A resume continues the checkpoint with the code it was trained with: refuse if the worktree changed since
        if let (true, Some(previous)) = (super::recovery::resumes(&e.options), e.snapshot_commit.as_deref()) {
            let now_tree = git::worktree_tree(&worktree).await?;
            let run_tree = git::git_ok(&worktree, &["rev-parse", &format!("{previous}^{{tree}}")]).await?;
            ensure!(
                now_tree == run_tree,
                "the code in the worktree changed since the run that is resumed (its checkpoint belongs to commit {}); \
                 restart it to train with the new code from the beginning, or fork it",
                previous.get(..10).unwrap_or(previous)
            );
        }
        let commit = git::snapshot(&worktree, &format!("{SNAPSHOT_MESSAGE} {name}")).await?;
        self.db().update(name, &[("snapshot_commit", s(commit.clone()))])?;

        // The snapshot above is not cut short: a killed git leaves lock files in the worktree
        let prepared = tokio::select! {
            biased;
            _ = self.stop_requested(name) => Err(anyhow::anyhow!("stopped")),
            prepared = self.prepare_launch(x.as_ref(), &e, &worktree, &commit) => prepared,
        };
        if self.stop_before_spawn(name)? {
            return Ok(());
        }
        let spec = prepared?;
        let handle = x.launch(&e, &spec).await?;
        let process = x.describe(&handle);
        let handle_json = serde_json::to_string(&handle)?;
        // Check `stop_requested` under the same DB lock that persists the handle: a Stop arriving while spawn was in
        // flight must transition straight to `stopping` instead of being cleared
        let stopping = {
            let db = self.db();
            let current = db.must_get(name)?;
            let stopping = current.stop_requested;
            let mut fields: Vec<(&str, rusqlite::types::Value)> = vec![
                ("status", s(if stopping { "stopping" } else { "running" })),
                ("pid", null()),
                ("started", f(handle.started)),
                ("ended", null()),
                ("exit_code", null()),
                ("error", null()),
                ("stop_requested", i64::from(stopping).into()),
                ("stop_requested_at", if stopping { f(current.stop_requested_at.unwrap_or_else(now)) } else { null() }),
                ("stop_stage", if stopping { i64::from(current.stop_stage).into() } else { 0.into() }),
                ("executor", s(handle.executor.clone())),
                ("executor_state", s(handle_json)),
            ];
            if spec.resume.is_some() {
                let mut options = current.options;
                super::recovery::drop_pending_resume(&mut options, false);
                fields.push(("options", options.to_string().into()));
            }
            db.update(name, &fields)?;
            stopping
        };
        self.run_states.lock().unwrap().insert(name.to_string(), RunState::Alive);
        if stopping {
            self.wake.notify_one();
        }
        tracing::info!(
            "started {name} ({process}, commit {commit}{}{})",
            spec.resume.as_ref().map(|c| format!(", resumed from {}", c.display())).unwrap_or_default(),
            if stopping { ", stop already requested" } else { "" },
        );
        // From here on the scheduler's tick polls it, like every running training (also after a server restart)
        Ok(())
    }

    /// The extension: from the cache, else built in the worktree (and cached); elsewhere by its executor, which gets
    /// what to build
    pub(super) async fn extension(&self, x: &dyn Executor, worktree: &Path, commit: &str, run_dir: &Path) -> Result<Option<BuildSpec>> {
        let key = self.ext_key(worktree, commit).await;
        let build_argv = self.manifest().build_argv(&self.settings.python.to_string_lossy());
        let build = (!x.runs_here() && !key.is_empty()).then(|| BuildSpec {
            argv: build_argv.clone(),
            key: key.clone(),
            artifacts: self.manifest().artifacts().map(|(dir, pattern)| (dir.to_string(), pattern.to_string())).collect(),
        });
        if x.runs_here() && !key.is_empty() && self.ext_from_cache(worktree, commit).await?.is_none() {
            // Half an artifact would pass for a finished one in the next build, and go into the cache
            let outputs: Vec<(String, String)> =
                self.manifest().artifacts().map(|(dir, pattern)| (worktree.join(dir).display().to_string(), pattern.to_string())).collect();
            let agent = self.settings.pylib.join("expmgr/remote.py");
            let lock = self.settings.ext_cache().join(".build.lock");
            let python = self.settings.python.to_string_lossy();
            let argv = step_argv(&python, &agent.to_string_lossy(), &[&lock.to_string_lossy()], &outputs, build_argv);
            let args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
            let env = self.python_env(worktree, None);
            let log = build_log(run_dir);
            let heading = "== build the extension\n";
            std::fs::write(&log, heading)?;
            let out = procs::run_held(&argv[0], &args, worktree, &env, self.env_pass().as_deref()).await?;
            std::fs::write(&log, format!("{heading}{}", out.log()))?;
            out.check("building the extension (see run/build.log)")?;
            self.ext_to_cache(worktree, &key)?;
        }
        Ok(build)
    }

    /// What the executor prepares and launches: argv, env, the hardware overlay, the files around it
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_spec(
        &self,
        x: &dyn Executor,
        e: &Experiment,
        worktree: &Path,
        run_dir: &Path,
        commit: &str,
        resume: Option<&Path>,
        build: Option<BuildSpec>,
    ) -> Result<LaunchSpec> {
        // Detached (see LocalExecutor): the training survives the server, however the server is stopped, and is
        // adopted by the next one
        let log = run_log(run_dir);
        let adapter = self.adapter_of(e)?;
        let mut vars = self.adapter_vars(worktree);
        vars.insert("config".into(), self.config_path(e)?.display().to_string());
        vars.insert("run_dir".into(), run_dir.display().to_string());
        let step = resume.and_then(|c| adapter.checkpoints.step(&c.to_string_lossy()));
        let (mut argv, resume_env) = adapter.train_argv(&vars, resume.map(|c| (c, step)))?;
        // The executor's hardware (a host's GPUs) as the framework takes it, e.g. a second `--config`
        let mut files = vec![];
        if let Some(p) = x.placement() {
            let overlay = adapter.hardware(&p, run_dir)?;
            argv.extend(overlay.args);
            files.extend(overlay.file);
        }
        let mut env: Vec<(String, String)> = self.python_env(worktree, Some(run_dir)).into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        env.extend(resume_env);
        // Recorded in the run meta (A11: where it ran)
        env.push(("EXPMGR_EXECUTOR".into(), x.id().to_string()));
        if let Some(options) = e.options.as_object() {
            for (k, v) in options {
                // The server's own variables (resume, paths) are never overridden by an option
                if k.starts_with("EXPMGR_") && !env.iter().any(|(n, _)| n == k) {
                    env.push((k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())));
                }
            }
        }
        let proc = ProcSpec { argv, cwd: worktree.to_path_buf(), env, pass: self.env_pass(), log, keep_awake: true };
        Ok(LaunchSpec {
            experiment: e.name.clone(),
            commit: commit.to_string(),
            run_dir: run_dir.to_path_buf(),
            proc,
            fresh: resume.is_none(),
            configs: vec![self.config_path(e)?],
            files,
            links: self.manifest().worktree.link.clone(),
            uv_groups: self.manifest().train.uv_groups.clone(),
            build,
            resume: resume.map(Path::to_path_buf),
            recovers: false,
            stream: adapter.stream,
        })
    }

    /// A stopping training that still runs: send the signal its stop request has reached by now (the adapter's at once,
    /// SIGTERM after the first grace period, SIGKILL after the second), each once per server process
    pub(super) async fn escalate_stop(&self, e: &Experiment) {
        let (x, handle) = match self.run_of(e) {
            Ok(Some(run)) => run,
            Ok(None) => return,
            Err(err) => return tracing::error!("{}: stop: {err:#}", e.name),
        };
        // Stopping before this field existed: count from now
        let Some(at) = e.stop_requested_at.or_else(|| self.db().update(&e.name, &[("stop_requested_at", f(now()))]).ok().map(|_| now()))
        else {
            return;
        };
        let t = now();
        let age = (t - at).max(0.0);
        let stage = stop_stage_at(e.stop_stage, at, t, self.settings.stop_grace);
        if self.stop_sent.lock().unwrap().get(&e.name).is_some_and(|&sent| sent >= stage) {
            return;
        }
        let signal = match (stage, self.adapter_of(e)) {
            (0, Ok(adapter)) => adapter.stop_signal.signal(),
            // The later stages need no adapter: they follow by age
            (0, Err(err)) => return tracing::error!("stop: {err:#}"),
            (1, _) => Signal::Term,
            _ => Signal::Kill,
        };
        if stage > 0 {
            tracing::warn!("{}: still running {age:.0} s after the stop, sending signal {signal}", e.name);
        }
        match x.signal(&handle, signal).await {
            Ok(_) => {
                self.stop_sent.lock().unwrap().insert(e.name.clone(), stage);
            }
            Err(err) => tracing::error!("{}: signal {signal}: {err:#}", e.name),
        }
    }

    /// The process is gone: derive the final status from the stop request and the run's own record
    pub(super) fn finalize(&self, name: &str, code: Option<i32>) -> Result<()> {
        let e = self.get(name)?;
        let recorded = run_record(&e);
        let run_status = recorded.get("status").and_then(Value::as_str).unwrap_or("");
        // The launcher's own record first (as before the executor), else the code the executor recorded. A training
        // that records no status of its own (an argv adapter's plain loop) finishes by its exit code
        let code = recorded.get("exit_code").and_then(Value::as_i64).or(code.map(i64::from));
        let status = if e.stop_requested {
            Status::Stopped
        } else if (run_status == "finished" && code.unwrap_or(0) == 0) || (run_status.is_empty() && code == Some(0)) {
            Status::Finished
        } else if ended_unexpectedly(&e) && stopped_from_outside(code) && e.status != Status::Preparing {
            // Lost: the restart policy decides (`none`: interrupted, resumed by hand; a recovery is queued below)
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
                .and_then(|p| metrics::open_known(Path::new(p)).ok())
                .and_then(|c| metrics::events(&c).ok())
                .and_then(|ev| ev.into_iter().rev().find(|x| x.kind == "exception"))
                .and_then(|x| x.data.and_then(|d| d.get("message").and_then(Value::as_str).map(String::from)))
                .unwrap_or_else(|| {
                    // No exception recorded (e.g. the config was rejected before training): the end of the log
                    let log = e.run_dir.as_deref().and_then(|d| std::fs::read_to_string(run_log(Path::new(d))).ok());
                    let last: Vec<&str> = log.as_deref().unwrap_or("").lines().filter(|l| !l.trim().is_empty()).collect();
                    let last = last[last.len().saturating_sub(3)..].join("\n");
                    format!("exit code {code:?}: {}", procs::tail(&last, 600))
                })
            })
        };
        // Finished without its final files (its final sync kept failing): said in the record
        let error = match (error, self.take_final_sync_failure(&super::runs::final_sync_key(name))?) {
            (Some(err), Some(note)) => Some(format!("{err}; {note}")),
            (err, note) => err.or(note),
        };
        // A lost run's recovery (restart policy) is written with its end, in one transaction: a server that ends in
        // between leaves it either running (found lost again) or queued for its recovery
        let recovery = if status == Status::Interrupted { super::recovery::recovery_of(&e.options) } else { super::recovery::Recovery::None };
        let error = match &recovery {
            super::recovery::Recovery::Exhausted(note) => Some(note.clone()),
            _ => error,
        };
        {
            let db = self.db();
            let tx = db.conn.unchecked_transaction()?;
            db.update(
                name,
                &[
                    ("status", s(status.as_str())),
                    ("ended", f(now())),
                    ("exit_code", code.map_or(null(), |c| c.into())),
                    ("error", error.map_or(null(), s)),
                    ("stop_requested", 0.into()),
                    ("stop_requested_at", null()),
                    ("stop_stage", 0.into()),
                ],
            )?;
            if let super::recovery::Recovery::Queue(options, _) = &recovery {
                db.update(name, &[("options", options.to_string().into())])?;
                db.enqueue_front(name)?;
            }
            tx.commit()?;
        }
        self.run_states.lock().unwrap().remove(name);
        self.stop_sent.lock().unwrap().remove(name);
        tracing::info!("{name} ended: {} ({code:?})", status.as_str());
        if let super::recovery::Recovery::Queue(_, n) = recovery {
            self.recovery_queued(name, n);
        }
        Ok(())
    }

    pub fn stop(self: &Arc<Self>, name: &str, by: &Actor) -> Result<String> {
        let (msg, wake) = {
            let db = self.db();
            let e = db.must_get(name)?;
            by.may("stop it", [&e])?;
            match e.status {
                Status::Queued => {
                    let mut options = e.options.clone();
                    // An unqueued resume is not resumed by a later Start
                    let resumed = super::recovery::drop_pending_resume(&mut options, false);
                    let status = if resumed { "interrupted" } else { "draft" };
                    db.update(name, &[("status", s(status)), ("queue_pos", null()), ("options", options.to_string().into())])?;
                    (if resumed { "resume cancelled".into() } else { "unqueued".into() }, false)
                }
                Status::Preparing => {
                    db.update(name, &[("stop_requested", 1.into()), ("stop_stage", 0.into())])?;
                    self.stop_asked.notify_waiters();
                    let msg = if e.stop_requested { "the preparation is being stopped already" } else { "stopping the preparation" };
                    (msg.into(), true)
                }
                Status::Running | Status::Stopping => {
                    Handle::of(&e).context("no process")?;
                    // The tick sends the signals (stage 0: adapter's, stage 1: SIGTERM, stage 2: SIGKILL) by
                    // `stop_stage` and how long that stage has run, so a server restart continues the escalation.
                    // Each repeated Stop advances to the next stage (0 -> 1 -> 2) without shifting timestamps.
                    let t = now();
                    let (stage, at, msg) = if e.status == Status::Stopping {
                        let prev = e.stop_requested_at.unwrap_or(t);
                        let current = stop_stage_at(e.stop_stage, prev, t, self.settings.stop_grace);
                        let next = (current + 1).min(2);
                        let at = if next > current { t } else { prev };
                        let label = if next == 1 { "SIGTERM" } else { "SIGKILL" };
                        (next, at, format!("stopping ({label})"))
                    } else {
                        (0, t, format!("stopping (SIG{:?})", self.adapter_of(&e)?.stop_signal))
                    };
                    db.update(
                        name,
                        &[
                            ("stop_requested", 1.into()),
                            ("stop_requested_at", f(at)),
                            ("stop_stage", (stage as i64).into()),
                            ("status", s("stopping")),
                        ],
                    )?;
                    (msg, true)
                }
                other => bail!("{name} is not queued or running ({})", other.as_str()),
            }
        };
        if wake {
            self.wake.notify_one();
        }
        Ok(msg)
    }

    /// Start an interrupted, failed or stopped training over: its run directory is kept under a new name next to it
    /// (`run.<status>-<time>`), and the experiment is a draft again, with the same branch and code, so that its config
    /// can be changed before it is queued. Returns where the old run went (None: it had no run directory yet)
    pub fn restart(&self, name: &str, by: &Actor) -> Result<Option<String>> {
        let _busy = self.mark_busy(name)?;
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Interrupted | Status::Failed | Status::Stopped) {
            bail!("{name} cannot be restarted in status {} (only an interrupted, failed or stopped one)", e.status.as_str());
        }
        by.may("restart it", [&e])?;
        let run_dir = e.run_path()?;
        let kept = if run_dir.exists() {
            let mut target = run_dir.with_file_name(format!("run.{}-{}", e.status.as_str(), now() as u64));
            while target.exists() {
                target = target.with_file_name(format!("{}-", target.file_name().unwrap_or_default().to_string_lossy()));
            }
            std::fs::rename(&run_dir, &target).with_context(|| format!("move {run_dir:?} aside"))?;
            Some(target.display().to_string())
        } else {
            None
        };
        let mut options = if e.options.is_object() { e.options.clone() } else { json!({}) };
        super::recovery::drop_pending_resume(&mut options, true);
        self.db().update(
            name,
            &[
                ("status", s("draft")),
                ("queue_pos", null()),
                ("started", null()),
                ("ended", null()),
                ("pid", null()),
                ("exit_code", null()),
                ("error", null()),
                ("snapshot_commit", null()),
                ("executor_state", null()),
                ("adapter", null()),
                ("stop_requested", 0.into()),
                ("stop_requested_at", null()),
                ("stop_stage", 0.into()),
                ("options", options.to_string().into()),
            ],
        )?;
        self.run_states.lock().unwrap().remove(name);
        self.forget_checkpoints(name);
        tracing::info!("{name}: restarted (draft again; the old run is in {})", kept.as_deref().unwrap_or("-"));
        Ok(kept)
    }

    /// Resume an interrupted, failed or stopped training from the newest checkpoint of its run: it is queued first and
    /// gets it as the adapter says (lightning-cli: EXPMGR_RESUME, continued in the same log directory by expmgr.launch).
    /// Returns the checkpoint. `on` another executor than the run's (this machine: `local`) resumes there from the
    /// newest checkpoint pulled into the run directory, e.g. when its host is gone
    pub async fn resume(&self, name: &str, on: Option<&str>, by: &Actor) -> Result<String> {
        let _busy = self.mark_busy(name)?;
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Interrupted | Status::Failed | Status::Stopped) {
            bail!("{name} cannot be resumed in status {}", e.status.as_str());
        }
        by.may("resume it", [&e])?;
        let adapter = self.adapter_of(&e)?;
        let moved = on.filter(|o| *o != e.executor);
        if let Some(o) = moved {
            ensure!(self.executors.get(o)?.runs_here(), "{name}: a pulled checkpoint resumes on this machine only (--on local)");
        }
        let newest = match moved {
            Some(_) => Ok(adapter.checkpoints.newest(self.local_entries(&e, &adapter.checkpoints).await)),
            None => self.newest_to_resume(&e).await,
        };
        let newest = newest.with_context(|| format!("{name}: its checkpoints; to resume here from a pulled one: `expmgr resume {name} --on local`"))?;
        let ckpt = newest.with_context(|| format!("{name} has no complete checkpoint to resume from; restart it to train from the beginning"))?;
        ensure!(
            ckpt.step.is_some() || !adapter.resume_needs_step(),
            "{name}: the adapter resumes by step, but the checkpoint {} names none (see [adapter.checkpoints].step_after)",
            ckpt.rel
        );
        let ckpt = ckpt.rel;
        let mut options = if e.options.is_object() { e.options.clone() } else { json!({}) };
        super::recovery::drop_pending_resume(&mut options, false);
        options["resume_from"] = json!(ckpt);
        if let Some(o) = moved {
            // It stays there: a later restart or resume does not go back to the old host
            options["placement"] = json!(o);
        }
        let mut fields = vec![("options", options.to_string().into())];
        if let Some(o) = moved {
            // The run's handle is its old executor's: none until the launch there
            fields.extend([("executor", s(o)), ("executor_state", null())]);
        }
        self.db().update(name, &fields)?;
        self.db().enqueue_front(name)?;
        self.forget_checkpoints(name);
        self.wake.notify_one();
        tracing::info!("{name}: resume from {ckpt} (queued first)");
        Ok(ckpt)
    }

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
                Some(RunState::Unreachable { .. } | RunState::Pending { .. }) => None,
                None => Some(e.status != Status::Preparing && e.executor_state.is_some()),
            },
        }
    }

    /// Since when the executor of an active training cannot tell its state (a host that does not answer)
    pub fn unreachable_since(&self, name: &str) -> Option<f64> {
        match self.run_states.lock().unwrap().get(name) {
            Some(RunState::Unreachable { since }) => Some(*since),
            _ => None,
        }
    }

    pub fn progress(&self, e: &Experiment, alive: Option<bool>) -> Option<metrics::Progress> {
        self.progress_at(e, alive, now())
    }

    /// From the run's `metrics.db` in its local mirror (synced by its executor), for every executor. None without a
    /// store or for one of a newer expmgr (the reason is the experiment's `metrics_error`); no status follows from it
    pub(super) fn progress_at(&self, e: &Experiment, alive: Option<bool>, at: f64) -> Option<metrics::Progress> {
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
        // Cached until the store changes, or until PROGRESS_CACHE_TTL passes for runs whose phase/ETA depends on time
        {
            let cache = self.progress_cache.lock().unwrap();
            if let Some(entry) = cache.get(path) {
                let time_dependent = alive == Some(true)
                    || matches!(entry.progress.phase.as_str(), "training" | "validating" | "stalled");
                let fresh = !time_dependent || (0.0..PROGRESS_CACHE_TTL).contains(&(at - entry.cached_at));
                if entry.stamp == stamp && entry.alive == alive && fresh {
                    return Some(entry.progress.clone());
                }
            }
        }
        let conn = metrics::open_known(Path::new(path)).ok()?;
        let p = metrics::progress(&conn, alive, at).ok()?;
        self.progress_cache
            .lock()
            .unwrap()
            .insert(path.to_string(), CachedProgress { stamp, alive, cached_at: at, progress: p.clone() });
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app() -> (tempfile::TempDir, Arc<App>) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        let app = App::new(s).unwrap();
        (dir, app)
    }

    fn write_metrics_db(path: &Path, status: &str, last_beat: f64) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let conn = rusqlite::Connection::open(path).unwrap();
        conn.execute_batch(crate::metrics::tests::SCHEMA).unwrap();
        conn.execute("INSERT INTO meta VALUES ('status', ?)", [json!(status).to_string()]).unwrap();
        let schedule = json!({"max_epochs": 2, "num_training_batches": 100, "estimated_stepping_batches": 200, "accumulate_grad_batches": 1});
        conn.execute("INSERT INTO meta VALUES ('schedule', ?)", [schedule.to_string()]).unwrap();
        conn.execute("INSERT INTO progress VALUES (?, 1, 0, 'train', 1, 100)", [last_beat - 2.0]).unwrap();
        conn.execute("INSERT INTO progress VALUES (?, 2, 0, 'train', 2, 100)", [last_beat]).unwrap();
    }

    #[test]
    fn crashes_are_not_interruptions() {
        assert!(stopped_from_outside(None), "killed hard or a reboot");
        assert!(stopped_from_outside(Some(143)) && stopped_from_outside(Some(137)), "SIGTERM, SIGKILL");
        assert!(!stopped_from_outside(Some(1)), "a plain error exit");
        assert!(!stopped_from_outside(Some(139)) && !stopped_from_outside(Some(134)), "SIGSEGV, SIGABRT");
    }

    #[test]
    fn stalled_run_expires_progress_cache() {
        let (_dir, app) = test_app();
        let run_dir = app.settings.experiment_dir("g/a").join("run");
        let db_path = run_dir.join("metrics.db");
        let t0 = 1_700_000_000.0;
        write_metrics_db(&db_path, "running", t0);

        app.db()
            .insert_managed("g/a", "c.yaml", "", None, "main", "exp/g/a", "/w", run_dir.to_str().unwrap(), &json!({}))
            .unwrap();
        let e = app.get("g/a").unwrap();

        let p1 = app.progress_at(&e, Some(true), t0 + 1.0).unwrap();
        assert_eq!(p1.phase, "training");

        // Within TTL, the cached entry is reused without recomputing
        let p_cached = app.progress_at(&e, Some(true), t0 + 1.0 + PROGRESS_CACHE_TTL - 1.0).unwrap();
        assert_eq!(p_cached.phase, "training");
        assert_eq!(app.progress_cache.lock().unwrap()[e.metrics_db.as_deref().unwrap()].cached_at, t0 + 1.0);

        // After > 60 s with no file change, ETA advances once the cache TTL expires
        let p_eta = app.progress_at(&e, Some(true), t0 + 120.0).unwrap();
        assert_eq!(p_eta.phase, "training");
        assert!(p_eta.eta.unwrap() > p1.eta.unwrap(), "expected ETA to shift forward: {p1:?} vs {p_eta:?}");

        // After > STALL_AFTER with no file change, the run transitions to stalled
        let p_stalled = app.progress_at(&e, Some(true), t0 + metrics::STALL_AFTER + 5.0).unwrap();
        assert_eq!(p_stalled.phase, "stalled");

        // An imported/unreachable run (alive = None) also expires once its heartbeat ages past STALL_AFTER
        let imp_db = app.settings.imported_dir().join("old/metrics.db");
        write_metrics_db(&imp_db, "imported", t0);
        let mut imp = e.clone();
        imp.metrics_db = Some(imp_db.display().to_string());
        assert_eq!(app.progress_at(&imp, None, t0 + 1.0).unwrap().phase, "training");
        assert_eq!(app.progress_at(&imp, None, t0 + metrics::STALL_AFTER + 5.0).unwrap().phase, "imported");
        // Once in the terminal imported phase, it stays cached past TTL
        assert_eq!(app.progress_at(&imp, None, t0 + metrics::STALL_AFTER + 100.0).unwrap().phase, "imported");
        assert_eq!(
            app.progress_cache.lock().unwrap()[imp.metrics_db.as_deref().unwrap()].cached_at,
            t0 + metrics::STALL_AFTER + 5.0
        );

        // An inactive run (alive = Some(false)) stays cached past TTL while the store is unchanged
        assert_eq!(app.progress_at(&e, Some(false), t0 + 1.0).unwrap().phase, "unknown");
        assert_eq!(app.progress_at(&e, Some(false), t0 + 1000.0).unwrap().phase, "unknown");
        assert_eq!(app.progress_cache.lock().unwrap()[e.metrics_db.as_deref().unwrap()].cached_at, t0 + 1.0);
    }

    /// After a rollback, a run that a newer expmgr started ends as its own record and exit code say, though its store
    /// is of a version this server does not show
    #[test]
    fn a_newer_store_does_not_change_how_a_run_ends() {
        let (_dir, app) = test_app();
        for (name, recorded, code, status, error) in [
            ("g/finished", "finished", Some(0), Status::Finished, None),
            ("g/failed", "failed", Some(1), Status::Failed, Some("the last line")),
            ("g/killed", "running", None, Status::Interrupted, Some("interrupted")),
        ] {
            let run_dir = app.settings.experiment_dir(name).join("run");
            write_metrics_db(&run_dir.join("metrics.db"), recorded, now());
            let store = rusqlite::Connection::open(run_dir.join("metrics.db")).unwrap();
            // Its events are not the ones this server knows
            store.execute_batch("INSERT INTO meta VALUES ('schema_version', '99');
                INSERT INTO events VALUES (1, 'exception', NULL, NULL, '{\"message\": \"misread\"}');").unwrap();
            std::fs::write(run_log(&run_dir), "the last line\n").unwrap();
            app.db().insert_managed(name, "c.yaml", "", None, "main", "exp/x", "/w", run_dir.to_str().unwrap(), &json!({})).unwrap();
            app.db().set_status(name, Status::Running).unwrap();
            assert!(app.progress(&app.get(name).unwrap(), Some(true)).is_none(), "{name}");
            app.finalize(name, code).unwrap();
            let e = app.get(name).unwrap();
            assert_eq!(e.status, status, "{name}");
            assert!(e.error.as_deref().unwrap_or("").contains(error.unwrap_or("")) && e.error.is_some() == error.is_some(), "{name}: {:?}", e.error);
        }
    }

    #[test]
    fn stop_stage_progresses_by_stage_and_grace() {
        use super::stop_stage_at;
        use std::time::Duration;
        let grace = [Duration::from_secs(120), Duration::from_secs(30)];
        // Stage 0 (SIGINT): advances to SIGTERM at 120s and SIGKILL at 150s
        assert_eq!(stop_stage_at(0, 1000.0, 1000.0, grace), 0);
        assert_eq!(stop_stage_at(0, 1000.0, 1119.9, grace), 0);
        assert_eq!(stop_stage_at(0, 1000.0, 1120.0, grace), 1);
        assert_eq!(stop_stage_at(0, 1000.0, 1149.9, grace), 1);
        assert_eq!(stop_stage_at(0, 1000.0, 1150.0, grace), 2);
        // Stage 1 (explicit SIGTERM): immediate SIGTERM, auto-SIGKILL after kill grace (30s)
        assert_eq!(stop_stage_at(1, 1005.0, 1005.0, grace), 1);
        assert_eq!(stop_stage_at(1, 1005.0, 1034.9, grace), 1);
        assert_eq!(stop_stage_at(1, 1005.0, 1035.0, grace), 2);
        // Stage 2 (explicit SIGKILL): always SIGKILL immediately
        assert_eq!(stop_stage_at(2, 1005.0, 1005.0, grace), 2);
    }
}
