//! A training's life: launch, monitor, finalize, stop, resume, and its liveness and progress

use super::*;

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
/// Whether an exit without the launcher's record looks like an outside stop that a resume continues (no exit code:
/// killed hard or a reboot; or a stop signal: hang-up, interrupt, kill, terminate), rather than a crash of the
/// training itself (a plain non-zero code, or a signal such as SIGSEGV or SIGABRT), which a resume would repeat
fn stopped_from_outside(code: Option<i64>) -> bool {
    match code {
        None => true,
        Some(c) => [libc::SIGHUP, libc::SIGINT, libc::SIGKILL, libc::SIGTERM].iter().any(|&sig| c == 128 + i64::from(sig)),
    }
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
    /// Before the first tick: the trainings of a previous server process. A preparation that did not get to start
    /// its process is queued again; a training that died while no server watched it (crash or reboot of the machine)
    /// holds the queue, so that the user resumes it first or continues without it (it is finalized by the first tick)
    pub(super) async fn recover(&self) -> Result<()> {
        if let Err(err) = self.recover_rebases().await {
            tracing::error!("recover: rebases: {err:#}");
        }
        let mut interrupted = vec![];
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        for e in active {
            // Preparing: the server may have gone down after the spawn but before it stored the handle
            if e.status == Status::Preparing && self.adopt_launch(&e).await? {
                continue;
            }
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

    /// Record the training a launch started if its handle was never stored: the executor finds it by the run's log
    /// and the time the experiment was queued. Without this, the experiment went back to the queue while its training
    /// ran on, and could be launched a second time into the same run directory
    async fn adopt_launch(&self, e: &Experiment) -> Result<bool> {
        let Some(run_dir) = e.run_dir.as_deref() else { return Ok(false) };
        let log = Path::new(run_dir).join("run.log");
        let Some(handle) = self.executor.adopt(&log, e.queued_at.unwrap_or(f64::INFINITY)).await else { return Ok(false) };
        // A resume's checkpoint was used by this launch (launch removes it after the spawn)
        let mut options = e.options.clone();
        if let Some(o) = options.as_object_mut() {
            o.remove("resume_from");
        }
        self.db().update(
            &e.name,
            &[
                ("status", s("running")),
                ("pid", handle.pid.into()),
                ("started", f(handle.started)),
                ("ended", null()),
                ("exit_code", null()),
                ("error", null()),
                ("executor", s(handle.executor.clone())),
                ("executor_state", s(serde_json::to_string(&handle)?)),
                ("options", options.to_string().into()),
            ],
        )?;
        tracing::warn!("{}: adopted its training (pid {}), started before the server went down", e.name, handle.pid);
        Ok(true)
    }

    /// The executor's state of an experiment's training (Gone without a process), remembered for `alive`
    pub(super) async fn poll(&self, e: &Experiment) -> RunState {
        let state = match Handle::of(e) {
            Some(h) => self.executor.poll(&h).await,
            None => RunState::Gone { exit: None },
        };
        self.run_states.lock().unwrap().insert(e.name.clone(), state);
        state
    }

    /// Snapshot, extension, spawn
    pub(super) async fn launch(self: Arc<Self>, name: &str) -> Result<()> {
        self.busy.lock().unwrap().insert(name.to_string());
        let e = self.get(name)?;
        let worktree = PathBuf::from(e.worktree.as_deref().context("no worktree")?);
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run dir")?);
        std::fs::create_dir_all(&run_dir)?;
        // A resume continues the checkpoint with the code it was trained with: refuse if the worktree changed since
        if let (Some(_), Some(previous)) = (e.options.get("resume_from"), e.snapshot_commit.as_deref()) {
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
            self.db().update(
                name,
                &[("status", s("stopped")), ("ended", f(now())), ("stop_requested", 0.into()), ("stop_requested_at", null())],
            )?;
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
                ("stop_requested_at", null()),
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
        self.busy.lock().unwrap().remove(name);
        tracing::info!("started {name} (pid {pid}, commit {commit}{})", resume.as_ref().map(|c| format!(", resumed from {}", c.display())).unwrap_or_default());
        // From here on the scheduler's tick polls it, like every running training (also after a server restart)
        Ok(())
    }

    /// A stopping training that still runs: send the signal its stop request has reached by now (SIGINT at once,
    /// SIGTERM after the first grace period, SIGKILL after the second), each once per server process
    pub(super) async fn escalate_stop(&self, e: &Experiment) {
        let Some(handle) = Handle::of(e) else { return };
        // Stopping before this field existed: count from now
        let Some(at) = e.stop_requested_at.or_else(|| self.db().update(&e.name, &[("stop_requested_at", f(now()))]).ok().map(|_| now()))
        else {
            return;
        };
        let [term, kill] = self.settings.stop_grace;
        let age = now() - at;
        let stage = if age >= (term + kill).as_secs_f64() { 2 } else if age >= term.as_secs_f64() { 1 } else { 0 };
        if self.stop_sent.lock().unwrap().get(&e.name).is_some_and(|&sent| sent >= stage) {
            return;
        }
        let signal = [libc::SIGINT, libc::SIGTERM, libc::SIGKILL][stage];
        if stage > 0 {
            tracing::warn!("{}: still running {age:.0} s after the stop, sending signal {signal}", e.name);
        }
        match self.executor.signal(&handle, signal).await {
            Ok(_) => {
                self.stop_sent.lock().unwrap().insert(e.name.clone(), stage);
            }
            Err(err) => tracing::error!("{}: signal {signal}: {err:#}", e.name),
        }
    }

    /// The process is gone: derive the final status from the stop request and the run's own record
    pub(super) fn finalize(&self, name: &str, code: Option<i32>) -> Result<()> {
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
        } else if ended_unexpectedly(&e) && stopped_from_outside(code) && e.status != Status::Preparing {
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
                ("stop_requested_at", null()),
            ],
        )?;
        self.run_states.lock().unwrap().remove(name);
        self.stop_sent.lock().unwrap().remove(name);
        tracing::info!("{name} ended: {} ({code:?})", status.as_str());
        Ok(())
    }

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
                Handle::of(&e).context("no process")?;
                // The tick sends the signals (SIGINT now, SIGTERM and SIGKILL if it does not end), by the age of the
                // request: a server restart in between continues the escalation. Stop on a stopping training moves
                // on to SIGTERM at once
                let at = match e.stop_requested_at {
                    Some(_) if e.status == Status::Stopping => now() - self.settings.stop_grace[0].as_secs_f64(),
                    _ => now(),
                };
                self.db().update(name, &[("stop_requested", 1.into()), ("stop_requested_at", f(at)), ("status", s("stopping"))])?;
                self.wake.notify_one();
                Ok("stopping (SIGINT)".into())
            }
            other => bail!("{name} is not queued or running ({})", other.as_str()),
        }
    }

    /// Start an interrupted, failed or stopped training over: its run directory is kept under a new name next to it
    /// (`run.<status>-<time>`), and the experiment is a draft again, with the same branch and code, so that its config
    /// can be changed before it is queued. Returns where the old run went (None: it had no run directory yet)
    pub fn restart(&self, name: &str) -> Result<Option<String>> {
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Interrupted | Status::Failed | Status::Stopped) {
            bail!("{name} cannot be restarted in status {} (only an interrupted, failed or stopped one)", e.status.as_str());
        }
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run directory")?);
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
        if let Some(o) = options.as_object_mut() {
            o.remove("resume_from");
        }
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
                ("stop_requested", 0.into()),
                ("stop_requested_at", null()),
                ("options", options.to_string().into()),
            ],
        )?;
        self.run_states.lock().unwrap().remove(name);
        tracing::info!("{name}: restarted (draft again; the old run is in {})", kept.as_deref().unwrap_or("-"));
        Ok(kept)
    }

    /// Resume an interrupted, failed or stopped training from the newest checkpoint of its run: it is queued first and
    /// continues in the same log directory (see expmgr.launch, EXPMGR_RESUME). Returns the checkpoint.
    pub fn resume(&self, name: &str) -> Result<String> {
        let e = self.get(name)?;
        if e.kind != "managed" || !matches!(e.status, Status::Interrupted | Status::Failed | Status::Stopped) {
            bail!("{name} cannot be resumed in status {}", e.status.as_str());
        }
        let run_dir = PathBuf::from(e.run_dir.as_deref().context("no run directory")?);
        let (ckpt, _) = newest_checkpoint(&run_dir)
            .with_context(|| format!("{name} has no checkpoint to resume from; restart it to train from the beginning"))?;
        let ckpt = ckpt.display().to_string();
        let mut options = if e.options.is_object() { e.options.clone() } else { json!({}) };
        options["resume_from"] = json!(ckpt);
        self.db().update(name, &[("options", options.to_string().into())])?;
        self.db().enqueue_front(name)?;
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
}

#[cfg(test)]
mod tests {
    #[test]
    fn crashes_are_not_interruptions() {
        use super::stopped_from_outside;
        assert!(stopped_from_outside(None), "killed hard or a reboot");
        assert!(stopped_from_outside(Some(143)) && stopped_from_outside(Some(137)), "SIGTERM, SIGKILL");
        assert!(!stopped_from_outside(Some(1)), "a plain error exit");
        assert!(!stopped_from_outside(Some(139)) && !stopped_from_outside(Some(134)), "SIGSEGV, SIGABRT");
    }
}
