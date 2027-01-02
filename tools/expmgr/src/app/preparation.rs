//! A launch's preparation and its Stop: everything between the snapshot and the spawn (the extension, the wait for the
//! executor, its prepare) races against the stop request, whose flag in the DB is the truth and outlives a restart.
//! Dropping the preparation ends its running step: a build and every longer step on a host run under `remote.py step`,
//! which ends with its stdin.

use super::*;

impl App {
    /// Until the experiment is asked to stop
    pub(super) async fn stop_requested(&self, name: &str) {
        loop {
            // Made before the flag is read: a request in between still wakes it (`notify_waiters` reaches every
            // `Notified` made before it, polled or not)
            let asked = self.stop_asked.notified();
            if self.get(name).is_ok_and(|e| e.stop_requested) {
                return;
            }
            asked.await;
        }
    }

    /// What `launch` spawns, prepared where it runs
    pub(super) async fn prepare_launch(&self, x: &dyn Executor, e: &Experiment, worktree: &Path, commit: &str) -> Result<LaunchSpec> {
        let run_dir = e.run_path()?;
        let build = self.extension(x, worktree, commit, &run_dir).await?;
        // A resume: the checkpoint (relative to the run directory) for the launcher, used once. A recovery's is chosen
        // before its executor's machine is started: without one it starts none
        let recovering = e.options.get("recover").is_some();
        let resume = match e.options.get("resume_from").and_then(Value::as_str) {
            Some(c) => Some(run_dir.join(c)),
            None if recovering => Some(run_dir.join(self.recovery_checkpoint(e).await?)),
            None => None,
        };
        self.wait_until_ready(&e.name, x, recovering).await?;
        let mut spec = self.launch_spec(x, e, worktree, &run_dir, commit, resume.as_deref(), build)?;
        spec.recovers = recovering;
        x.prepare(&spec, &build_log(&run_dir)).await?;
        Ok(spec)
    }

    /// Before a preparation: the log of an earlier one goes, which would pass for this one's until a step writes
    pub(super) fn forget_build_log(&self, e: &Experiment) {
        let Some(log) = e.run_dir.as_deref().map(|d| build_log(Path::new(d))) else { return };
        if let Err(err) = std::fs::remove_file(&log)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("{}: removing the earlier {}: {err}", e.name, log.display());
        }
    }

    /// How a preparation ended, as the last line of its log, also if no step has written one: that is where the reason
    /// is looked for, and an earlier run's log next to it is older
    pub(super) fn note_preparation(&self, e: &Experiment, text: &str) {
        use std::io::Write;
        let Some(log) = e.run_dir.as_deref().map(|d| build_log(Path::new(d))) else { return };
        let file = std::fs::OpenOptions::new().append(true).create(true).open(log);
        if let Err(err) = file.and_then(|mut f| writeln!(f, "{text}")) {
            tracing::warn!("{}: its preparation's log: {err}", e.name);
        }
    }

    /// Why a preparation failed, without the output of the failed step that the error repeats and its log has already
    pub(super) fn note_failure(&self, e: &Experiment, error: &anyhow::Error) {
        let error = format!("{error:#}");
        // The step that failed wrote last, and the error repeats at most the last 4000 characters of its output. Never the
        // whole log: the caller holds the database
        let log = e.run_dir.as_deref().map(|d| build_log(Path::new(d)));
        let logged = log.and_then(|log| crate::files::tail(&log, 64 * 1024).ok()).map(|(text, _)| text).unwrap_or_default();
        let reason = match error.split_once('\n') {
            Some((first, output)) if logged.contains(output.trim()) => first,
            _ => &error,
        };
        self.note_preparation(e, &format!("failed: {reason}"));
    }

    /// End a launch that was asked to stop before its training started: `stopped`, without its pending resume or
    /// recovery (a later resume by hand chooses its checkpoint anew, and starts no billed machine). False, and nothing
    /// changes, if it does not prepare or no stop was requested
    pub(super) fn stop_before_spawn(&self, name: &str) -> Result<bool> {
        {
            let db = self.db();
            let e = db.must_get(name)?;
            if e.status != Status::Preparing || !e.stop_requested {
                return Ok(false);
            }
            let mut options = e.options.clone();
            super::recovery::drop_pending_resume(&mut options, false);
            let fields = [
                ("status", s("stopped")),
                ("ended", f(now())),
                ("error", null()),
                ("stop_requested", 0.into()),
                ("stop_requested_at", null()),
                ("stop_stage", 0.into()),
                ("options", options.to_string().into()),
            ];
            // Before the status: who sees that it stopped finds the reason
            self.note_preparation(&e, "stopped: the preparation was cancelled, no training started");
            db.update(name, &fields)?;
        }
        tracing::info!("{name}: stopped before its training started");
        // Its slot is free
        self.wake.notify_one();
        Ok(true)
    }

    /// The preparations asked to stop that nothing works on (their launch panicked)
    pub(super) fn stop_abandoned(&self, preparing: &[Experiment]) {
        for e in preparing.iter().filter(|e| e.stop_requested && !self.is_busy(&e.name)) {
            if let Err(err) = self.stop_before_spawn(&e.name) {
                tracing::error!("{}: stop: {err:#}", e.name);
            }
        }
    }
}
