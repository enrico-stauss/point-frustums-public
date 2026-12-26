//! A run seen through its executor: which executor it has, what state it is in, its checkpoints. Everything else of a
//! run (`metrics.db`, `run.log`, a job's progress and result) is read from the local mirror of its directory, which the
//! executor's `sync` keeps current for a run elsewhere: those reads stay plain file reads for every executor

use super::*;

/// The run's console log in the local mirror of its run directory
pub(crate) fn run_log(run_dir: &Path) -> PathBuf {
    run_dir.join("run.log")
}

/// The log of the run directory's latest preparation: everything before its training started, on every executor
pub(crate) fn build_log(run_dir: &Path) -> PathBuf {
    run_dir.join("build.log")
}

/// What to do when a run is lost (its process ended without shutting down: crash, reboot, a host that went away);
/// `options.restart_policy`, A6 of the architecture. `none`: the run is interrupted and resumed by hand.
/// `restart-from-checkpoint`: it is queued first and resumes from its newest checkpoint pulled here
/// (uploaded to the new machine); a colab host's runtime is started for it, which the user opts into with this policy
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RestartPolicy {
    #[default]
    None,
    RestartFromCheckpoint,
}

/// How often one run recovers by itself before it stays interrupted (a run that keeps being lost costs each time)
pub const MAX_RECOVERIES: u64 = 3;

impl RestartPolicy {
    pub fn of(options: &Value) -> Result<Self> {
        // null: a PATCH that removes the option
        let Some(v) = options.get("restart_policy").filter(|v| !v.is_null()) else { return Ok(Self::None) };
        serde_json::from_value(v.clone())
            .with_context(|| format!("restart_policy {v}: give \"none\" (resume by hand) or \"restart-from-checkpoint\""))
    }
}

/// How long (seconds) the final sync of an ended run is tried again before it is finished with the files at hand
pub(crate) const FINAL_SYNC_BOUND: f64 = 600.0;

/// The scheduler state key of a training's failed final sync
pub(crate) fn final_sync_key(name: &str) -> String {
    format!("final_sync:{name}")
}

pub(crate) enum FinalSync {
    /// Finish it now
    Done,
    /// Try the sync again on the next tick; failing since then
    Retry { since: f64, error: String },
}

impl App {
    /// The executor of an experiment's training and its handle; None if no executor started it (not run yet,
    /// imported, or from before handles). An executor this server does not have is an error, never `local`
    pub(crate) fn run_of(&self, e: &Experiment) -> Result<Option<(Arc<dyn Executor>, Handle)>> {
        let Some(h) = Handle::of(e) else { return Ok(None) };
        Ok(Some((self.executors.get(&e.executor).with_context(|| format!("{}: its training", e.name))?, h)))
    }

    /// The executor's state of an experiment's training (Gone without a process), remembered for `alive`. A live or
    /// ended run is synced into its local directory first, so that finalize and every reader see its last files; an
    /// ended run whose final sync fails is Unreachable (not finalized) until a sync succeeds or `FINAL_SYNC_BOUND` passed
    pub(super) async fn poll(&self, e: &Experiment) -> RunState {
        let state = match self.run_of(e) {
            Ok(Some((x, h))) => {
                let state = x.poll(&h).await.state;
                let synced = match (&state, e.run_dir.as_deref()) {
                    (RunState::Alive | RunState::Gone { .. }, Some(dir)) => x.sync(&h, Path::new(dir)).await,
                    _ => Ok(()),
                };
                let synced = self.store_kept(e, synced);
                match (state, synced) {
                    (RunState::Gone { exit }, synced) => self.after_final_sync(e, synced, exit),
                    (state, Err(err)) => {
                        tracing::warn!("{}: sync of the run: {err:#}", e.name);
                        state
                    }
                    (state, Ok(())) => state,
                }
            }
            Ok(None) => RunState::Gone { exit: None },
            Err(err) => self.unknown_executor(e, err),
        };
        self.run_states.lock().unwrap().insert(e.name.clone(), state.clone());
        state
    }

    /// A sync that kept the local store (`StoreKept`) is done: its reason shows as the experiment's error
    fn store_kept(&self, e: &Experiment, synced: Result<()>) -> Result<()> {
        let Err(err) = synced else { return Ok(()) };
        let Some(kept) = err.chain().find_map(|c| c.downcast_ref::<crate::executor::StoreKept>()) else { return Err(err) };
        let msg = format!("metrics: {kept}");
        if e.error.as_deref() != Some(msg.as_str()) {
            tracing::warn!("{}: {msg}", e.name);
            if let Err(err) = self.db().update(&e.name, &[("error", s(msg))]) {
                tracing::error!("{}: {err:#}", e.name);
            }
        }
        Ok(())
    }

    /// An ended training after its final sync: Gone if its files are complete or the bound passed; else Unreachable
    /// since the first failure, with "finishing: final sync failed" as its error
    fn after_final_sync(&self, e: &Experiment, synced: Result<()>, exit: Option<i32>) -> RunState {
        match self.final_sync(&final_sync_key(&e.name), synced) {
            Ok(FinalSync::Done) => RunState::Gone { exit },
            Ok(FinalSync::Retry { since, error }) => {
                let msg = format!("finishing: final sync failed: {error}");
                if e.error.as_deref() != Some(msg.as_str()) {
                    tracing::warn!("{}: {msg}", e.name);
                    if let Err(err) = self.db().update(&e.name, &[("error", s(msg))]) {
                        tracing::error!("{}: {err:#}", e.name);
                    }
                }
                RunState::Unreachable { since }
            }
            Err(err) => {
                tracing::error!("{}: final sync: {err:#}", e.name);
                RunState::Unreachable { since: now() }
            }
        }
    }

    /// Whether a run that ended can be finished after its final sync. A failed sync is tried again on the next ticks;
    /// its first failure is stored (scheduler state `key`), so that the bound holds across a server restart
    pub(crate) fn final_sync(&self, key: &str, synced: Result<()>) -> Result<FinalSync> {
        let db = self.db();
        let stored = db.state(key)?;
        let Err(err) = synced else {
            if stored.is_some() {
                db.set_state(key, None)?;
            }
            return Ok(FinalSync::Done);
        };
        let error = format!("{err:#}");
        let since = stored.as_ref().and_then(|v| v["since"].as_f64()).unwrap_or_else(now);
        db.set_state(key, Some(&json!({"since": since, "error": error})))?;
        if now() - since >= FINAL_SYNC_BOUND {
            return Ok(FinalSync::Done);
        }
        Ok(FinalSync::Retry { since, error })
    }

    /// The note for a run finished without its final files (the bound passed), taken from the scheduler state
    pub(crate) fn take_final_sync_failure(&self, key: &str) -> Result<Option<String>> {
        let db = self.db();
        let Some(v) = db.state(key)? else { return Ok(None) };
        db.set_state(key, None)?;
        let mins = FINAL_SYNC_BOUND / 60.0;
        Ok(Some(format!("its final sync failed for {mins:.0} min ({}); finished with the files at hand", v["error"].as_str().unwrap_or("?"))))
    }

    /// A run whose executor this server lacks keeps its status (it may run on): unreachable, with the reason as its
    /// error (written once; finalize clears it)
    fn unknown_executor(&self, e: &Experiment, err: anyhow::Error) -> RunState {
        let msg = format!("{err:#}");
        if e.error.as_deref() != Some(msg.as_str()) {
            tracing::error!("{msg}");
            if let Err(err) = self.db().update(&e.name, &[("error", s(msg))]) {
                tracing::error!("{}: {err:#}", e.name);
            }
        }
        let since = match self.run_states.lock().unwrap().get(&e.name) {
            Some(RunState::Unreachable { since }) => *since,
            _ => now(),
        };
        RunState::Unreachable { since }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_policies() {
        assert_eq!(RestartPolicy::of(&json!({})).unwrap(), RestartPolicy::None);
        assert_eq!(RestartPolicy::of(&json!({"restart_policy": "none"})).unwrap(), RestartPolicy::None);
        // A PATCH that removes both policies
        super::super::check_client_options(&json!({"restart_policy": null, "ckpt_pull": null})).unwrap();
        let recover = json!({"restart_policy": "restart-from-checkpoint"});
        assert_eq!(RestartPolicy::of(&recover).unwrap(), RestartPolicy::RestartFromCheckpoint);
        let err = format!("{:#}", super::super::check_client_options(&json!({"restart_policy": "always"})).unwrap_err());
        assert!(err.contains("restart-from-checkpoint"), "{err}");
        for pull in ["none", "end"] {
            let o = json!({"restart_policy": "restart-from-checkpoint", "ckpt_pull": pull});
            let err = format!("{:#}", super::super::check_client_options(&o).unwrap_err());
            assert!(err.contains("ckpt_pull"), "{err}");
        }
        super::super::check_client_options(&json!({"restart_policy": "restart-from-checkpoint", "ckpt_pull": "new"})).unwrap();
        for own in ["recover", "recoveries"] {
            assert!(super::super::check_client_options(&json!({own: true})).is_err(), "{own} is the server's");
        }
    }
}
