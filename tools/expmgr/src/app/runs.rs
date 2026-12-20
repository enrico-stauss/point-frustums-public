//! A run seen through its executor: which executor it has, what state it is in, its checkpoints. Everything else of a
//! run (`metrics.db`, `run.log`, a job's progress and result) is read from the local mirror of its directory, which the
//! executor's `sync` keeps current for a run elsewhere: those reads stay plain file reads for every executor

use super::*;
use crate::executor::Ckpt;

/// The run's console log in the local mirror of its run directory
pub(crate) fn run_log(run_dir: &Path) -> PathBuf {
    run_dir.join("run.log")
}

/// What to do when a run is lost (its process ended without shutting down: crash, reboot, a host that went away);
/// `options.restart_policy`, A6 of the architecture. Only `none` exists: the run is interrupted and resumed by hand
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RestartPolicy {
    #[default]
    None,
}

impl RestartPolicy {
    pub fn of(options: &Value) -> Result<Self> {
        let Some(v) = options.get("restart_policy") else { return Ok(Self::None) };
        serde_json::from_value(v.clone()).with_context(|| format!("restart_policy {v}: the only policy is \"none\" (resume by hand)"))
    }
}

impl App {
    /// The executor of an experiment's training and its handle; None if no executor started it (not run yet,
    /// imported, or from before handles). An executor this server does not have is an error, never `local`
    pub(crate) fn run_of(&self, e: &Experiment) -> Result<Option<(Arc<dyn Executor>, Handle)>> {
        let Some(h) = Handle::of(e) else { return Ok(None) };
        Ok(Some((self.executors.get(&e.executor).with_context(|| format!("{}: its training", e.name))?, h)))
    }

    /// The executor's state of an experiment's training (Gone without a process), remembered for `alive`. A live or
    /// ended run is synced into its local directory first, so that finalize and every reader see its last files
    pub(super) async fn poll(&self, e: &Experiment) -> RunState {
        let state = match self.run_of(e) {
            Ok(Some((x, h))) => {
                let state = x.poll(&h).await.state;
                if let (RunState::Alive | RunState::Gone { .. }, Some(dir)) = (&state, e.run_dir.as_deref()) {
                    if let Err(err) = x.sync(&h, Path::new(dir)).await {
                        tracing::warn!("{}: sync of the run: {err:#}", e.name);
                    }
                }
                state
            }
            Ok(None) => RunState::Gone { exit: None },
            Err(err) => self.unknown_executor(e, err),
        };
        self.run_states.lock().unwrap().insert(e.name.clone(), state.clone());
        state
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

    /// The checkpoint entries of an experiment's run, from its executor; a run no executor started has only its local
    /// directory
    pub async fn checkpoints(&self, e: &Experiment) -> Result<Vec<Ckpt>> {
        let rule = self.manifest().adapter.checkpoints.clone();
        match self.run_of(e)? {
            Some((x, h)) => x.checkpoints(&h, &rule).await,
            None => {
                let Some(run) = e.run_dir.clone() else { return Ok(vec![]) };
                Ok(tokio::task::spawn_blocking(move || rule.list(Path::new(&run))).await?)
            }
        }
    }

    /// The newest complete checkpoint entry of an experiment's run
    pub async fn newest_checkpoint(&self, e: &Experiment) -> Result<Option<Ckpt>> {
        Ok(self.manifest().adapter.checkpoints.newest(self.checkpoints(e).await?))
    }

    /// A complete checkpoint entry of the run as a local path (fetched by its executor if it lies elsewhere)
    pub async fn fetch_checkpoint(&self, e: &Experiment, rel: &str) -> Result<PathBuf> {
        let run_dir = e.run_path()?;
        let entry = self.checkpoints(e).await?.into_iter().find(|c| c.rel == rel).with_context(|| {
            format!("{rel} is not a checkpoint of {} by the adapter's rule ([adapter.checkpoints]); pick one of \
                     GET /api/experiments/{}/checkpoints", e.name, e.name)
        })?;
        ensure!(entry.complete, "the checkpoint {rel} of {} is not complete yet; wait until it is written", e.name);
        match self.run_of(e)? {
            Some((x, h)) => x.fetch(&h, rel, &run_dir).await,
            None => Ok(run_dir.join(rel)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_only_restart_policy_is_none() {
        assert_eq!(RestartPolicy::of(&json!({})).unwrap(), RestartPolicy::None);
        assert_eq!(RestartPolicy::of(&json!({"restart_policy": "none"})).unwrap(), RestartPolicy::None);
        let err = format!("{:#}", super::super::check_client_options(&json!({"restart_policy": "restart-from-checkpoint"})).unwrap_err());
        assert!(err.contains("the only policy is \"none\""), "{err}");
    }
}
