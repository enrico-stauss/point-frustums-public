//! Waiting for an executor to be ready, and the recovery of a lost run under restart policy
//! `restart-from-checkpoint`: queued first, the executor's machine started for it, resumed from the newest checkpoint
//! kept where it outlives the machine (a colab host's Drive), else from the newest pulled here

use super::*;
use crate::executor::Executor;

impl App {
    /// Wait while the executor cannot prepare the training (`Executor::waiting`, e.g. a colab host whose session
    /// does not run): the reason is the experiment's `error` meanwhile, so it shows where it waits. A recovery starts the
    /// executor's machine (once) if it is down. False if it was stopped meanwhile (then it is stopped). A server restart
    /// puts it back into the queue (`recover`), and it waits again
    pub(super) async fn wait_until_ready(&self, name: &str, x: &dyn Executor, recovering: bool) -> Result<bool> {
        let (mut said, mut started) = (None, false);
        while let Some(w) = x.waiting().await {
            let why = w.reason;
            {
                let db = self.db();
                if db.must_get(name)?.stop_requested {
                    let stopped = [
                        ("status", s("stopped")),
                        ("ended", f(now())),
                        ("stop_requested", 0.into()),
                        ("stop_requested_at", null()),
                        ("stop_stage", 0.into()),
                        ("error", null()),
                    ];
                    db.update(name, &stopped)?;
                    return Ok(false);
                }
                if said.as_ref() != Some(&why) {
                    tracing::info!("{name}: {why}");
                    db.update(name, &[("error", s(why.clone()))])?;
                    said = Some(why);
                }
            }
            if w.startable && recovering && !started {
                // The user opted into this with the restart policy: the only start of a billed machine not asked for
                started = true;
                tracing::warn!("{name}: starting the machine of {} to recover (restart_policy restart-from-checkpoint)", x.id());
                match x.start_runtime().await {
                    Ok(_) => continue,
                    Err(err) => tracing::error!("{name}: starting {}: {err:#}", x.id()),
                }
            }
            tokio::time::sleep(self.settings.tick.max(std::time::Duration::from_secs(1)) * 5).await;
        }
        if said.is_some() {
            self.db().update(name, &[("error", null())])?;
        }
        Ok(true)
    }

    /// A lost run under restart policy `restart-from-checkpoint`: queued first to resume from its newest checkpoint
    /// (kept where it outlives the machine, else pulled here), at most `MAX_RECOVERIES` times
    pub(super) fn recover_if_asked(&self, e: &Experiment) -> Result<()> {
        if RestartPolicy::of(&e.options).unwrap_or_default() != RestartPolicy::RestartFromCheckpoint {
            return Ok(());
        }
        let mut options = e.options.clone();
        let used = options.get("recoveries").and_then(Value::as_u64).unwrap_or(0);
        if used >= super::runs::MAX_RECOVERIES {
            let note = format!("interrupted again after {used} recoveries (restart_policy): resume it by hand");
            self.db().update(&e.name, &[("error", s(note))])?;
            return Ok(());
        }
        options["recover"] = json!(true);
        options["recoveries"] = json!(used + 1);
        let db = self.db();
        db.update(&e.name, &[("options", options.to_string().into())])?;
        db.enqueue_front(&e.name)?;
        drop(db);
        self.forget_checkpoints(&e.name);
        self.wake.notify_one();
        tracing::warn!("{}: lost; recovering from its newest checkpoint (restart_policy, recovery {})", e.name, used + 1);
        Ok(())
    }

    /// The checkpoint a recovery resumes from: the newest complete one kept by the executor (a colab host's Drive),
    /// else the newest pulled into the run directory here
    pub(super) async fn recovery_checkpoint(&self, e: &Experiment, x: &dyn Executor, run_dir: &Path) -> Result<String> {
        let rule = self.manifest().adapter.checkpoints.clone();
        let kept = x.kept(run_dir, &rule).await.unwrap_or_else(|err| {
            tracing::warn!("{}: the checkpoints kept on {}: {err:#}", e.name, x.id());
            vec![]
        });
        let (ckpt, from) = match rule.newest(kept) {
            Some(c) => (c, "kept on Drive"),
            None => (
                rule.newest(self.local_entries(e).await)
                    .with_context(|| format!("{}: no complete checkpoint to recover from (none on Drive, none pulled here)", e.name))?,
                "pulled here",
            ),
        };
        tracing::info!("{}: recovers from {} ({from})", e.name, ckpt.rel);
        Ok(ckpt.rel)
    }
}
