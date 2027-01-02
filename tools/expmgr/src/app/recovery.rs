//! Waiting for an executor to be ready, and the recovery of a lost run under restart policy
//! `restart-from-checkpoint`: queued first, the executor's machine started for it, resumed from the newest checkpoint
//! pulled here

use super::*;
use crate::executor::Executor;
use crate::plugins::{Code, code_of};

/// How often a recovery tries to start its executor's machine before the run fails
pub(crate) const START_ATTEMPTS: u32 = 3;
/// The longest pause between two tries while the provider has no machine free
const CAPACITY_PAUSE: std::time::Duration = std::time::Duration::from_secs(600);

/// Drop a pending resume from the options: the checkpoint to resume from and a pending recovery; `fresh` (a run from
/// the beginning) also the recoveries used. True if one was pending
pub(super) fn drop_pending_resume(options: &mut Value, fresh: bool) -> bool {
    let Some(o) = options.as_object_mut() else { return false };
    let resume = o.remove("resume_from").is_some();
    let recover = o.remove("recover").is_some();
    if fresh {
        o.remove("recoveries");
    }
    resume || recover
}

/// Whether the next launch continues a run (a resume, or a recovery) rather than starting one
pub(super) fn resumes(options: &Value) -> bool {
    options.get("resume_from").is_some() || options.get("recover").is_some()
}

/// What the restart policy asks of a lost run
#[derive(Debug, PartialEq)]
pub(super) enum Recovery {
    /// Nothing: no policy
    None,
    /// Queue it first with these options (`recover`, one more of `recoveries`)
    Queue(Value, u64),
    /// No recovery left: this note is its error
    Exhausted(String),
}

/// The recovery a lost run gets under its restart policy `restart-from-checkpoint`, at most `MAX_RECOVERIES` times
/// without progress in between (`made_progress`)
pub(super) fn recovery_of(options: &Value) -> Recovery {
    if RestartPolicy::of(options).unwrap_or_default() != RestartPolicy::RestartFromCheckpoint {
        return Recovery::None;
    }
    let used = options.get("recoveries").and_then(Value::as_u64).unwrap_or(0);
    if used >= super::runs::MAX_RECOVERIES {
        return Recovery::Exhausted(format!("interrupted again after {used} recoveries without a new checkpoint (restart_policy): resume it by hand"));
    }
    let mut options = options.clone();
    options["recover"] = json!(true);
    options["recoveries"] = json!(used + 1);
    Recovery::Queue(options, used + 1)
}

impl App {
    /// Wait while the executor cannot prepare the training (`Executor::waiting`, e.g. a colab host whose session
    /// does not run): the reason is the experiment's `error` meanwhile, so it shows where it waits. A recovery starts the
    /// executor's machine if it is down, again after a growing pause if that fails, and fails after `START_ATTEMPTS`.
    /// A Stop drops this wait (`stop_requested`). A server restart puts it back into the queue (`recover`), and it waits
    /// again
    pub(super) async fn wait_until_ready(&self, name: &str, x: &dyn Executor, recovering: bool) -> Result<()> {
        let tick = self.settings.tick.max(std::time::Duration::from_secs(1)) * 5;
        let (mut said, mut attempts, mut next_start) = (None, 0, std::time::Instant::now());
        while let Some(w) = x.waiting().await {
            ensure!(!w.failed, w.reason);
            let why = w.reason;
            {
                let db = self.db();
                if said.as_ref() != Some(&why) {
                    tracing::info!("{name}: {why}");
                    db.update(name, &[("error", s(why.clone()))])?;
                    said = Some(why);
                }
            }
            if w.startable && recovering && std::time::Instant::now() >= next_start {
                // The user opted into this with the restart policy: the only start of a billed machine not asked for
                attempts += 1;
                tracing::warn!("{name}: starting the machine of {} to recover (restart_policy restart-from-checkpoint)", x.id());
                match x.start_runtime().await {
                    Ok(_) => continue,
                    // Nothing is billed while it waits, and a place may come free in hours: no limit
                    Err(err) if code_of(&err) == Some(Code::Capacity) => {
                        let pause = (tick * 2u32.pow((attempts - 1).min(8))).min(CAPACITY_PAUSE);
                        let note = format!("no machine free for {} (again in {} s): {err:#}", x.id(), pause.as_secs());
                        tracing::warn!("{name}: {note}");
                        self.db().update(name, &[("error", s(note.clone()))])?;
                        said = Some(note);
                        next_start = std::time::Instant::now() + pause;
                    }
                    Err(err) if attempts >= START_ATTEMPTS || code_of(&err).is_some_and(Code::needs_the_user) => {
                        return Err(err.context(format!("starting the machine of {} to recover ({attempts} attempts)", x.id())));
                    }
                    Err(err) => {
                        let pause = tick * 2u32.pow(attempts - 1);
                        let note = format!("starting the machine of {} to recover failed (attempt {attempts} of {START_ATTEMPTS}, again in {} s): {err:#}", x.id(), pause.as_secs());
                        tracing::error!("{name}: {note}");
                        self.db().update(name, &[("error", s(note.clone()))])?;
                        said = Some(note);
                        next_start = std::time::Instant::now() + pause;
                    }
                }
            }
            tokio::time::sleep(tick).await;
        }
        if said.is_some() {
            self.db().update(name, &[("error", null())])?;
        }
        Ok(())
    }

    /// A lost run queued for its recovery (in `finalize`'s transaction): its checkpoints are listed anew, and the
    /// scheduler is woken
    pub(super) fn recovery_queued(&self, name: &str, n: u64) {
        self.forget_checkpoints(name);
        self.wake.notify_one();
        tracing::warn!("{name}: lost; recovering from its newest checkpoint (restart_policy, recovery {n})");
    }

    /// An entry of the run came here. A complete checkpoint written since it started is progress: the recoveries are
    /// counted anew, so that a long run on machines that go away now and then is not given up. Event files are none
    pub(super) async fn made_progress(&self, name: &str, rel: &str) -> Result<()> {
        let e = self.get(name)?;
        if e.options.get("recoveries").is_none() {
            return Ok(());
        }
        let here = self.local_entries(&e, &self.adapter_of(&e)?.checkpoints).await;
        let written = here.iter().find(|c| c.rel == rel && c.complete).map(|c| c.mtime);
        let db = self.db();
        // Read again: it may have ended, or been started over, meanwhile
        let Some(e) = db.get(name)?.filter(|e| e.options.get("recoveries").is_some()) else { return Ok(()) };
        if !matches!((written, e.started), (Some(written), Some(started)) if written > started) {
            return Ok(());
        }
        let mut options = e.options;
        options.as_object_mut().context("options")?.remove("recoveries");
        db.update(name, &[("options", options.to_string().into())])
    }

    /// The checkpoint a recovery resumes from: the newest complete one pulled into the run directory here (prepare
    /// uploads it to the new machine). Chosen before the machine is started, so that a recovery without one starts none
    pub(super) async fn recovery_checkpoint(&self, e: &Experiment) -> Result<String> {
        let rule = self.adapter_of(e)?.checkpoints;
        let ckpt = rule
            .newest(self.local_entries(e, &rule).await)
            .with_context(|| format!("{}: no complete checkpoint to recover from (none pulled here)", e.name))?;
        tracing::info!("{}: recovers from {} (pulled here)", e.name, ckpt.rel);
        Ok(ckpt.rel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A restart drops the recovery with the resume, and starts the count of recoveries anew
    #[test]
    fn dropping_a_pending_resume() {
        let mut o = json!({"resume_from": "a.ckpt", "recover": true, "recoveries": 2, "restart_policy": "restart-from-checkpoint"});
        assert!(drop_pending_resume(&mut o, false));
        assert_eq!(o, json!({"recoveries": 2, "restart_policy": "restart-from-checkpoint"}));
        assert!(!drop_pending_resume(&mut o, true));
        assert_eq!(o, json!({"restart_policy": "restart-from-checkpoint"}));
        assert!(drop_pending_resume(&mut json!({"recover": true}), false));
    }

    #[test]
    fn a_recovery_under_the_policy_and_its_bound() {
        assert_eq!(recovery_of(&json!({})), Recovery::None);
        let policy = json!({"restart_policy": "restart-from-checkpoint"});
        let Recovery::Queue(o, 1) = recovery_of(&policy) else { panic!() };
        assert_eq!((o["recover"].clone(), o["recoveries"].clone()), (json!(true), json!(1)));
        let used = json!({"restart_policy": "restart-from-checkpoint", "recoveries": super::super::runs::MAX_RECOVERIES});
        assert!(matches!(recovery_of(&used), Recovery::Exhausted(_)));
    }

    /// Only a complete checkpoint written since the start counts the recoveries anew: no event file, none from before. Of
    /// a directory its files count, not the directory's own time
    #[tokio::test]
    async fn what_counts_as_progress() {
        let dir = tempfile::tempdir().unwrap();
        let toml = "[train]\nbase_config = \"c.yaml\"\n[adapter]\nkind = \"argv\"\ntrain = [\"true\"]\n\
                    [adapter.checkpoints]\npattern = \"step=*\"\ndirectory = true\nstep_after = \"step=\"\nnewest = \"step\"\n";
        std::fs::write(dir.path().join("expmgr.toml"), toml).unwrap();
        let mut s = Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        let app = App::new(s).unwrap();
        let run = dir.path().join("run");
        let started = now() - 1000.0;
        let options = json!({"restart_policy": "restart-from-checkpoint", "recoveries": 2});
        app.db().insert_managed("g/a", "c.yaml", "", None, "main", "exp/g/a", "/w", &run.display().to_string(), &options).unwrap();
        app.db().update("g/a", &[("started", started.into())]).unwrap();
        let write = |rel: &str, at: f64| {
            let path = run.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "x").unwrap();
            let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs_f64(at);
            std::fs::File::options().write(true).open(&path).unwrap().set_modified(at).unwrap();
        };
        let left = async |rel: &str| {
            app.made_progress("g/a", rel).await.unwrap();
            app.get("g/a").unwrap().options.get("recoveries").cloned()
        };
        write("events.out.tfevents.1", started + 500.0);
        assert_eq!(left("events.out.tfevents.1").await, Some(json!(2)), "an event file");
        // Its directory is made now, after the start
        write("checkpoints/step=1/shard-0", started - 500.0);
        assert_eq!(left("checkpoints/step=1").await, Some(json!(2)), "from before the start");
        write("checkpoints/step=2/shard-0", started + 500.0);
        assert_eq!(left("checkpoints/step=2").await, None);
    }
}
