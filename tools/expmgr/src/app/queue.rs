//! The scheduler: the queue, its hold, and the tick that launches the next queued experiment

use super::*;

impl App {
    pub async fn scheduler(self: Arc<Self>) {
        // Detached jobs: adopted from a previous server process, and started as their slots free up
        tokio::spawn(self.clone().job_runner());
        if let Err(e) = self.recover().await {
            tracing::error!("recover: {e:#}");
        }
        if let Err(e) = self.resume_pulls() {
            tracing::error!("recover: pulls: {e:#}");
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

    pub async fn tick(self: &Arc<Self>) -> Result<()> {
        // Every started training, whether this server or an earlier one launched it: finalize when gone. One failing
        // experiment does not stop the others from being polled
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        let started = active.into_iter().filter(|e| e.status != Status::Preparing).collect();
        for (e, state) in self.poll_all(started).await {
            match state {
                // Finalize waits for the pull of its last and best checkpoints
                RunState::Gone { exit } if !self.pulling_at_end(&e).await => {
                    if let Err(err) = self.finalize(&e.name, exit) {
                        tracing::error!("finalize {}: {err:#}", e.name);
                    }
                }
                _ if e.status == Status::Stopping => self.escalate_stop(&e).await,
                _ => {}
            }
        }
        let active = self.db().list(true)?.into_iter().any(|e| e.status.active());
        let held = self.db().state(QUEUE_HOLD)?.is_some();
        let mut waiting = None;
        if !active && !held {
            // Trainings outside of expmgr block the queue, except for experiments marked to ignore
            // them (e.g. a small CPU debug run next to a GPU training)
            let blocked = self.settings.block_on_external && !self.external_processes().is_empty();
            let ignores = |e: &Experiment| e.options.get("ignore_external").and_then(Value::as_bool) == Some(true);
            let next = self.db().with_status(Status::Queued)?.into_iter().find(|e| !blocked || ignores(e));
            // The head waits while a job writes what it reads
            let gate = next.as_ref().and_then(|e| Some((e.name.clone(), self.queue_gate(e)?)));
            if gate.is_some() {
                waiting = gate;
            } else {
                if let Some(next) = next {
                    // Mark busy before writing `preparing` so write_config, rebase and delete cannot race with launch
                    if let Ok(busy) = self.mark_busy_for_task(&next.name) {
                        let still_queued = {
                            let db = self.db();
                            if db.get(&next.name)?.is_some_and(|e| e.status == Status::Queued) {
                                db.update(&next.name, &[("status", s("preparing")), ("error", null())])?;
                                true
                            } else {
                                false
                            }
                        };
                        if still_queued {
                            let app = self.clone();
                            tokio::spawn(async move {
                                let _busy = busy;
                                if let Err(e) = app.clone().launch(&next.name).await {
                                    tracing::error!("launch {}: {e:#}", next.name);
                                    let _ = app.db().update(
                                        &next.name,
                                        &[("status", s("failed")), ("error", s(format!("{e:#}"))), ("ended", f(now()))],
                                    );
                                }
                            });
                        }
                    }
                }
            }
        }
        *self.queue_waiting.lock().unwrap() = waiting;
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

    /// Poll (and sync) the started trainings at once, so that a slow host delays only its own runs, and list the
    /// checkpoints of the live ones and of those that just ended (their last files are synced) for the API's reads. Acting on the states (finalize, stop) stays in order, with
    /// the caller. A run whose poll panics is left out and polled again on the next tick
    async fn poll_all(self: &Arc<Self>, runs: Vec<Experiment>) -> Vec<(Experiment, RunState)> {
        let mut polls = tokio::task::JoinSet::new();
        for e in runs {
            let app = self.clone();
            polls.spawn(async move {
                let state = app.poll(&e).await;
                if matches!(state, RunState::Alive | RunState::Gone { .. }) {
                    match app.checkpoints(&e).await {
                        Ok(listed) if state == RunState::Alive => app.pull_new(&e, &listed).await,
                        Ok(_) => {}
                        Err(err) => tracing::warn!("{}: checkpoints: {err:#}", e.name),
                    }
                }
                (e, state)
            });
        }
        let mut out = vec![];
        while let Some(polled) = polls.join_next().await {
            match polled {
                Ok(p) => out.push(p),
                Err(err) => tracing::error!("scheduler: a poll failed: {err}"),
            }
        }
        out
    }

    /// The queue head and why it waits for a job, if it does
    pub fn queue_waiting(&self) -> Option<(String, String)> {
        self.queue_waiting.lock().unwrap().clone()
    }

    /// Training processes that this server did not start, as each executor sees them on its machines
    pub fn external_processes(&self) -> Vec<procs::TrainingProcess> {
        let active: Vec<Experiment> = self.db().list(true).unwrap_or_default().into_iter().filter(|e| e.status.active()).collect();
        let m = self.manifest();
        self.executors
            .all()
            .into_iter()
            .flat_map(|x| {
                let ours: Vec<Handle> = active.iter().filter(|e| e.executor == x.id()).filter_map(Handle::of).collect();
                x.external_processes(&ours, &m)
            })
            .collect()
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
    pub async fn release_queue(&self, resume: bool) -> Result<Value> {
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
                    Ok(e) if e.status == Status::Interrupted => match self.resume(name, None).await {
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
}
