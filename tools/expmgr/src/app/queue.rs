//! The scheduler: the queue, its hold, and the tick that launches queued experiments where their placement has a free
//! slot (one per executor: local 1, a host its `slots`)

use super::*;
use super::fair::Turns;
use super::hosts::{ANY_REMOTE, placement_of};

/// The free slots of each executor, and the hosts `any-remote` takes, in the order it tries them
pub(super) struct Slots {
    pub(super) free: HashMap<String, i64>,
    pub(super) remote: Vec<String>,
}

/// Start the queued experiments the free slots allow, each where its placement has a free slot, in the order of `turns`
/// (with one user the queue order). FIFO within a placement (a later experiment never passes the first one of its
/// placement that waits); a busy host holds back only the experiments placed on it. The first one that waits for a job,
/// if one does
pub(super) fn walk(
    mut queued: Vec<Experiment>,
    mut turns: Turns,
    mut slots: Slots,
    mut blocked: impl FnMut(&str) -> bool,
    gate: impl Fn(&Experiment) -> Option<String>,
    mut launch: impl FnMut(&Experiment, &str) -> Result<bool>,
) -> Result<Option<(String, String)>> {
    let (mut waits, mut waiting) = (HashSet::new(), None);
    while let Some(e) = turns.next(&mut queued) {
        let placement = placement_of(&e).to_string();
        if waits.contains(&placement) {
            continue;
        }
        let candidates = if placement == ANY_REMOTE { slots.remote.clone() } else { vec![placement.clone()] };
        let free: Vec<String> = candidates.into_iter().filter(|id| slots.free.get(id).is_some_and(|n| *n > 0)).collect();
        if free.is_empty() {
            waits.insert(placement);
            continue;
        }
        // Experiments marked to ignore outside trainings (a small CPU debug run next to a GPU training) pass the
        // others of their placement while one runs
        let ignores = e.options.get("ignore_external").and_then(Value::as_bool) == Some(true);
        let Some(target) = free.into_iter().find(|id| ignores || !blocked(id)) else { continue };
        // It waits while a job writes what it reads, and so do the others placed where it is (FIFO there). An
        // any-remote one behind it may still take that host's free slot: work-conserving, intended
        if let Some(reason) = gate(&e) {
            waiting.get_or_insert((e.name.clone(), reason));
            waits.insert(placement);
            continue;
        }
        if launch(&e, &target)? {
            *slots.free.entry(target).or_default() -= 1;
            turns.started(&e);
        }
    }
    Ok(waiting)
}

impl App {
    pub async fn scheduler(self: Arc<Self>) {
        // Detached jobs: adopted from a previous server process, and started as their slots free up
        tokio::spawn(self.clone().job_runner());
        // Before anything else can use their experiments
        if let Err(e) = self.resume_group_deletions() {
            tracing::error!("recover: group deletions: {e:#}");
        }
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
        let (preparing, started): (Vec<_>, Vec<_>) = active.into_iter().partition(|e| e.status == Status::Preparing);
        self.stop_abandoned(&preparing);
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
        self.colab_tick();
        // The queue hold stops every placement; else each starts what its free slots allow
        let held = self.db().state(QUEUE_HOLD)?.is_some();
        let waiting = if held { None } else { self.start_queued()? };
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

    /// Start what the free slots allow (`walk`)
    fn start_queued(self: &Arc<Self>) -> Result<Option<(String, String)>> {
        let active: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
        let slots = self.slots(&active)?;
        // A training outside expmgr blocks the machine it runs on (asked once per tick, and only if needed)
        let mut outside: HashMap<String, bool> = HashMap::new();
        let blocked = |id: &str| {
            *outside.entry(id.to_string()).or_insert_with(|| self.settings.block_on_external && !self.external_on(id, &active).is_empty())
        };
        let (queued, turns) = {
            let db = self.db();
            let queued = db.with_status(Status::Queued)?;
            let turns = Turns::of(self.settings.queue_policy, &db, &active, &queued)?;
            (queued, turns)
        };
        walk(queued, turns, slots, blocked, |e| self.queue_gate(e), |e, target| self.launch_queued(&e.name, target))
    }

    /// One slot per executor; a host has its `slots` while it is enabled, answers and is not being stopped, else none.
    /// A colab host is a choice of `any-remote` only while its session runs (an explicit placement waits for it). The
    /// active trainings take theirs
    fn slots(&self, active: &[Experiment]) -> Result<Slots> {
        let mut free: HashMap<String, i64> = self.executors.all().iter().map(|x| (x.id().to_string(), 1)).collect();
        let mut remote = vec![];
        let hosts = self.db().hosts()?;
        for h in hosts {
            let Some(n) = free.get_mut(&h.alias) else { continue };
            let takes = h.enabled && self.host_unreachable_since(&h).is_none() && !self.colab_stopping(&h.alias);
            *n = if takes { h.slots } else { 0 };
            let off = h.kind == crate::hosts::Kind::Colab && self.colab_view(&h)["session_running"] != true;
            if takes && !off {
                remote.push(h.alias);
            }
        }
        for e in active {
            *free.entry(e.executor.clone()).or_default() -= 1;
        }
        Ok(Slots { free, remote })
    }

    /// Launch a queued experiment on `target` (in the background); false if it is no longer queued or busy
    fn launch_queued(self: &Arc<Self>, name: &str, target: &str) -> Result<bool> {
        // Mark busy before writing `preparing` so write_config, rebase and delete cannot race with launch
        let Ok(busy) = self.mark_busy_for_task(name) else { return Ok(false) };
        {
            let db = self.db();
            let Some(e) = db.get(name)?.filter(|e| e.status == Status::Queued) else { return Ok(false) };
            if self.colab_stopping(target) {
                return Ok(false);
            }
            self.forget_build_log(&e);
            // Where it runs, with the status: a restart finds a preparation with its executor
            let mut fields = vec![("status", s("preparing")), ("error", null()), ("executor", s(target))];
            // ... and with what it starts by: the run keeps this adapter for good, a resume goes on with it
            if !super::recovery::resumes(&e.options) {
                fields.push(("adapter", s(serde_json::to_string(&self.manifest().adapter)?)));
            }
            db.update(name, &fields)?;
        }
        let (app, name) = (self.clone(), name.to_string());
        tokio::spawn(async move {
            let _busy = busy;
            if let Err(e) = app.clone().launch(&name).await {
                tracing::error!("launch {name}: {e:#}");
                if let Err(err) = app.launch_failed(&name, &e) {
                    tracing::error!("{name}: recording its failed launch: {err:#}");
                }
            }
        });
        Ok(true)
    }

    /// A launch that failed: with its error, and without its pending resume or recovery (a later resume by hand must not
    /// start a billed machine; it chooses its checkpoint anew). One that was asked to stop meanwhile is stopped
    fn launch_failed(&self, name: &str, error: &anyhow::Error) -> Result<()> {
        if self.stop_before_spawn(name)? {
            return Ok(());
        }
        let db = self.db();
        let e = db.must_get(name)?;
        self.note_failure(&e, error);
        let mut options = e.options;
        super::recovery::drop_pending_resume(&mut options, false);
        let fields = [("status", s("failed")), ("error", s(format!("{error:#}"))), ("ended", f(now())), ("options", options.to_string().into())];
        db.update(name, &fields)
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
        self.executors.all().into_iter().flat_map(|x| self.external_on(x.id(), &active)).collect()
    }

    /// Training processes on one executor's machines that none of the `active` trainings is
    pub fn external_on(&self, id: &str, active: &[Experiment]) -> Vec<procs::TrainingProcess> {
        let Ok(x) = self.executors.get(id) else { return vec![] };
        let ours: Vec<Handle> = active.iter().filter(|e| e.executor == id).filter_map(Handle::of).collect();
        x.external_processes(&ours, &self.manifest())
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
                    Ok(e) if e.status == Status::Interrupted => match self.resume(name, None, &Actor::SERVER).await {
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
