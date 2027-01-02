//! The machines of the hosts from the server's side: `host start` and `host stop` (the secrets deleted there first),
//! what their providers say of them (the Hosts page, the choice of `any-remote`), and the idle stop: the watchdog of a
//! host, run here for the machines that cannot end their own billing

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use super::hosts::placement_of;
use crate::executor::ssh_host::colab;
use crate::executor::ssh_host::machine::Machine;
use crate::hosts::{Host, Kind};

/// How often the providers are asked while hosts with a machine exist (seconds)
const ASK_EVERY: f64 = 60.0;

#[derive(Default)]
pub(super) struct Machines {
    seen: Mutex<Seen>,
    asking: AtomicBool,
    /// Counts the starts and stops here: an answer asked for before one is stale
    changes: std::sync::atomic::AtomicU64,
    /// The hosts whose machine is being stopped: no training is placed there meanwhile
    stopping: Mutex<HashSet<String>>,
}

/// Marks a host as stopping while it lives
struct Stopping<'a>(&'a Machines, String);

impl Drop for Stopping<'_> {
    fn drop(&mut self) {
        self.0.stopping.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.1);
    }
}

#[derive(Default)]
struct Seen {
    asked_at: f64,
    /// By host; one that was not asked for yet has none
    machines: HashMap<String, MachineSeen>,
    /// The compute units of the Colab account
    colab_usage: Option<Value>,
}

/// What a provider said of a host's machine
#[derive(Clone, Debug, Default)]
struct MachineSeen {
    /// None: it could not tell
    running: Option<bool>,
    /// Since when it runs, as this server first saw it (or started it)
    since: Option<f64>,
    error: Option<String>,
}

impl App {
    /// Start a host's machine (billed): what happened
    pub async fn host_start(&self, alias: &str) -> Result<Value> {
        let m = self.machine(alias)?;
        if let Some(c) = m.colab() {
            self.check_entry(alias, &c.session).await?;
        }
        let started = m.start().await?;
        self.machine_changed(alias, true);
        self.refresh_host(alias, true)?;
        tracing::info!("host {alias}: {} {}", m.name(), if started { "started" } else { "already runs" });
        self.wake.notify_one();
        Ok(json!({"started": started, "session": m.colab().map(|c| &c.session)}))
    }

    /// Stop a host's machine, which ends its billing, after deleting the secrets there (the R2 credentials). Refused
    /// while trainings run on it; none is placed there until it ended (checked under the DB lock that `launch_queued`
    /// takes too)
    pub async fn host_stop(&self, alias: &str) -> Result<Value> {
        let m = self.machine(alias)?;
        let stopping = {
            let db = self.db();
            let busy: Vec<String> = db.list(true)?.into_iter().filter(|e| e.status.active() && e.executor == alias).map(|e| e.name).collect();
            if let Some(first) = busy.first() {
                bail!("host {alias} runs {}; stop them first (`expmgr stop {first}`), then the host", busy.join(", "));
            }
            ensure!(self.machines.stopping.lock().unwrap().insert(alias.to_string()), "host {alias} is being stopped already");
            Stopping(&self.machines, alias.to_string())
        };
        if m.running().await? {
            if let Err(e) = self.executors.get(alias)?.release().await {
                tracing::warn!("host {alias}: before the stop: {e:#}");
            }
        }
        let stopped = m.stop().await?;
        // The master to the stopped machine would pass for open a while: the next connection asks its provider first
        if let Ok(x) = self.executors.get(alias) {
            x.disconnect().await;
        }
        self.machine_changed(alias, false);
        // Only now may the scheduler look at the host again: it sees the machine off
        drop(stopping);
        self.wake.notify_one();
        Ok(json!({"stopped": stopped, "session": m.colab().map(|c| &c.session)}))
    }

    /// A start or stop here is seen at once (the Hosts page, the choice of `any-remote`), and the provider is asked at
    /// the next tick; an answer asked for before is dropped
    fn machine_changed(&self, alias: &str, running: bool) {
        let mut seen = self.machines.seen.lock().unwrap();
        let m = seen.machines.entry(alias.to_string()).or_default();
        *m = MachineSeen { running: Some(running), since: running.then(|| m.since.unwrap_or_else(now)), error: None };
        seen.asked_at = 0.0;
        self.machines.changes.fetch_add(1, Ordering::AcqRel);
    }

    /// Before a colab host gets another session: refused while the runtime of its old one runs, which nothing here would
    /// stop any more
    pub async fn session_may_change(&self, alias: &str, session: &str) -> Result<()> {
        let host = self.db().host(alias)?;
        let Some(old) = host.and_then(|h| Machine::of(&h, &self.settings)) else { return Ok(()) };
        if let Some(c) = old.colab().filter(|c| c.session != session) {
            ensure!(!c.running().await?, "the runtime of {alias} (session {}) is running and billed: stop it first (`expmgr host stop {alias}`), then change the session", c.session);
        }
        Ok(())
    }

    /// Refuses a session other than the one that the host's ssh entry names (read off the async threads)
    pub async fn check_entry(&self, alias: &str, session: &str) -> Result<()> {
        let (path, alias, session) = (self.settings.ssh_config.clone(), alias.to_string(), session.to_string());
        tokio::task::spawn_blocking(move || crate::ssh_config::check_session(&path, &alias, &session)).await?
    }

    /// A host was added, changed or removed: what was seen of its machine is forgotten (it may be another one), and its
    /// provider is asked at the next tick
    pub fn forget_machine(&self, alias: &str) {
        let mut seen = self.machines.seen.lock().unwrap();
        seen.machines.remove(alias);
        seen.asked_at = 0.0;
        self.machines.changes.fetch_add(1, Ordering::AcqRel);
    }

    /// Ask the providers at the next tick (a host was changed: its idle stop may be due)
    pub fn ask_machines_soon(&self) {
        self.machines.seen.lock().unwrap().asked_at = 0.0;
    }

    fn machine(&self, alias: &str) -> Result<Machine> {
        let h = self.db().host(alias)?.with_context(|| format!("no host named {alias}"))?;
        ensure!(h.kind != crate::hosts::Kind::Colab || h.colab_session.is_some(), "host {alias} names no colab session: give it one (`expmgr host set {alias} --session NAME`)");
        Machine::of(&h, &self.settings).with_context(|| format!("host {alias} is an ssh host: start and stop are for colab hosts"))
    }

    /// Ask the providers at most every `ASK_EVERY`, beside the tick, and stop idle machines
    pub(super) fn machines_tick(self: &Arc<Self>) {
        if now() - self.machines.seen.lock().unwrap().asked_at < ASK_EVERY || self.machines.asking.swap(true, Ordering::AcqRel) {
            return;
        }
        let app = self.clone();
        tokio::spawn(async move {
            if let Err(e) = app.ask_machines().await {
                tracing::warn!("the hosts' machines: {e:#}");
            }
            app.machines.asking.store(false, Ordering::Release);
        });
    }

    async fn ask_machines(&self) -> Result<()> {
        let hosts: Vec<Host> = self.db().hosts()?.into_iter().filter(|h| Machine::of(h, &self.settings).is_some()).collect();
        if hosts.is_empty() {
            // Asked again at the next tick: a host added meanwhile shows at once
            return Ok(());
        }
        let changes = self.machines.changes.load(Ordering::Acquire);
        let (answers, usage) = self.ask_colab(&hosts).await;
        let t = now();
        {
            let mut seen = self.machines.seen.lock().unwrap();
            if self.machines.changes.load(Ordering::Acquire) != changes {
                // A start or stop meanwhile: asked again at the next tick
                return Ok(());
            }
            seen.asked_at = t;
            seen.colab_usage = usage;
            let before = std::mem::take(&mut seen.machines);
            for (alias, mut m) in answers {
                let since = before.get(&alias).and_then(|b| b.since);
                m.since = match m.running {
                    Some(true) => since.or(Some(t)),
                    Some(false) => None,
                    // Not known now: it goes on if it turns out to run still
                    None => since,
                };
                seen.machines.insert(alias, m);
            }
        }
        for h in hosts.iter().filter(|h| h.costs.idle_shutdown_min.is_some()) {
            if let Some(idle) = self.machine_idle_for(h, t)? {
                tracing::warn!("host {}: idle for {:.0} min, stopping its machine (idle_shutdown_min)", h.alias, idle / 60.0);
                if let Err(e) = self.host_stop(&h.alias).await {
                    tracing::error!("host {}: idle stop: {e:#}", h.alias);
                }
            }
        }
        Ok(())
    }

    /// What the Colab CLI says of the colab hosts' sessions (one call for all of them) and of the account's units
    async fn ask_colab(&self, hosts: &[Host]) -> (Vec<(String, MachineSeen)>, Option<Value>) {
        let hosts: Vec<&Host> = hosts.iter().filter(|h| h.kind == Kind::Colab).collect();
        if hosts.is_empty() {
            return (vec![], None);
        }
        let cli = &self.settings.colab_cli;
        let (sessions, usage) = (colab::sessions(cli).await, colab::usage(cli).await);
        let error = sessions.as_ref().err().or(usage.as_ref().err()).map(|e| format!("{e:#}"));
        let running = |h: &Host| sessions.as_ref().ok().map(|names| h.colab_session.as_ref().is_some_and(|s| names.contains(s)));
        let seen = hosts.iter().map(|h| (h.alias.clone(), MachineSeen { running: running(h), since: None, error: error.clone() }));
        (seen.collect(), usage.ok())
    }

    /// How long a host's running machine has been idle, if longer than its `idle_shutdown_min`: nothing runs or waits
    /// for it since the end of its last training (or since it was seen running)
    fn machine_idle_for(&self, h: &Host, t: f64) -> Result<Option<f64>> {
        let seen = self.machine_seen(&h.alias);
        let Some(since) = seen.since.filter(|_| seen.running == Some(true)) else { return Ok(None) };
        let experiments = self.db().list(true)?;
        let runs = |e: &Experiment| e.status.active() && e.executor == h.alias;
        let waits = |e: &Experiment| e.status == Status::Queued && placement_of(e) == h.alias;
        let used = experiments.iter().any(|e| runs(e) || waits(e));
        let ended = experiments.iter().filter(|e| e.executor == h.alias).filter_map(|e| e.ended);
        Ok(idle_beyond(since, ended, used, t, h.costs.idle_shutdown_min))
    }

    /// Whether the host's machine is being stopped (`host_stop`)
    pub(super) fn machine_stopping(&self, alias: &str) -> bool {
        self.machines.stopping.lock().unwrap().contains(alias)
    }

    fn machine_seen(&self, alias: &str) -> MachineSeen {
        self.machines.seen.lock().unwrap().machines.get(alias).cloned().unwrap_or_default()
    }

    /// Whether the host's machine runs, as its provider said last. The outer None: it has none (a plain ssh host); the
    /// inner: that is not known
    pub(super) fn machine_runs(&self, h: &Host) -> Option<Option<bool>> {
        Machine::of(h, &self.settings).map(|_| self.machine_seen(&h.alias).running)
    }

    /// What the Hosts page shows of a colab host: whether its session runs, the account's units
    pub(super) fn colab_view(&self, h: &Host) -> Value {
        let m = self.machine_seen(&h.alias);
        let seen = self.machines.seen.lock().unwrap();
        json!({
            "session_running": m.running,
            "running_since": m.since,
            "usage": seen.colab_usage,
            "asked_at": (seen.asked_at > 0.0).then_some(seen.asked_at),
            "error": m.error,
        })
    }
}

/// How long a machine has been idle at `t` if longer than `min` minutes: since it was seen running or the last training
/// on it ended, whichever is later; never while a training runs or waits for it
fn idle_beyond(since: f64, ended: impl Iterator<Item = f64>, used: bool, t: f64, min: Option<i64>) -> Option<f64> {
    let idle = t - ended.fold(since, f64::max);
    (!used && idle >= min? as f64 * 60.0).then_some(idle)
}

#[cfg(test)]
mod tests {
    use super::idle_beyond;

    #[test]
    fn a_runtime_is_idle_after_its_last_training_or_its_start() {
        let t = 10_000.0;
        assert_eq!(idle_beyond(t - 700.0, [].into_iter(), false, t, Some(10)), Some(700.0), "started, never used");
        assert_eq!(idle_beyond(t - 7000.0, [t - 300.0].into_iter(), false, t, Some(10)), None, "a training ended 5 min ago");
        assert_eq!(idle_beyond(t - 7000.0, [t - 900.0, t - 5000.0].into_iter(), false, t, Some(10)), Some(900.0));
        assert_eq!(idle_beyond(t - 7000.0, [].into_iter(), true, t, Some(10)), None, "a training runs or is queued");
        assert_eq!(idle_beyond(t - 7000.0, [].into_iter(), false, t, None), None, "no idle stop set");
    }
}
