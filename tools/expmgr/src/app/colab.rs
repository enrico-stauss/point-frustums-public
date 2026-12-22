//! Colab hosts from the server's side: `host start` and `host stop` of a host's runtime (the secrets deleted there
//! first), what the Colab CLI says of the sessions and the account's compute units (the Hosts page), and the idle
//! stop of a runtime: P8's watchdog, run here, since a runtime cannot end its own billing

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use super::hosts::placement_of;
use crate::executor::ssh_host::{colab, colab_of};
use crate::hosts::{Host, Kind};

/// How often the CLI is asked for the sessions and the units while colab hosts exist (seconds)
const ASK_EVERY: f64 = 60.0;

#[derive(Default)]
pub(super) struct ColabView {
    seen: Mutex<Seen>,
    asking: AtomicBool,
    /// Counts the starts and stops here: an answer of the CLI asked before one is stale
    changes: std::sync::atomic::AtomicU64,
    /// The hosts whose runtime is being stopped: no training is placed there meanwhile
    stopping: Mutex<HashSet<String>>,
}

/// Marks a host as stopping while it lives
struct Stopping<'a>(&'a ColabView, String);

impl Drop for Stopping<'_> {
    fn drop(&mut self) {
        self.0.stopping.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.1);
    }
}

#[derive(Default)]
struct Seen {
    asked_at: f64,
    sessions: Option<Vec<String>>,
    usage: Option<Value>,
    error: Option<String>,
    /// Since when each colab host's session runs, as this server first saw it (or started it)
    running_since: HashMap<String, f64>,
}

impl App {
    /// Start a colab host's runtime (`colab new`, billed): what happened
    pub async fn host_start(&self, alias: &str) -> Result<Value> {
        let (_, c) = self.colab_host(alias)?;
        self.check_entry(alias, &c.session).await?;
        let started = c.start().await?;
        self.session_changed(alias, &c.session, true);
        self.refresh_host(alias, true)?;
        tracing::info!("host {alias}: session {} {}", c.session, if started { "started" } else { "already runs" });
        self.wake.notify_one();
        Ok(json!({"started": started, "session": c.session}))
    }

    /// Stop a colab host's runtime (`colab stop`), which ends its billing, after deleting the secrets there (the R2
    /// credentials). Refused while trainings run on it; none is placed there until it ended (checked under the DB lock
    /// that `launch_queued` takes too)
    pub async fn host_stop(&self, alias: &str) -> Result<Value> {
        let (_, c) = self.colab_host(alias)?;
        let stopping = {
            let db = self.db();
            let busy: Vec<String> = db.list(true)?.into_iter().filter(|e| e.status.active() && e.executor == alias).map(|e| e.name).collect();
            if let Some(first) = busy.first() {
                bail!("host {alias} runs {}; stop them first (`expmgr stop {first}`), then the host", busy.join(", "));
            }
            ensure!(self.colab.stopping.lock().unwrap().insert(alias.to_string()), "host {alias} is being stopped already");
            Stopping(&self.colab, alias.to_string())
        };
        if c.running().await? {
            if let Err(e) = self.executors.get(alias)?.release().await {
                tracing::warn!("host {alias}: before the stop: {e:#}");
            }
        }
        let stopped = c.stop().await?;
        // The master to the stopped runtime would pass for open a while: the next connection asks the CLI first
        if let Ok(x) = self.executors.get(alias) {
            x.disconnect().await;
        }
        self.session_changed(alias, &c.session, false);
        // Only now may the scheduler look at the host again: it sees the runtime off
        drop(stopping);
        self.wake.notify_one();
        Ok(json!({"stopped": stopped, "session": c.session}))
    }

    /// A start or stop here is seen at once (the Hosts page, the choice of `any-remote`), and the CLI is asked at the
    /// next tick; an answer asked before is dropped
    fn session_changed(&self, alias: &str, session: &str, running: bool) {
        let mut seen = self.colab.seen.lock().unwrap();
        if let Some(names) = seen.sessions.as_mut() {
            names.retain(|n| n != session);
            if running {
                names.push(session.to_string());
            }
        }
        if running {
            seen.running_since.entry(alias.to_string()).or_insert_with(now);
        } else {
            seen.running_since.remove(alias);
        }
        seen.asked_at = 0.0;
        self.colab.changes.fetch_add(1, Ordering::AcqRel);
    }

    /// Before a colab host gets another session: refused while the runtime of its old one runs, which nothing here would
    /// stop any more
    pub async fn session_may_change(&self, alias: &str, session: &str) -> Result<()> {
        let host = self.db().host(alias)?;
        let old = host.and_then(|h| colab_of(&h, &self.settings)).filter(|c| c.session != session);
        if let Some(c) = old {
            ensure!(!c.running().await?, "the runtime of {alias} (session {}) is running and billed: stop it first (`expmgr host stop {alias}`), then change the session", c.session);
        }
        Ok(())
    }

    /// Refuses a session other than the one that the host's ssh entry names (read off the async threads)
    pub async fn check_entry(&self, alias: &str, session: &str) -> Result<()> {
        let (path, alias, session) = (self.settings.ssh_config.clone(), alias.to_string(), session.to_string());
        tokio::task::spawn_blocking(move || crate::ssh_config::check_session(&path, &alias, &session)).await?
    }

    /// Ask the CLI at the next tick (a host was added or changed: whether its session runs shows soon)
    pub fn ask_colab_soon(&self) {
        self.colab.seen.lock().unwrap().asked_at = 0.0;
    }

    fn colab_host(&self, alias: &str) -> Result<(Host, colab::Colab)> {
        let h = self.db().host(alias)?.with_context(|| format!("no host named {alias}"))?;
        ensure!(h.kind == Kind::Colab, "host {alias} is an ssh host: start and stop are for colab hosts");
        let c = colab_of(&h, &self.settings).with_context(|| format!("host {alias} names no colab session (`host set --session`)"))?;
        Ok((h, c))
    }

    /// Ask the CLI about the colab hosts at most every `ASK_EVERY`, beside the tick, and stop idle runtimes
    pub(super) fn colab_tick(self: &Arc<Self>) {
        if now() - self.colab.seen.lock().unwrap().asked_at < ASK_EVERY || self.colab.asking.swap(true, Ordering::AcqRel) {
            return;
        }
        let app = self.clone();
        tokio::spawn(async move {
            if let Err(e) = app.ask_colab().await {
                tracing::warn!("colab hosts: {e:#}");
            }
            app.colab.asking.store(false, Ordering::Release);
        });
    }

    async fn ask_colab(&self) -> Result<()> {
        let hosts: Vec<Host> = self.db().hosts()?.into_iter().filter(|h| h.kind == Kind::Colab).collect();
        if hosts.is_empty() {
            // Asked again at the next tick: a colab host added meanwhile shows at once
            return Ok(());
        }
        let cli = &self.settings.colab_cli;
        let changes = self.colab.changes.load(Ordering::Acquire);
        let (sessions, usage) = (colab::sessions(cli).await, colab::usage(cli).await);
        let t = now();
        {
            let mut seen = self.colab.seen.lock().unwrap();
            if self.colab.changes.load(Ordering::Acquire) != changes {
                // A start or stop meanwhile: asked again at the next tick
                return Ok(());
            }
            seen.asked_at = t;
            seen.error = sessions.as_ref().err().or(usage.as_ref().err()).map(|e| format!("{e:#}"));
            seen.usage = usage.ok();
            if let Ok(names) = &sessions {
                let running: Vec<&Host> = hosts.iter().filter(|h| h.colab_session.as_ref().is_some_and(|s| names.contains(s))).collect();
                seen.running_since.retain(|alias, _| running.iter().any(|h| &h.alias == alias));
                for h in running {
                    seen.running_since.entry(h.alias.clone()).or_insert(t);
                }
            }
            seen.sessions = sessions.ok();
        }
        for h in hosts.iter().filter(|h| h.costs.idle_shutdown_min.is_some()) {
            if let Some(idle) = self.colab_idle_for(h, t)? {
                tracing::warn!("host {}: idle for {:.0} min, stopping its runtime (idle_shutdown_min)", h.alias, idle / 60.0);
                if let Err(e) = self.host_stop(&h.alias).await {
                    tracing::error!("host {}: idle stop: {e:#}", h.alias);
                }
            }
        }
        Ok(())
    }

    /// How long a colab host's running session has been idle, if longer than its `idle_shutdown_min`: nothing runs or
    /// waits for it since the end of its last training (or since its session was seen running)
    fn colab_idle_for(&self, h: &Host, t: f64) -> Result<Option<f64>> {
        let Some(since) = self.colab.seen.lock().unwrap().running_since.get(&h.alias).copied() else { return Ok(None) };
        let experiments = self.db().list(true)?;
        let runs = |e: &Experiment| e.status.active() && e.executor == h.alias;
        let waits = |e: &Experiment| e.status == Status::Queued && placement_of(e) == h.alias;
        let used = experiments.iter().any(|e| runs(e) || waits(e));
        let ended = experiments.iter().filter(|e| e.executor == h.alias).filter_map(|e| e.ended);
        Ok(idle_beyond(since, ended, used, t, h.costs.idle_shutdown_min))
    }

    /// Whether the host's runtime is being stopped (`host_stop`)
    pub(super) fn colab_stopping(&self, alias: &str) -> bool {
        self.colab.stopping.lock().unwrap().contains(alias)
    }

    /// What the Hosts page shows of a colab host: whether its session runs, the account's units
    pub(super) fn colab_view(&self, h: &Host) -> Value {
        let seen = self.colab.seen.lock().unwrap();
        let running = seen.sessions.as_ref().map(|names| h.colab_session.as_ref().is_some_and(|s| names.contains(s)));
        json!({
            "session_running": running,
            "running_since": seen.running_since.get(&h.alias),
            "usage": seen.usage,
            "asked_at": (seen.asked_at > 0.0).then_some(seen.asked_at),
            "error": seen.error,
        })
    }
}

/// How long a runtime has been idle at `t` if longer than `min` minutes: since it was seen running or the last training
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
