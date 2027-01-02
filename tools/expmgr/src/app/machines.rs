//! The machines of the hosts from the server's side: `host start` and `host stop` (the secrets deleted there first),
//! what their providers say of them (the Hosts page, the choice of `any-remote`), and the idle stop: the watchdog of a
//! host, run here for the machines that cannot end their own billing

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use super::hosts::placement_of;
use crate::executor::ssh_host::colab;
use crate::executor::ssh_host::machine::Machine;
use crate::executor::ssh_host::provided::{self, Provided};
use crate::executor::ssh_host::transport_for;
use crate::hosts::{Host, HostChange, Kind};
use crate::plugins::{Fields, Plugin, State, Status as MachineStatus};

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
    /// The hosts whose machine `host start` starts now: shown as such until it runs
    starting: Mutex<HashSet<String>>,
}

/// Marks a host in `Machines::stopping` or `starting` while it lives
struct UnderWay<'a>(&'a Mutex<HashSet<String>>, String);

impl Drop for UnderWay<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.1);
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
    /// None: it could not tell, or it starts or stops now
    running: Option<bool>,
    /// What a plugin said, with its details
    status: Option<MachineStatus>,
    /// Why an idle machine is not stopped
    note: Option<String>,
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
        // A second start waits for the first one and finds it done; the mark is the first one's
        let marked = self.machines.starting.lock().unwrap().insert(alias.to_string()).then(|| UnderWay(&self.machines.starting, alias.to_string()));
        let started = m.start().await?;
        self.machine_changed(alias, true);
        drop(marked);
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
            UnderWay(&self.machines.stopping, alias.to_string())
        };
        if m.state().await? == State::Running {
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
        *m = MachineSeen { running: Some(running), since: running.then(|| m.since.unwrap_or_else(now)), ..Default::default() };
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
        provided::forget(&crate::ssh::Target::new(&self.settings.state, alias));
        seen.asked_at = 0.0;
        self.machines.changes.fetch_add(1, Ordering::AcqRel);
    }

    /// Ask the providers at the next tick (a host was changed: its idle stop may be due)
    pub fn ask_machines_soon(&self) {
        self.machines.seen.lock().unwrap().asked_at = 0.0;
    }

    fn machine(&self, alias: &str) -> Result<Machine> {
        let h = self.db().host(alias)?.with_context(|| format!("no host named {alias}"))?;
        ensure!(h.kind != Kind::Colab || h.colab_session.is_some(), "host {alias} names no colab session: give it one (`expmgr host set {alias} --session NAME`)");
        Machine::of(&h, &self.settings).with_context(|| format!("host {alias} is an ssh host: start and stop are for hosts with a machine that expmgr can switch (`--kind colab`, `--provider`)"))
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
        let hosts: Vec<Host> = self.db().hosts()?.into_iter().filter(Machine::behind).collect();
        if hosts.is_empty() {
            // Asked again at the next tick: a host added meanwhile shows at once
            return Ok(());
        }
        let changes = self.machines.changes.load(Ordering::Acquire);
        let ((mut answers, usage), provided) = tokio::join!(self.ask_colab(&hosts), self.ask_plugins(&hosts));
        answers.extend(provided);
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
                m.note = before.get(&alias).and_then(|b| b.note.clone()).filter(|_| m.running == Some(true));
                seen.machines.insert(alias, m);
            }
        }
        for h in hosts.iter().filter(|h| h.costs.idle_shutdown_min.is_some()) {
            let Some(idle) = self.machine_idle_for(h, t)? else {
                self.note_machine(&h.alias, None);
                continue;
            };
            let user = match self.foreign_gpu_use(h).await {
                Ok(user) => user,
                // Off meanwhile, or its provider cannot tell: looked at again with its next answer
                Err(e) => {
                    tracing::debug!("host {}: no idle stop now: {e:#}", h.alias);
                    continue;
                }
            };
            self.note_machine(&h.alias, user.as_ref().map(|u| format!("idle, but not stopped: {u} uses its GPU")));
            if user.is_none() {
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
        let seen = hosts.iter().map(|h| (h.alias.clone(), MachineSeen { running: running(h), error: error.clone(), ..Default::default() }));
        (seen.collect(), usage.ok())
    }

    /// What the plugins say of their hosts' machines: one call per plugin, all at once
    async fn ask_plugins(&self, hosts: &[Host]) -> Vec<(String, MachineSeen)> {
        let mut by_plugin: HashMap<String, Vec<Provided>> = HashMap::new();
        for h in hosts {
            if let Some(Machine::Plugin(p)) = Machine::of(h, &self.settings) {
                by_plugin.entry(p.provider.clone()).or_default().push(p);
            }
        }
        let mut asked = tokio::task::JoinSet::new();
        for machines in by_plugin.into_values() {
            asked.spawn(async move { provided::ask_all(&machines).await });
        }
        let mut seen = vec![];
        while let Some(said) = asked.join_next().await {
            for (alias, status) in said.unwrap_or_default() {
                let m = match status {
                    Ok(s) => {
                        let running = match s.state {
                            State::Running => Some(true),
                            State::Stopped => Some(false),
                            State::Starting | State::Stopping | State::Unknown => None,
                        };
                        MachineSeen { running, status: Some(s), ..Default::default() }
                    }
                    Err(e) => MachineSeen { error: Some(format!("{e:#}")), ..Default::default() },
                };
                seen.push((alias, m));
            }
        }
        seen
    }

    fn note_machine(&self, alias: &str, note: Option<String>) {
        if let Some(m) = self.machines.seen.lock().unwrap().machines.get_mut(alias) {
            m.note = note;
        }
    }

    /// The program that computes on the GPU of a plugin's machine while no training of expmgr runs there (somebody uses
    /// the VM by hand). None if there is none, and also if the machine does not say: one that hangs would be billed
    /// without end. An error if it is not known to run: no connection is opened then
    async fn foreign_gpu_use(&self, h: &Host) -> Result<Option<String>> {
        let Some(m @ Machine::Plugin(_)) = Machine::of(h, &self.settings) else { return Ok(None) };
        m.guard().await?;
        let argv = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"].map(String::from);
        let said = transport_for(&h.alias, &self.settings).run(&argv, std::time::Duration::from_secs(60)).await;
        Ok(said.ok().filter(|o| o.ok).and_then(|o| gpu_user(&o.stdout)))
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
        Machine::behind(h).then(|| self.machine_seen(&h.alias).running)
    }

    /// What the API shows of a host's machine (null: a plain ssh host)
    pub(super) fn machine_view(&self, h: &Host) -> Value {
        let Some(machine) = Machine::of(h, &self.settings) else { return Value::Null };
        let m = self.machine_seen(&h.alias);
        let state = match (&m.status, m.running) {
            _ if self.machine_stopping(&h.alias) => "stopping",
            _ if self.machines.starting.lock().unwrap().contains(&h.alias) => "starting",
            (Some(s), _) => s.state.as_str(),
            (None, Some(true)) => "running",
            (None, Some(false)) => "stopped",
            (None, None) => "unknown",
        };
        json!({
            "state": state,
            "since": m.status.as_ref().and_then(|s| s.since).or(m.since),
            "details": m.status.map(|s| s.details),
            "disk": if machine.ephemeral() { "ephemeral" } else { "persistent" },
            "offline_stop": machine.ends_its_own_billing(),
            "note": m.note,
            "error": m.error,
        })
    }

    /// The fields a host of a plugin gets by a change, checked; None if the change names neither a plugin nor a field.
    /// Refused while the machine it has now may run: nothing here would stop it any more
    pub async fn provider_change(&self, alias: &str, change: &HostChange) -> Result<Option<(String, Fields)>> {
        if change.provider.is_none() && change.provider_fields.is_empty() {
            return Ok(None);
        }
        let Some(h) = self.db().host(alias)? else { return Ok(None) };
        let provider = change.provider.clone().or(h.provider.clone()).with_context(|| format!("host {alias} has no plugin: name it with `--provider`"))?;
        ensure!(h.kind == Kind::Ssh || h.provider.as_ref() == Some(&provider), "host {alias} has another provider: remove it (`expmgr host rm {alias}`) and add it anew");
        let mut fields = h.provider_fields.clone();
        for (name, value) in &change.provider_fields {
            match value.as_deref().filter(|v| !v.is_empty()) {
                Some(v) => fields.insert(name.clone(), v.to_string()),
                None => fields.remove(name),
            };
        }
        self.check_provider(&provider, &fields)?;
        if let Some(m) = Machine::of(&h, &self.settings).filter(|_| fields != h.provider_fields) {
            match m.state().await {
                Ok(State::Stopped) => {}
                Ok(now) => bail!("the {} is {}: stop it first (`expmgr host stop {alias}`), then change it", m.name(), now.as_str()),
                // The fields name no machine: this is how they are put right
                Err(e) if crate::plugins::code_of(&e) == Some(crate::plugins::Code::Config) => {}
                Err(e) => return Err(e.context(format!("whether the {} runs is not known, so it is not changed", m.name()))),
            }
        }
        Ok(Some((provider, fields)))
    }

    /// An error unless the plugin is installed and takes these fields
    pub fn check_provider(&self, provider: &str, fields: &Fields) -> Result<()> {
        Plugin::installed(&self.settings.state, provider, &self.settings.python)?.check_fields(fields)
    }

    /// The installed plugins, for the choice when a host is added
    pub fn plugins_view(&self) -> Vec<Value> {
        let all = Plugin::all(&self.settings.state, &self.settings.python).into_iter();
        all.map(|(name, p)| p.map_or_else(|e| json!({"name": name, "error": format!("{e:#}")}), |p| p.describe())).collect()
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

/// The first process in the `pid, name` lines of `nvidia-smi`. A driver that cannot list them prints a word in brackets
/// for the pid; one in place of the name only is a process all the same (`[Not Found]`: of a container)
fn gpu_user(said: &str) -> Option<String> {
    let (pid, name) = said.lines().filter_map(|l| l.split_once(',')).map(|(p, n)| (p.trim(), n.trim())).find(|(p, _)| p.parse::<u32>().is_ok())?;
    Some(if name.is_empty() || name.starts_with('[') { format!("process {pid}") } else { name.to_string() })
}

/// How long a machine has been idle at `t` if longer than `min` minutes: since it was seen running or the last training
/// on it ended, whichever is later; never while a training runs or waits for it
fn idle_beyond(since: f64, ended: impl Iterator<Item = f64>, used: bool, t: f64, min: Option<i64>) -> Option<f64> {
    let idle = t - ended.fold(since, f64::max);
    (!used && idle >= min? as f64 * 60.0).then_some(idle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Before the look at the GPU the machine is asked for again: on one that went off meanwhile no command runs, which
    /// could start it at some providers
    #[cfg(unix)]
    #[tokio::test]
    async fn the_gpu_of_a_machine_that_is_off_is_not_asked() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = Settings::new(dir.path()).unwrap();
        (s.caffeinate, s.hosts_local_root) = (false, Some(dir.path().into()));
        let plugin = crate::plugins::dir(&s.state).join("p");
        std::fs::create_dir_all(&plugin).unwrap();
        let says = |state: &str| {
            let toml = format!("name = \"p\"\nprotocol = 1\n[commands]\nstatus = [\"echo\", \"{state}\"]\nstart = [\"true\"]\nstop = [\"true\"]\n");
            std::fs::write(plugin.join("plugin.toml"), toml).unwrap();
        };
        let app = App::new(s).unwrap();
        app.db().add_host("vm", "/w", None, &Default::default()).unwrap();
        app.db().set_provider("vm", "p", &Fields::new()).unwrap();
        let vm = app.db().host("vm").unwrap().unwrap();
        let commands = dir.path().join(crate::ssh::LOCAL_COMMANDS);
        says("stopped");
        assert!(app.foreign_gpu_use(&vm).await.is_err() && !commands.exists());
        says("running");
        app.foreign_gpu_use(&vm).await.unwrap();
        assert!(std::fs::read_to_string(commands).unwrap().contains("nvidia-smi"));
    }

    /// A process counts by its pid: a driver that lists none must not hold the idle stop for ever
    #[test]
    fn who_uses_the_gpu() {
        assert_eq!(gpu_user("4242, python\n").as_deref(), Some("python"));
        assert_eq!(gpu_user("4242, [Not Found]\n").as_deref(), Some("process 4242"), "one of a container");
        for none in ["", "\n", "[N/A], [N/A]\n", "[Not Supported]\n", "No running processes found\n"] {
            assert_eq!(gpu_user(none), None, "{none:?}");
        }
    }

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
