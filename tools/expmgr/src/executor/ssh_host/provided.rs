//! The machine of a host whose provider is a plugin (`plugins.rs`): its state with a short memory, start and stop waited
//! for until the provider says it is so, and its address handed to ssh.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

use crate::plugins::{Code, Fields, Plugin, PluginError, State, Status, code_of};
use crate::ssh::Target;

/// How long an answer is reused for waiting and the views
const LATELY: Duration = Duration::from_secs(15);
/// How long a machine may take to run, or to stop, after the provider took the request
pub const SETTLES_IN: Duration = Duration::from_secs(600);
/// How long after a start it may still be said to be stopped: then the start did nothing, or was taken back
pub const GIVES_UP_IN: Duration = Duration::from_secs(30);

#[derive(Default)]
struct Memory {
    last: HashMap<Target, (Instant, Status)>,
    /// Raised by each start, stop and change of a host: an answer asked for before one is dropped, with its address
    changes: HashMap<Target, u64>,
    /// Raised by each answer that a machine does not run: the same number twice is the same start, also where the plugin
    /// gives no `since` and the address stays
    off: HashMap<Target, u64>,
    /// One start or stop of a machine at a time
    changing: HashMap<Target, Arc<tokio::sync::Mutex<()>>>,
}

static MEMORY: LazyLock<Mutex<Memory>> = LazyLock::new(Default::default);

#[derive(Clone, Debug)]
pub struct Provided {
    pub provider: String,
    fields: Fields,
    python: PathBuf,
    /// The host
    at: Target,
}

impl Provided {
    pub fn new(s: &crate::settings::Settings, alias: &str, provider: &str, fields: &Fields) -> Self {
        Self { provider: provider.into(), fields: fields.clone(), python: s.python.clone(), at: Target::new(&s.state, alias) }
    }

    pub fn alias(&self) -> &str {
        &self.at.alias
    }

    /// The plugin as it is installed now, read from its file: one installed or updated later counts at once. An error
    /// says nothing of the machine, never that it is off
    pub fn plugin(&self) -> Result<Plugin> {
        Plugin::installed(&self.at.state, &self.provider, &self.python)
    }

    /// `plugin`, off the async threads
    async fn load(&self) -> Result<Plugin> {
        let m = self.clone();
        tokio::task::spawn_blocking(move || m.plugin()).await?
    }

    /// Its state, asked now. Where it runs, ssh takes the address it has now
    pub async fn status(&self) -> Result<Status> {
        let asked = changes(&self.at);
        let said = self.load().await?.status(&[(self.alias().to_string(), self.fields.clone())]).await?;
        let status = said.into_iter().next().context("no answer")?.1?;
        remember(&self.at, asked, &status).await;
        Ok(status)
    }

    /// Its state by an answer at most `LATELY` old
    pub async fn lately(&self) -> Result<Status> {
        let known = memory().last.get(&self.at).filter(|(at, _)| at.elapsed() < LATELY).map(|(_, s)| s.clone());
        match known {
            Some(status) => Ok(status),
            None => self.status().await,
        }
    }

    /// How often it was seen not to run: another number, another start
    pub fn times_off(&self) -> u64 {
        memory().off.get(&self.at).copied().unwrap_or_default()
    }

    /// Start it and wait until it runs; whether it was off. The start goes on if the caller gives up
    pub async fn start(&self) -> Result<bool> {
        self.change(State::Running).await
    }

    /// Stop it and wait until it is off; whether it ran
    pub async fn stop(&self) -> Result<bool> {
        self.change(State::Stopped).await
    }

    async fn change(&self, to: State) -> Result<bool> {
        let lock = memory().changing.entry(self.at.clone()).or_default().clone();
        let held = lock.lock_owned().await;
        let m = self.clone();
        tokio::spawn(async move {
            let _held = held;
            let before = m.status().await?.state;
            let (plugin, id) = (m.load().await?, m.alias());
            match (before, to) {
                (now, wanted) if now == wanted => return Ok(false),
                // On its way there already
                (State::Starting, State::Running) | (State::Stopping, State::Stopped) => {}
                (State::Stopped, State::Running) => {
                    m.forget();
                    plugin.start(id, &m.fields).await?;
                }
                (State::Running | State::Starting, State::Stopped) => {
                    m.forget();
                    plugin.stop(id, &m.fields).await?;
                }
                (now, _) => return Err(busy(format!("{id} is {} now: try again in a moment", now.as_str()))),
            }
            m.settles(to).await?;
            Ok(true)
        })
        .await?
    }

    /// Wait until the provider says it is `to`
    async fn settles(&self, to: State) -> Result<()> {
        let (from, mut pause) = (Instant::now(), Duration::from_millis(200));
        loop {
            self.forget();
            let said = self.status().await;
            let now = match &said {
                Ok(s) if s.state == to => return Ok(()),
                // Seen to go the other way: the provider gave up, or took it back at once (a Spot VM)
                Ok(s) if to == State::Running && s.state == State::Stopped && from.elapsed() > GIVES_UP_IN => {
                    bail!("{} went off again while it started", self.alias())
                }
                Ok(s) => s.state.as_str().to_string(),
                // Asking again changes nothing until the user did something (signed in, put the fields right)
                Err(e) if code_of(e).is_some_and(Code::needs_the_user) => {
                    let what = if to == State::Running { "start" } else { "stop" };
                    return said.map(|_| ()).with_context(|| format!("the {what} of {} was asked for, but whether it is {} is not known", self.alias(), to.as_str()));
                }
                Err(e) => format!("not known ({e:#})"),
            };
            if from.elapsed() > SETTLES_IN {
                return Err(busy(format!("{} is not {} after {} min; its state is {now}", self.alias(), to.as_str(), SETTLES_IN.as_secs() / 60)));
            }
            tokio::time::sleep(pause).await;
            pause = (pause * 2).min(Duration::from_secs(5));
        }
    }

    /// A start or stop is under way: no answer from before counts
    fn forget(&self) {
        memory().forget(&self.at);
    }
}

impl Memory {
    fn forget(&mut self, at: &Target) {
        *self.changes.entry(at.clone()).or_default() += 1;
        self.last.remove(at);
    }
}

/// The host was changed or removed: nothing known of its machine counts, nor its address (the alias may be another
/// machine from now on)
pub fn forget(at: &Target) {
    let mut memory = memory();
    memory.forget(at);
    at.set_address(None);
}

fn changes(at: &Target) -> u64 {
    memory().changes.get(at).copied().unwrap_or_default()
}

fn busy(message: String) -> anyhow::Error {
    PluginError { code: Code::Busy, message }.into()
}

fn memory() -> std::sync::MutexGuard<'static, Memory> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keep what was said after the change number `asked`, unless there was another one since
async fn remember(at: &Target, asked: u64, status: &Status) {
    let (runs, address) = (status.state == State::Running, status.address.as_deref());
    if runs && changes(at) == asked {
        at.leave_address(address).await;
    }
    // Under one lock with `forget`, so that no late answer brings the address of a removed host back
    let mut memory = memory();
    if !runs {
        *memory.off.entry(at.clone()).or_default() += 1;
    }
    if memory.changes.get(at).copied().unwrap_or_default() == asked {
        if runs {
            at.set_address(address);
        }
        memory.last.insert(at.clone(), (Instant::now(), status.clone()));
    }
}

/// Ask for the machines of several hosts of one plugin at once
pub async fn ask_all(machines: &[Provided]) -> Vec<(String, Result<Status>)> {
    let Some(first) = machines.first() else { return vec![] };
    let asked: Vec<u64> = machines.iter().map(|m| changes(&m.at)).collect();
    let list: Vec<(String, Fields)> = machines.iter().map(|m| (m.alias().to_string(), m.fields.clone())).collect();
    let said = match first.load().await {
        Ok(plugin) => plugin.status(&list).await,
        Err(e) => Err(e),
    };
    match said {
        Ok(said) => {
            for ((m, (_, status)), asked) in machines.iter().zip(&said).zip(asked) {
                if let Ok(status) = status {
                    remember(&m.at, asked, status).await;
                }
            }
            said
        }
        Err(e) => list.into_iter().map(|(id, _)| (id, Err(anyhow!("{e:#}")))).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host that is removed or changed loses its address, and an answer asked for before does not bring it back
    #[tokio::test]
    async fn a_changed_host_has_no_address_of_before() {
        let vm = Target::new(std::path::Path::new("/state-of-this-test"), "vm");
        let at = |address: &str| Status { state: State::Running, address: Some(address.into()), since: None, details: Default::default() };
        let asked = changes(&vm);
        remember(&vm, asked, &at("203.0.113.7")).await;
        assert_eq!(vm.address().as_deref(), Some("203.0.113.7"));
        forget(&vm);
        assert_eq!(vm.address(), None);
        remember(&vm, asked, &at("203.0.113.7")).await;
        assert_eq!(vm.address(), None, "a late answer");
        // Another host's change meanwhile does not count
        let asked = changes(&vm);
        forget(&Target::new(&vm.state, "other"));
        remember(&vm, asked, &at("203.0.113.8")).await;
        assert_eq!(vm.address().as_deref(), Some("203.0.113.8"));
        forget(&vm);
    }
}
