//! The machine of a host whose provider is a plugin (`plugins.rs`): its state with a short memory, start and stop waited
//! for until the provider says it is so, and its address handed to ssh.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

use crate::plugins::{Code, Fields, Plugin, PluginError, State, Status};

/// How long an answer is reused for waiting and the views
const LATELY: Duration = Duration::from_secs(15);
/// How long a machine may take to run, or to stop, after the provider took the request
const SETTLES_IN: Duration = Duration::from_secs(600);

/// A machine of a server: its state directory and the host's alias
type Key = (PathBuf, String);

#[derive(Default)]
struct Memory {
    last: HashMap<Key, (Instant, Status)>,
    /// One start or stop of a machine at a time
    changing: HashMap<Key, Arc<tokio::sync::Mutex<()>>>,
}

static MEMORY: LazyLock<Mutex<Memory>> = LazyLock::new(Default::default);
/// Raised by each start and stop: an answer asked for before one is not remembered
static CHANGES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct Provided {
    /// The plugin, or why it cannot be used (then nothing is known of the machine, never "off")
    plugin: Result<Plugin, String>,
    pub provider: String,
    fields: Fields,
    key: Key,
}

impl Provided {
    pub fn new(s: &crate::settings::Settings, alias: &str, provider: &str, fields: &Fields) -> Self {
        let plugin = Plugin::installed(&s.state, provider, &s.python).map_err(|e| format!("{e:#}"));
        Self { plugin, provider: provider.into(), fields: fields.clone(), key: (s.state.clone(), alias.into()) }
    }

    pub fn alias(&self) -> &str {
        &self.key.1
    }

    pub fn plugin(&self) -> Result<&Plugin> {
        self.plugin.as_ref().map_err(|e| anyhow!("{e}"))
    }

    /// Its state, asked now. Where it runs, ssh takes the address it has now
    pub async fn status(&self) -> Result<Status> {
        let asked = CHANGES.load(Ordering::Acquire);
        let said = self.plugin()?.status(&[(self.alias().to_string(), self.fields.clone())]).await?;
        let status = said.into_iter().next().context("no answer")?.1?;
        remember(&self.key, asked, &status).await;
        Ok(status)
    }

    /// Its state by an answer at most `LATELY` old
    pub async fn lately(&self) -> Result<Status> {
        let known = memory().last.get(&self.key).filter(|(at, _)| at.elapsed() < LATELY).map(|(_, s)| s.clone());
        match known {
            Some(status) => Ok(status),
            None => self.status().await,
        }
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
        let lock = memory().changing.entry(self.key.clone()).or_default().clone();
        let held = lock.lock_owned().await;
        let m = self.clone();
        tokio::spawn(async move {
            let _held = held;
            let before = m.status().await?.state;
            let (plugin, id) = (m.plugin()?, m.alias());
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
                Ok(s) if to == State::Running && s.state == State::Stopped && from.elapsed() > Duration::from_secs(30) => {
                    bail!("{} went off again while it started", self.alias())
                }
                Ok(s) => s.state.as_str().to_string(),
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
        forget(&self.key.0, &self.key.1);
    }
}

/// The host `alias` of the server with this state was changed or removed: nothing known of its machine counts
pub fn forget(state: &std::path::Path, alias: &str) {
    CHANGES.fetch_add(1, Ordering::AcqRel);
    memory().last.remove(&(state.to_path_buf(), alias.to_string()));
}

fn busy(message: String) -> anyhow::Error {
    PluginError { code: Code::Busy, message }.into()
}

fn memory() -> std::sync::MutexGuard<'static, Memory> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}

async fn remember(key: &Key, asked: u64, status: &Status) {
    if status.state == State::Running {
        crate::ssh::set_address(&key.1, status.address.as_deref()).await;
    }
    if CHANGES.load(Ordering::Acquire) == asked {
        memory().last.insert(key.clone(), (Instant::now(), status.clone()));
    }
}

/// Ask for the machines of several hosts of one plugin at once
pub async fn ask_all(machines: &[Provided]) -> Vec<(String, Result<Status>)> {
    let Some(first) = machines.first() else { return vec![] };
    let asked = CHANGES.load(Ordering::Acquire);
    let list: Vec<(String, Fields)> = machines.iter().map(|m| (m.alias().to_string(), m.fields.clone())).collect();
    let said = match first.plugin() {
        Ok(plugin) => plugin.status(&list).await,
        Err(e) => Err(e),
    };
    match said {
        Ok(said) => {
            for (m, (_, status)) in machines.iter().zip(&said) {
                if let Ok(status) = status {
                    remember(&m.key, asked, status).await;
                }
            }
            said
        }
        Err(e) => list.into_iter().map(|(id, _)| (id, Err(anyhow!("{e:#}")))).collect(),
    }
}
