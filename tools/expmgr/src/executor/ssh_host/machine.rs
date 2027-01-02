//! The machine behind a host, where expmgr can switch it on and off: whether it runs, start and stop. A host without one
//! is a machine whose power is the user's business.
//!
//! The rules for every kind: the state is asked fresh before each new connection (`guard`), and a machine that is off is
//! never connected to. Its runs are lost then, not unreachable; what cannot be told is an error, never "off".

use anyhow::{Result, bail};

use super::colab::Colab;
use super::provided::Provided;
use crate::hosts::{Host, Kind};
use crate::plugins::{Disk, State};
use crate::settings::Settings;

/// The machine of a host is off (its provider said so): every process on it is gone, and no connection was opened
#[derive(Debug)]
pub struct MachineOff(pub String);

impl std::fmt::Display for MachineOff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MachineOff {}

/// Whether an error says that the host's machine is off (rather than that the host did not answer)
pub fn machine_off(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<MachineOff>())
}

#[derive(Clone, Debug)]
pub enum Machine {
    /// A Colab runtime, through the Colab CLI
    Colab(Colab),
    /// One that a plugin starts and stops
    Plugin(Provided),
}

impl Machine {
    /// The machine of a host, as the settings reach its provider (None: a plain ssh host)
    pub fn of(h: &Host, s: &Settings) -> Option<Self> {
        match h.kind {
            Kind::Ssh => None,
            Kind::Colab => Some(Self::Colab(Colab::new(s, h.colab_session.as_deref()?, h.colab_gpu.as_deref()))),
            Kind::Plugin => Some(Self::Plugin(Provided::new(s, &h.alias, h.provider.as_deref().unwrap_or_default(), &h.provider_fields))),
        }
    }

    /// Whether a host has one, without a look at its plugin (asked at each tick)
    pub fn behind(h: &Host) -> bool {
        match h.kind {
            Kind::Ssh => false,
            Kind::Colab => h.colab_session.is_some(),
            Kind::Plugin => true,
        }
    }

    /// What it is, for messages and logs
    pub fn name(&self) -> String {
        match self {
            Self::Colab(c) => format!("colab session {}", c.session),
            Self::Plugin(p) => format!("machine {} ({})", p.alias(), p.provider),
        }
    }

    /// Its state, asked now. An error if its provider could not tell
    pub async fn state(&self) -> Result<State> {
        match self {
            Self::Colab(c) => c.running().await.map(on_or_off),
            Self::Plugin(p) => Ok(p.status().await?.state),
        }
    }

    /// Its state by an answer that may be some seconds old: for waiting, never before a connection
    async fn state_lately(&self) -> Result<State> {
        match self {
            Self::Colab(c) => c.listed().await.map(on_or_off),
            Self::Plugin(p) => Ok(p.lately().await?.state),
        }
    }

    /// Before a new connection: an error unless it runs, by a fresh answer; `MachineOff` if it is off. One that starts or
    /// stops now is neither: what ran there may still be ending
    pub async fn guard(&self) -> Result<()> {
        let why = match (self.state().await?, self) {
            (State::Running, _) => return Ok(()),
            (State::Stopped, Self::Colab(_)) => "no connection opened, which would create a billed runtime",
            (State::Stopped, Self::Plugin(_)) => "no connection opened",
            (now, _) => bail!("the {} is {} now", self.name(), now.as_str()),
        };
        Err(MachineOff(format!("the {} is not running ({why})", self.name())).into())
    }

    /// Start it (billed); nothing if it runs. Whether it started. A start under way is never ended midway: that could
    /// leave a billed machine nobody knows of
    pub async fn start(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.start().await,
            Self::Plugin(p) => p.start().await,
        }
    }

    /// Stop it, which ends its billing; nothing if it does not run. Whether it stopped
    pub async fn stop(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.stop().await,
            Self::Plugin(p) => p.stop().await,
        }
    }

    /// Why a training waits for it, by an answer that may be some seconds old: None if it runs, else the reason and
    /// whether a start would help
    pub async fn waiting(&self, alias: &str) -> Option<(String, bool)> {
        let of = if matches!(self, Self::Colab(_)) { format!(" of {alias}") } else { String::new() };
        match self.state_lately().await {
            Ok(State::Running) => None,
            Ok(State::Stopped) => Some((format!("waiting for the {}{of}: start it with `expmgr host start {alias}`", self.name()), true)),
            Ok(now) => Some((format!("waiting for the {}{of}, which is {} now", self.name(), now.as_str()), false)),
            Err(e) => Some((format!("waiting for {}: {e:#}", self.provider()), false)),
        }
    }

    /// Who answers for it
    fn provider(&self) -> String {
        match self {
            Self::Colab(_) => "the Colab CLI".into(),
            Self::Plugin(p) => format!("the plugin {}", p.provider),
        }
    }

    /// Where its trainings cache the stream if the host does not say: on a machine made anew at each start its own disk
    /// (the config's small cache would fetch every chunk again and again)
    pub fn default_cache(&self, workdir: &str) -> Option<String> {
        self.ephemeral().then(|| format!("{workdir}/cache"))
    }

    /// Whether a stop wipes its disk
    pub fn ephemeral(&self) -> bool {
        match self {
            Self::Colab(_) => true,
            Self::Plugin(p) => p.plugin().is_ok_and(|p| p.machine.disk == Disk::Ephemeral),
        }
    }

    /// Whether the watchdog on the machine can end its billing by shutting it down
    pub fn ends_its_own_billing(&self) -> bool {
        match self {
            Self::Colab(_) => false,
            Self::Plugin(p) => p.plugin().is_ok_and(|p| p.machine.guest_shutdown_ends_billing),
        }
    }

    /// What tells one run of a plugin's machine from the next (None: nothing to wait for once it runs). It runs before
    /// its ssh answers, so each start is waited for anew (`SshHost::waiting`)
    pub(super) async fn start_id(&self) -> Option<String> {
        match self {
            Self::Colab(_) => None,
            Self::Plugin(p) => p.lately().await.ok().map(|s| format!("{} {:?} {:?}", p.times_off(), s.since, s.address)),
        }
    }

    /// The Colab runtime, for what only Colab has
    pub fn colab(&self) -> Option<&Colab> {
        match self {
            Self::Colab(c) => Some(c),
            Self::Plugin(_) => None,
        }
    }
}

fn on_or_off(running: bool) -> State {
    if running { State::Running } else { State::Stopped }
}
