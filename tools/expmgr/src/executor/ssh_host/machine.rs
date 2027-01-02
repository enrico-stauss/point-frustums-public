//! The machine behind a host, where expmgr can switch it on and off: whether it runs, start and stop. A host without one
//! is a machine whose power is the user's business.
//!
//! The rules for every kind: the state is asked fresh before each new connection (`guard`), and a machine that is off is
//! never connected to. Its runs are lost then, not unreachable; what cannot be told is an error, never "off".

use anyhow::Result;

use super::colab::{self, Colab};
use crate::hosts::{Host, Kind};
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
}

impl Machine {
    /// The machine of a host, as the settings reach its provider (None: a plain ssh host)
    pub fn of(h: &Host, s: &Settings) -> Option<Self> {
        match h.kind {
            Kind::Ssh => None,
            Kind::Colab => Some(Self::Colab(Colab::new(s, h.colab_session.as_deref()?, h.colab_gpu.as_deref()))),
        }
    }

    /// What it is, for messages and logs
    pub fn name(&self) -> String {
        match self {
            Self::Colab(c) => format!("colab session {}", c.session),
        }
    }

    /// Whether it runs, asked now. An error if its provider could not tell
    pub async fn running(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.running().await,
        }
    }

    /// Whether it runs by an answer that may be some seconds old: for waiting, never before a connection
    pub async fn running_lately(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.listed().await,
        }
    }

    /// Before a new connection: an error (`MachineOff`) unless it runs, by a fresh answer
    pub async fn guard(&self) -> Result<()> {
        if self.running().await? {
            return Ok(());
        }
        let why = match self {
            Self::Colab(_) => "no connection opened, which would create a billed runtime",
        };
        Err(MachineOff(format!("the {} is not running ({why})", self.name())).into())
    }

    /// Start it (billed); nothing if it runs. Whether it started. A start under way is never ended midway: that could
    /// leave a billed machine nobody knows of
    pub async fn start(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.start().await,
        }
    }

    /// Stop it, which ends its billing; nothing if it does not run. Whether it stopped
    pub async fn stop(&self) -> Result<bool> {
        match self {
            Self::Colab(c) => c.stop().await,
        }
    }

    /// Why a training waits for it, by an answer that may be some seconds old: None if it runs, else the reason and
    /// whether a start would help
    pub async fn waiting(&self, alias: &str) -> Option<(String, bool)> {
        match self.running_lately().await {
            Ok(true) => None,
            Ok(false) => Some((format!("waiting for the {} of {alias}: start it with `expmgr host start {alias}`", self.name()), true)),
            Err(e) => Some((format!("waiting for {}: {e:#}", self.provider()), false)),
        }
    }

    /// Who answers for it
    fn provider(&self) -> &'static str {
        match self {
            Self::Colab(_) => "the Colab CLI",
        }
    }

    /// Where its trainings cache the stream if the host does not say: on a machine made anew at each start its own disk
    /// (the config's small cache would fetch every chunk again and again)
    pub fn default_cache(&self, workdir: &str) -> Option<String> {
        match self {
            Self::Colab(_) => Some(format!("{workdir}/cache")),
        }
    }

    /// Whether the watchdog on the machine can end its billing by shutting it down
    pub fn ends_its_own_billing(&self) -> bool {
        match self {
            Self::Colab(_) => false,
        }
    }

    /// The Colab runtime, for what only Colab has
    pub fn colab(&self) -> Option<&colab::Colab> {
        match self {
            Self::Colab(c) => Some(c),
        }
    }
}
