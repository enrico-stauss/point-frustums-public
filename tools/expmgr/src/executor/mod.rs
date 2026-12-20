//! Where and how a process lives: the executor starts it detached, tells whether it is alive, signals it and reads
//! the files of its run. The scheduler decides what runs when (queue, stop escalation, final status) and talks to the
//! process only through this trait, so that a remote host can take the place of this machine.
//!
//! The methods return boxed futures (what `async fn` in a trait object would be), so that an implementation may wait
//! on the network; the local one answers at once.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::db::Experiment;

pub mod local;

pub use local::LocalExecutor;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A process to start detached: in its own session (process group), stdout and stderr appended to `log`, its exit
/// code written to `<log>.exit` when it ends
#[derive(Clone, Debug, Default)]
pub struct ProcSpec {
    pub argv: Vec<String>,
    pub cwd: PathBuf,
    /// Set in the process's environment
    pub env: Vec<(String, String)>,
    /// If given, only these variables of the server's environment are inherited (besides `env`); else all are
    pub pass: Option<Vec<String>>,
    pub log: PathBuf,
    /// Keep the machine awake while it runs (macOS caffeinate, if the executor is configured for it)
    pub keep_awake: bool,
}

/// A training to start: its process and the run it writes
#[derive(Clone, Debug)]
pub struct LaunchSpec {
    /// The snapshot commit of the experiment's worktree
    pub commit: String,
    pub run_dir: PathBuf,
    pub proc: ProcSpec,
}

/// What identifies a started process to its executor (stored as `experiments.executor_state`)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Handle {
    pub executor: String,
    pub pid: i64,
    /// The boot of the machine it was started in (a pid of an earlier boot is not the process); empty if unknown
    #[serde(default)]
    pub boot_id: String,
    pub started: f64,
    #[serde(default)]
    pub run_dir: String,
    pub log: String,
}

impl Handle {
    /// The handle of an experiment's training, as its executor stored it at launch
    pub fn of(e: &Experiment) -> Option<Self> {
        serde_json::from_value(e.executor_state.clone()?).ok()
    }

    /// The file the exit code is written to when the process ends
    pub fn exit_path(&self) -> PathBuf {
        exit_path(Path::new(&self.log))
    }
}

pub fn exit_path(log: &Path) -> PathBuf {
    let mut p = log.as_os_str().to_owned();
    p.push(".exit");
    PathBuf::from(p)
}

/// The signals expmgr sends, platform-neutral: each executor delivers them as its platform can (POSIX signals here;
/// a console break or a termination on Windows, see `local`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Int,
    Term,
    Kill,
    Hup,
}

impl Signal {
    /// The POSIX number: fixed for these four on every Unix (XSI), and the one the exit-code convention uses
    pub fn number(self) -> i32 {
        match self {
            Self::Hup => 1,
            Self::Int => 2,
            Self::Kill => 9,
            Self::Term => 15,
        }
    }

    /// The exit code a shell reports for a process that this signal ended: 128 + its number
    pub fn exit_code(self) -> i32 {
        128 + self.number()
    }

    /// The signal an exit code says the process was ended by, if it was one of these. On Windows also
    /// `STATUS_CONTROL_C_EXIT`, the code of a process that a console break ended without handling it
    pub fn from_exit_code(code: i64) -> Option<Self> {
        const STATUS_CONTROL_C_EXIT: i64 = 0xC000_013A_u32 as i32 as i64;
        if cfg!(windows) && (code == STATUS_CONTROL_C_EXIT || code == 0xC000_013A) {
            return Some(Self::Int);
        }
        [Self::Hup, Self::Int, Self::Kill, Self::Term].into_iter().find(|s| i64::from(s.exit_code()) == code)
    }
}

impl std::fmt::Display for Signal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Int => "SIGINT",
            Self::Term => "SIGTERM",
            Self::Kill => "SIGKILL",
            Self::Hup => "SIGHUP",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RunState {
    Alive,
    /// Ended: the exit code if it was recorded (None: lost, e.g. killed with its waiter, or the machine went down)
    Gone { exit: Option<i32> },
    /// The executor cannot tell (a host that does not answer) since this time; never treated as ended
    Unreachable { since: f64 },
}

/// A checkpoint entry of a run, as the adapter defines it: a file or a directory (path relative to the run directory;
/// a directory's bytes and newest mtime of its files), its step if the name has one, and whether it is complete
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ckpt {
    pub rel: String,
    pub bytes: u64,
    pub mtime: f64,
    pub step: Option<u64>,
    pub complete: bool,
}

pub trait Executor: Send + Sync {
    /// `local` or a host alias (stored as `experiments.executor`)
    fn id(&self) -> &str;

    /// Start a process detached (it outlives the server)
    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, Result<Handle>>;

    /// Start a training
    fn launch<'a>(&'a self, _e: &'a Experiment, s: &'a LaunchSpec) -> BoxFuture<'a, Result<Handle>> {
        Box::pin(async move {
            let mut h = self.spawn(&s.proc).await?;
            h.run_dir = s.run_dir.display().to_string();
            Ok(h)
        })
    }

    /// The handle of a process this executor started with `log` at `since` or later, if the caller never stored it
    /// (the server went down between the spawn and the write). None: nothing was started, or it cannot tell
    fn adopt<'a>(&'a self, _log: &'a Path, _since: f64) -> BoxFuture<'a, Option<Handle>> {
        Box::pin(async { None })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, RunState>;

    /// Send a signal to the process (and its process group); whether it was delivered. Escalation (INT, TERM, KILL)
    /// is the caller's
    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>>;

    /// Send a signal to the process alone, not its group: a job that stops at a safe point stops its own workers
    /// (signalling them too would interrupt them mid-write). Executors that cannot tell them apart signal the group
    fn signal_main<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        self.signal(h, sig)
    }

    /// The checkpoint entries of a run, by the adapter's rule
    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a crate::adapter::Checkpoints) -> BoxFuture<'a, Result<Vec<Ckpt>>>;
}

#[cfg(test)]
mod tests {
    use super::Signal;

    #[test]
    fn exit_codes_name_the_signal_that_ended_a_process() {
        for s in [Signal::Int, Signal::Term, Signal::Kill, Signal::Hup] {
            assert_eq!(Signal::from_exit_code(i64::from(s.exit_code())), Some(s));
        }
        assert_eq!((Signal::Int.exit_code(), Signal::Kill.exit_code()), (130, 137));
        assert_eq!(Signal::from_exit_code(1), None, "a plain error");
        assert_eq!(Signal::from_exit_code(128 + 11), None, "a crash (SIGSEGV) is not a stop");
        // A console break that the process did not handle (Windows' STATUS_CONTROL_C_EXIT)
        let control_c_exit = Signal::from_exit_code(i64::from(0xC000_013A_u32 as i32));
        assert_eq!(control_c_exit, cfg!(windows).then_some(Signal::Int));
    }
}
