//! Where and how a process lives: the executor starts it detached, tells whether it is alive, signals it and reads
//! the files of its run. The scheduler decides what runs when (queue, stop escalation, final status) and talks to the
//! process only through this trait, so that a remote host can take the place of this machine.
//!
//! The methods return boxed futures (what `async fn` in a trait object would be), so that an implementation may wait
//! on the network; the local one answers at once.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::db::Experiment;

pub mod local;
pub mod ssh_host;

pub use local::LocalExecutor;
pub use ssh_host::SshHost;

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

/// A training to start: its process and the run it writes. Every path is the server's own (the worktree is
/// `proc.cwd`); an executor that runs it elsewhere maps them to its own directories
#[derive(Clone, Debug, Default)]
pub struct LaunchSpec {
    /// The experiment (`group/name`)
    pub experiment: String,
    /// The snapshot commit of the experiment's worktree
    pub commit: String,
    pub run_dir: PathBuf,
    pub proc: ProcSpec,
    /// A new run, not a resume: what an earlier launch left in the run directory is not continued
    pub fresh: bool,
    /// Files of the worktree whose text names the server's paths (the experiment's config)
    pub configs: Vec<PathBuf>,
    /// Files to write into the run directory before the start (name, text): the hardware overlay
    pub files: Vec<(String, String)>,
    /// The manifest's `worktree.link` entries (local: linked at creation)
    pub links: Vec<String>,
    /// The uv dependency groups of the training's environment (`[train] uv_groups`), where the executor makes it
    pub uv_groups: Vec<String>,
    /// The extension to build where the training runs (None: none, or the server built it in the worktree)
    pub build: Option<BuildSpec>,
    /// The checkpoint a resume starts from, in the server's run directory: a host that lacks it gets this copy
    pub resume: Option<PathBuf>,
    /// A recovery: the host gets this copy also in place of a file of its name, which the machine may have left half written
    pub recovers: bool,
    /// The config keys of the data stream (the adapter's): its root, for credentials scoped to it, and its cache
    pub stream: Option<crate::adapter::StreamKeys>,
}

/// A sync that kept the local store: the host's lacks steps of the run's history (a new machine's store). The run goes
/// on; the reason shows on the experiment
#[derive(Debug)]
pub struct StoreKept(pub String);

impl std::fmt::Display for StoreKept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StoreKept {}

/// Why an executor cannot prepare a training now
#[derive(Clone, Debug, PartialEq)]
pub struct Waiting {
    pub reason: String,
    /// Its machine is not running, and `start_runtime` would start it
    pub startable: bool,
    /// It was waited for long enough: the training fails with the reason
    pub failed: bool,
}

/// The project's compiled extension (`[build]` of the manifest) at the launch's commit
#[derive(Clone, Debug)]
pub struct BuildSpec {
    pub argv: Vec<String>,
    /// The cache key of its sources
    pub key: String,
    /// What it produces: (directory relative to the worktree, file name pattern)
    pub artifacts: Vec<(String, String)>,
}

/// The command line that runs `command` as a step of a preparation (`remote.py step`, at `agent`): with everything it
/// started it ends when its stdin closes. Then, or if it fails, it deletes what it wrote of `unfinished` (directory, name
/// pattern). It holds the lock files `locks` until it is gone, so that the next preparation waits for one just being ended
pub fn step_argv(python: &str, agent: &str, locks: &[&str], unfinished: &[(String, String)], command: Vec<String>) -> Vec<String> {
    // -I: the project's modules (PYTHONPATH) are the command's, not the agent's
    let mut argv = vec![python.to_string(), "-I".into(), agent.into(), "step".into()];
    argv.extend(locks.iter().flat_map(|l| ["--lock".to_string(), l.to_string()]));
    argv.extend(unfinished.iter().flat_map(|(dir, pattern)| ["--unfinished".to_string(), dir.clone(), pattern.clone()]));
    argv.push("--".into());
    argv.extend(command);
    argv
}

/// A started process as its executor identifies it (stored as `experiments.executor_state` / `jobs.executor_state`).
/// Opaque to the core: only its executor reads `id` (local: pid, boot id, run dir and log; over SSH it adds the host;
/// Slurm: a job id). Its JSON is `{executor, started, ...id}`, the shape handles were stored in before they were
/// opaque, so that stored handles keep working
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Handle {
    pub executor: String,
    /// When the process started (unix seconds)
    pub started: f64,
    #[serde(flatten)]
    id: serde_json::Map<String, serde_json::Value>,
}

impl Handle {
    /// A handle of `executor` with the executor's own identification `id` (a JSON object)
    pub fn new(executor: &str, started: f64, id: impl Serialize) -> Result<Self> {
        let serde_json::Value::Object(id) = serde_json::to_value(id)? else { anyhow::bail!("a handle's id is a JSON object") };
        Ok(Self { executor: executor.into(), started, id })
    }

    /// The executor's own identification; only the executor that made the handle knows `T`
    pub fn id<T: serde::de::DeserializeOwned>(&self) -> Result<T> {
        Ok(serde_json::from_value(serde_json::Value::Object(self.id.clone()))?)
    }

    /// The handle of an experiment's training, as its executor stored it at launch
    pub fn of(e: &Experiment) -> Option<Self> {
        serde_json::from_value(e.executor_state.clone()?).ok()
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

#[derive(Clone, Debug, PartialEq)]
pub enum RunState {
    /// Waiting in a queue of the executor's own (a cluster scheduler), not started yet; never treated as ended
    Pending { reason: String },
    Alive,
    /// Ended: the exit code if it was recorded (None: lost, e.g. killed with its waiter, or the machine went down)
    Gone { exit: Option<i32> },
    /// The executor cannot tell (a host that does not answer) since this time; never treated as ended
    Unreachable { since: f64 },
}

/// What `poll` reports: the state of the run as a whole and of each member (a node of a multi-node run, in rank order;
/// one for a single process), so that a restart policy can act on one member
#[derive(Clone, Debug, PartialEq)]
pub struct Poll {
    pub state: RunState,
    pub members: Vec<RunState>,
}

impl Poll {
    /// A run of one process
    pub fn single(state: RunState) -> Self {
        Self { members: vec![state.clone()], state }
    }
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

/// The executors a server knows, by id (`experiments.executor`, `jobs.executor`): `local` and one per host, which
/// come and go with the hosts table
pub struct Executors(RwLock<HashMap<String, Arc<dyn Executor>>>);

impl Executors {
    /// The local executor, then `extra` (one with the id of an earlier one takes its place)
    pub fn new(local: Arc<dyn Executor>, extra: Vec<Arc<dyn Executor>>) -> Self {
        Self(RwLock::new(std::iter::once(local).chain(extra).map(|x| (x.id().to_string(), x)).collect()))
    }

    fn map(&self) -> std::sync::RwLockReadGuard<'_, HashMap<String, Arc<dyn Executor>>> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The executor of a stored id. An unknown one is never taken for `local`: the run may live elsewhere
    pub fn get(&self, id: &str) -> Result<Arc<dyn Executor>> {
        let map = self.map();
        let mut known: Vec<&str> = map.keys().map(String::as_str).collect();
        known.sort();
        map.get(id).cloned().with_context(|| {
            format!("this server has no executor {id:?} (it has: {}): add the host again with `expmgr host add {id} \
                     --workdir <its workdir>`, or serve this state with the expmgr build that started the run to watch \
                     or stop it", known.join(", "))
        })
    }

    pub fn contains(&self, id: &str) -> bool {
        self.map().contains_key(id)
    }

    pub fn all(&self) -> Vec<Arc<dyn Executor>> {
        self.map().values().cloned().collect()
    }

    /// Add an executor, or replace the one with its id
    pub fn set(&self, x: Arc<dyn Executor>) {
        self.0.write().unwrap_or_else(|e| e.into_inner()).insert(x.id().to_string(), x);
    }

    pub fn remove(&self, id: &str) {
        self.0.write().unwrap_or_else(|e| e.into_inner()).remove(id);
    }
}

/// Where and how a process runs. The core (scheduler, jobs, API) reaches a process and its run only through these
/// methods and never reads a handle's id
pub trait Executor: Send + Sync {
    /// `local` or a host alias (stored as `experiments.executor`)
    fn id(&self) -> &str;

    /// Whether its runs live in the server's own worktree and run directory: the server then builds the extension in
    /// the worktree before `prepare`. An executor that runs elsewhere builds it there (`LaunchSpec::build`)
    fn runs_here(&self) -> bool {
        true
    }

    /// Why this server places no training on it, if it does not (a host of a Windows server: `WINDOWS_SERVER`)
    fn refuses_trainings(&self) -> Option<&'static str> {
        None
    }

    /// The hardware its trainings get, which the adapter passes on (`Adapter::hardware`); None: the config's own
    fn placement(&self) -> Option<crate::adapter::Placement> {
        None
    }

    /// Why a training cannot be prepared there now, if it cannot (a colab host whose session does not run): the core
    /// waits, shows the reason and asks again, instead of failing the training
    fn waiting(&self) -> BoxFuture<'_, Option<Waiting>> {
        Box::pin(async { None })
    }

    /// Start the machine of a `Waiting::startable` executor (a colab runtime, which is billed: only when a recovery
    /// the user opted into needs it). Whether it started one
    fn start_runtime(&self) -> BoxFuture<'_, Result<bool>> {
        Box::pin(async { Ok(false) })
    }

    /// Remove what the server put on the machine for its trainings' access (a colab runtime's secrets), before the
    /// machine stops
    fn release(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// After the machine stopped: close a shared connection to it, so that the next one is checked first (a colab
    /// runtime's master would otherwise pass for open until it noticed)
    fn disconnect(&self) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Make the training's code and environment ready where it runs (code at the commit, environment, build), logging
    /// into `log`; before `launch`. Local: nothing to do, the worktree is here and the server built the extension
    fn prepare<'a>(&'a self, _s: &'a LaunchSpec, _log: &'a Path) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Start a process detached (it outlives the server)
    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, Result<Handle>>;

    /// Start a training
    fn launch<'a>(&'a self, _e: &'a Experiment, s: &'a LaunchSpec) -> BoxFuture<'a, Result<Handle>> {
        self.spawn(&s.proc)
    }

    /// The handle of a process this executor started with `log` at `since` or later, if the caller never stored it
    /// (the server went down between the spawn and the write). None: nothing was started, or it cannot tell
    fn adopt<'a>(&'a self, _log: &'a Path, _since: f64) -> BoxFuture<'a, Option<Handle>> {
        Box::pin(async { None })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, Poll>;

    /// Send a signal to the process (and its process group); whether it was delivered. Escalation (INT, TERM, KILL)
    /// is the caller's
    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>>;

    /// Send a signal to the process alone, not its group: a job that stops at a safe point stops its own workers
    /// (signalling them too would interrupt them mid-write). Executors that cannot tell them apart signal the group
    fn signal_main<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        self.signal(h, sig)
    }

    /// Bring the run's files (its `metrics.db`, `run.log`, a job's progress, result and exit files) into `local_dir`,
    /// the local mirror every reader of the server uses; each monitor tick and once more when the run ended
    fn sync<'a>(&'a self, h: &'a Handle, local_dir: &'a Path) -> BoxFuture<'a, Result<()>>;

    /// The checkpoint entries of a run where it runs, by the adapter's rule
    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a crate::adapter::Checkpoints) -> BoxFuture<'a, Result<Vec<Ckpt>>>;

    /// A checkpoint entry (`rel` of `checkpoints`) as a local path under `local_dir`, copied there if it is elsewhere
    fn fetch<'a>(&'a self, h: &'a Handle, rel: &'a str, local_dir: &'a Path) -> BoxFuture<'a, Result<PathBuf>>;

    /// The process for people and logs (local: `pid 4242`)
    fn describe(&self, h: &Handle) -> String {
        h.executor.clone()
    }

    /// Trainings on the executor's machines that no handle of `ours` names (they block the queue, see
    /// `[external]`); only an executor that shares its machine with other work can see them
    fn external_processes(&self, _ours: &[Handle], _m: &crate::manifest::Manifest) -> Vec<crate::procs::TrainingProcess> {
        vec![]
    }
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
