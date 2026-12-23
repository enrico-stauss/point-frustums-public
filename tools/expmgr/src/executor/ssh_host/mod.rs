//! A host of the hosts table, reached over a transport (ssh.rs) by its `~/.ssh/config` alias: trainings run there
//! under the remote agent (`python/expmgr/remote.py`), and each tick brings their `metrics.db` and `run.log` into the
//! experiment's local run directory, which every reader of the server uses as for a local run.
//!
//! On the host, below its workdir:
//!
//! ```text
//! repo.git                         the snapshot commits, pushed as refs/heads/exp/<group>/<name>
//! experiments/<group>/<name>/code  a worktree of repo.git at the launch's commit
//! experiments/<group>/<name>/run   the run directory (EXPMGR_RUN_DIR)
//! venvs/<uv.lock blob>             `uv sync --frozen` per lock file
//! ext/<build key>-<arch>           the built extension per source key and GPU architecture
//! pylib/<key>/expmgr               the server's Python package (the agent, launcher and logger)
//! shared/<name>                    what the manifest's `worktree.link` entries point to (data roots)
//! ```
//!
//! Every command and transfer goes through `host`, where a colab host's session is checked before a new connection
//! (`colab.rs`); the workdir is the host's own.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{BoxFuture, Ckpt, Executor, Handle, LaunchSpec, Poll, ProcSpec, RunState, Signal, Waiting};
use crate::db::{Experiment, now};
use crate::hosts::Host;
use crate::ssh::Transport;

mod backoff;
pub mod colab;
mod continuity;
mod credentials;
mod prepare;

/// How long a call of the agent may take
const AGENT_TIMEOUT: Duration = Duration::from_secs(120);
/// A run directory polled within this time is part of the next status (one per host for all its runs)
const WATCHED_FOR: f64 = 600.0;
/// The most of a log brought over in one sync
const LOG_CHUNK: u64 = 8 << 20;

/// The server's own paths that a launch names, mapped to the host's
#[derive(Clone, Debug)]
pub struct LocalPaths {
    pub repo: PathBuf,
    pub python: PathBuf,
    pub pylib: PathBuf,
    pub experiments: PathBuf,
}

/// What identifies a training on a host (the id of its `Handle`)
#[derive(Debug, Serialize, Deserialize)]
struct HostId {
    alias: String,
    /// The training process (its process group is the agent's supervisor's)
    pid: i64,
    /// The host's boot when it started: a later boot lost it
    boot_id: String,
    /// The run directory on the host
    run_dir: String,
}

/// What the server knows of a host between its executors: the row's executor is made again when the row changes or a
/// check succeeds, and its runs' watch and the backoff of an unreachable host go on in the new one
#[derive(Default)]
pub struct HostState(Mutex<Watch>);

impl HostState {
    /// The host answered (a check): ask it at once again
    pub fn answered(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).backoff.succeeded();
    }

    /// Since when the host does not answer the polls of its runs (None: it answered the last one, or was not asked)
    pub fn unreachable_since(&self) -> Option<f64> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).backoff.since()
    }

    /// Wait until no other prepare of this server uses the host's shared directory `dir`, and hold it
    pub(super) async fn exclusive(&self, dir: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let lock = self.0.lock().unwrap_or_else(|e| e.into_inner()).shared.entry(dir.to_string()).or_default().clone();
        lock.lock_owned().await
    }

    /// The host's last answer to a poll (`remote.py status`: its GPUs with their utilization, the free disk) and when
    pub fn last_answer(&self) -> Option<(f64, Value)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).last.clone()
    }

}

#[derive(Default)]
struct Watch {
    /// The run directories polled lately, with when
    dirs: HashMap<String, f64>,
    /// The last status of the host: when it was asked for, and its answer
    last: Option<(f64, Value)>,
    /// Since when the host does not answer, and when to ask it again
    backoff: backoff::Backoff,
    /// Status requests that went to the host
    attempts: u64,
    /// The `db_mtime` of each run directory whose store was copied last
    copied: HashMap<String, f64>,
    /// One prepare at a time per shared directory of the host (an environment, a cached extension): trainings of
    /// several slots may be prepared at once
    shared: HashMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>,
    /// The scope key of the credentials each experiment's last prepare minted (its launch names their profile)
    minted: HashMap<String, String>,
    /// When the renewal of a scope (its key) failed last
    renew_failed: HashMap<String, f64>,
}

pub struct SshHost {
    alias: String,
    transport: Transport,
    workdir: String,
    gpus: Option<i64>,
    cuda_arch: Option<String>,
    build_env: BTreeMap<String, String>,
    /// The bandwidth of a fetch, the idle watchdog
    costs: crate::hosts::Costs,
    /// What the last check found (GPU, driver, CUDA), for the run meta
    checked: Value,
    local: LocalPaths,
    /// The content key of the server's Python package (`pylib/<key>` on the host)
    pylib_key: String,
    watch: std::sync::Arc<HostState>,
    /// One status at a time: concurrent polls of the host's runs share it
    status_lock: tokio::sync::Mutex<()>,
    /// Whether the server's Python package is on the host (checked once per executor)
    agent_ready: tokio::sync::Mutex<bool>,
    /// The time (`db::now`; a test's own clock)
    clock: std::sync::Arc<dyn Fn() -> f64 + Send + Sync>,
    /// major.minor of the server's interpreter (the host's environment gets the same), None if it could not be read
    python_version: tokio::sync::OnceCell<Option<String>>,
    /// A colab host's session (None: an ssh host)
    colab: Option<colab::Colab>,
    /// Where the host's trainings read data: the stream cache
    data: crate::hosts::DataAccess,
    /// Mints the R2 credentials of a training's stream
    minter: crate::r2::Minter,
    /// One renewal of credentials at a time
    renewing: tokio::sync::Mutex<()>,
}

/// How the server reaches a host: ssh to its alias, or `Local` where the settings say so (tests, rehearsals)
pub fn transport_for(alias: &str, s: &crate::settings::Settings) -> Transport {
    match &s.hosts_local_root {
        Some(root) => Transport::Local { root: root.clone() },
        None => Transport::Ssh { alias: alias.to_string() },
    }
}

/// The executor of a host: over ssh, or over `Local` where the settings say so (tests, rehearsals)
pub fn for_host(h: &Host, s: &crate::settings::Settings, state: std::sync::Arc<HostState>) -> std::sync::Arc<dyn Executor> {
    let transport = transport_for(&h.alias, s);
    let local = LocalPaths { repo: s.repo.clone(), python: s.python.clone(), pylib: s.pylib.clone(), experiments: s.experiments.clone() };
    let mut x = SshHost::new(h, transport, local, state);
    x.colab = colab_of(h, s);
    x.minter = s.r2_minter.clone();
    std::sync::Arc::new(x)
}

/// A colab host's session, as the Colab CLI of the settings reaches it
pub fn colab_of(h: &Host, s: &crate::settings::Settings) -> Option<colab::Colab> {
    let session = h.colab_session.as_deref().filter(|_| h.kind == crate::hosts::Kind::Colab)?;
    Some(colab::Colab::new(s, session, h.colab_gpu.as_deref()))
}

/// A training's variables on the host: what `[env].pass` lets through from here, then the launch's own and the run
/// meta's, each later one winning (a passed variable never overrides the server's)
fn launch_env(passed: Vec<(String, String)>, explicit: Vec<(String, String)>, meta: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = vec![];
    for (k, v) in passed.into_iter().chain(explicit).chain(meta) {
        match env.iter_mut().find(|(name, _)| *name == k) {
            Some(slot) => slot.1 = v,
            None => env.push((k, v)),
        }
    }
    env
}

/// Why a Windows server runs no training on a host yet (TEMPORARY: see map/temporary.md): the path mapping keeps `\`
/// and `;` (PYTHONPATH) in what goes to the host, and rsync takes `C:\...` for a remote name
pub const WINDOWS_SERVER: &str = "trainings on a host need a Linux or macOS server for now (this server runs on Windows); \
                                  start it without --on to run it here";

/// The content key of the Python package `pylib/expmgr` (its .py files)
fn pylib_key(pylib: &Path) -> String {
    use sha2::Digest;
    let mut files = crate::files::walk([pylib.join("expmgr")], |p| p.extension().is_some_and(|x| x == "py"));
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hash = sha2::Sha256::new();
    for (path, _) in files {
        hash.update(crate::files::rel_slash(&path, pylib).as_bytes());
        hash.update(std::fs::read(&path).unwrap_or_default());
    }
    hash.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// Whether two boot ids name the same boot: Linux' are UUIDs; a Mac standing in for a host (`Local` in tests) reports
/// its boot time, which drifts by a little
fn same_boot(a: &str, b: &str) -> bool {
    let secs = |s: &str| s.split("sec =").nth(1).unwrap_or(s).split([',', '}']).next().and_then(|x| x.trim().parse::<f64>().ok());
    a == b || matches!((secs(a), secs(b)), (Some(x), Some(y)) if (x - y).abs() <= 60.0)
}

impl SshHost {
    pub fn new(h: &Host, transport: Transport, local: LocalPaths, state: std::sync::Arc<HostState>) -> Self {
        Self {
            alias: h.alias.clone(),
            transport,
            workdir: h.workdir.trim_end_matches('/').to_string(),
            gpus: h.gpus,
            cuda_arch: h.cuda_arch.clone(),
            build_env: h.build_env.clone(),
            costs: h.costs.clone(),
            checked: h.last_status.clone().filter(|s| s.get("error").is_none()).unwrap_or(Value::Null),
            pylib_key: pylib_key(&local.pylib),
            local,
            watch: state,
            status_lock: tokio::sync::Mutex::new(()),
            agent_ready: tokio::sync::Mutex::new(false),
            python_version: tokio::sync::OnceCell::new(),
            clock: std::sync::Arc::new(now),
            colab: None,
            data: h.data.clone(),
            minter: crate::r2::Minter::default(),
            renewing: tokio::sync::Mutex::new(()),
        }
    }

    /// The way to the host: every command and transfer of this executor goes through here. An unreachable host is
    /// asked again only when its backoff allows (by the status of a poll, which records it). A colab host's session is
    /// checked with the Colab CLI before a new connection, whose ProxyCommand would create a missing one (billed); an
    /// open shared connection needs no check, so polls of a running session do not call the CLI
    async fn host(&self) -> Result<&Transport> {
        // A session that is gone is known also while the backoff waits: its runs are lost, not unreachable
        if let Some(colab) = &self.colab {
            if !self.transport.connected().await {
                colab.guard().await?;
            }
        }
        self.due(self.now())?;
        Ok(&self.transport)
    }

    /// Whether the host may be asked at `t`: an error while its backoff waits
    fn due(&self, t: f64) -> Result<()> {
        let w = self.watch();
        if !w.backoff.due(t) {
            let since = t - w.backoff.since().unwrap_or(t);
            bail!("host {} has not answered for {since:.0} s; next attempt in {:.0} s", self.alias, w.backoff.wait(t));
        }
        Ok(())
    }

    fn now(&self) -> f64 {
        (self.clock)()
    }

    fn watch(&self) -> std::sync::MutexGuard<'_, Watch> {
        self.watch.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pylib_dir(&self) -> String {
        format!("{}/pylib/{}", self.workdir, self.pylib_key)
    }

    fn agent_path(&self) -> String {
        format!("{}/expmgr/remote.py", self.pylib_dir())
    }

    /// The run directory on the host of a local one (`<experiments>/<group>/<name>/run`)
    fn remote_run_dir(&self, local_run_dir: &Path) -> Result<String> {
        let rel = local_run_dir.strip_prefix(&self.local.experiments).context("the run directory is not below the experiments")?;
        Ok(format!("{}/experiments/{}", self.workdir, crate::files::rel_slash(rel, Path::new(""))))
    }

    /// The server's Python package on the host, copied once per package version
    async fn ensure_agent(&self) -> Result<()> {
        let mut ready = self.agent_ready.lock().await;
        if *ready {
            return Ok(());
        }
        let dir = self.pylib_dir();
        let marker = format!("{dir}/.complete");
        let present = self.host().await?.run(&["test".into(), "-f".into(), marker.clone()], AGENT_TIMEOUT).await?.ok;
        if !present {
            self.host().await?.push_dir(&self.local.pylib.join("expmgr"), &format!("{dir}/expmgr"), &["__pycache__"]).await?;
            self.host().await?.run(&["touch".into(), marker], AGENT_TIMEOUT).await?.check("marking the Python package complete")?;
        }
        *ready = true;
        Ok(())
    }

    /// Run the agent on the host (`remote.py <args>`): its JSON answer. After a failure the package is checked again
    /// (a host that was set up anew under the same alias has none)
    async fn agent(&self, args: &[String]) -> Result<Value> {
        self.agent_input(args, None).await
    }

    /// `agent` with `input` on its stdin
    async fn agent_input(&self, args: &[String], input: Option<&[u8]>) -> Result<Value> {
        self.ensure_agent().await?;
        let mut argv = vec!["python3".to_string(), self.agent_path()];
        argv.extend(args.iter().cloned());
        let what = args.first().map_or("", String::as_str);
        let answer = async {
            let (out, stdout) = self.host().await?.run_input(&argv, input, AGENT_TIMEOUT).await?;
            out.check(&format!("remote.py {what} on {}", self.alias))?;
            let stdout = String::from_utf8_lossy(&stdout);
            serde_json::from_str(stdout.trim()).with_context(|| format!("remote.py {what} on {}: {}", self.alias, stdout.trim()))
        };
        let answer = answer.await;
        if answer.is_err() {
            *self.agent_ready.lock().await = false;
        }
        answer
    }

    /// The host's status (`remote.py status`) for every run directory polled lately, taken at `since` or later: the
    /// polls of one tick share one. A failure marks the host unreachable
    async fn status(&self, since: f64) -> Result<Value> {
        let _one = self.status_lock.lock().await;
        let dirs: Vec<String> = {
            let mut w = self.watch();
            if let Some((at, v)) = &w.last {
                if *at >= since && w.dirs.keys().all(|d| v["dirs"].get(d).is_some()) {
                    return Ok(v.clone());
                }
            }
            let t = self.now();
            w.dirs.retain(|_, at| t - *at < WATCHED_FOR);
            let mut dirs: Vec<String> = w.dirs.keys().cloned().collect();
            dirs.sort();
            dirs
        };
        let polled = format!("{}/.expmgr-polled", self.workdir);
        let mut args = vec!["status".to_string(), "--disk".into(), self.workdir.clone(), "--polled".into(), polled, "--scopes".into(), self.secrets_dir()];
        args.extend(dirs.into_iter().flat_map(|d| ["--dir".to_string(), d]));
        let asked = self.now();
        // The backoff's wait, and a colab session that is gone (no attempt: nothing is unreachable)
        self.host().await?;
        self.watch().attempts += 1;
        let answer = self.agent(&args).await;
        let mut w = self.watch();
        match &answer {
            Ok(v) => {
                w.last = Some((asked, v.clone()));
                if let Some(since) = w.backoff.succeeded() {
                    tracing::info!("host {} answers again (after {:.0} s)", self.alias, asked - since);
                }
            }
            // The session went away between the check above and the command: lost, not unreachable
            Err(err) if colab::session_missing(err) => {}
            Err(err) => {
                if w.backoff.failed(asked) {
                    tracing::warn!("host {} does not answer: {err:#} (asked again in {:.0} s, then less often)", self.alias, w.backoff.wait(asked));
                } else {
                    tracing::debug!("host {} still does not answer: {err:#} (next attempt in {:.0} s)", self.alias, w.backoff.wait(asked));
                }
            }
        }
        answer
    }

    /// A run's state by the host's status
    fn state_of(id: &HostId, status: &Value) -> RunState {
        let d = &status["dirs"][&id.run_dir];
        if d["launched"] != true || d["pid"].as_i64() != Some(id.pid) {
            // No launch record, or another launch's: nothing of this one is known any more
            return RunState::Gone { exit: None };
        }
        if let Some(code) = d["exit_code"].as_i64() {
            return RunState::Gone { exit: Some(code as i32) };
        }
        let booted_since = status["boot_id"].as_str().is_some_and(|b| !id.boot_id.is_empty() && !same_boot(b, &id.boot_id));
        if booted_since || d["alive"] != true {
            return RunState::Gone { exit: None };
        }
        RunState::Alive
    }

    /// The local `run.log` grown to the host's size (by byte offset, in chunks): all of it, so that the end of a run
    /// that wrote much since the last sync (its traceback) is there before finalize
    async fn sync_log(&self, remote_log: &str, remote_bytes: u64, local_dir: &Path, chunk: u64) -> Result<()> {
        use tokio::io::AsyncWriteExt;
        let local = crate::app::run_log(local_dir);
        let mut have = std::fs::metadata(&local).map_or(0, |m| m.len());
        // The host's log starts at `base` of the local one (a new machine's: `continuity`)
        let base = continuity::log_base(local_dir);
        while have < base + remote_bytes {
            let n = (base + remote_bytes - have).min(chunk);
            let script = r#"tail -c "+$2" "$1" | head -c "$3""#;
            let argv: Vec<String> =
                ["sh", "-c", script, "sh", remote_log].iter().map(|s| s.to_string()).chain([(have.saturating_sub(base) + 1).to_string(), n.to_string()]).collect();
            let (out, bytes) = self.host().await?.run_raw(&argv, AGENT_TIMEOUT).await?;
            out.check("reading the run's log on the host")?;
            if bytes.is_empty() {
                // The log is shorter than the status said (replaced): the next status tells its size
                break;
            }
            // A tokio file writes in the background: flushed, so the next chunk's append comes after this one
            let mut file = tokio::fs::OpenOptions::new().create(true).append(true).open(&local).await?;
            file.write_all(&bytes).await?;
            file.flush().await?;
            have += bytes.len() as u64;
        }
        Ok(())
    }

    /// The run's store copied whole: a consistent snapshot on the host, brought into `.remote/` (rsync sends what
    /// changed), then copied and renamed into place, so that a reader always sees a complete file
    async fn sync_db(&self, run_dir: &str, local_dir: &Path) -> Result<()> {
        let snapshot = format!("{run_dir}/.expmgr-snapshot.db");
        self.agent(&["snapshot".into(), "--db".into(), format!("{run_dir}/metrics.db"), "--out".into(), snapshot.clone()]).await?;
        let mirror = local_dir.join(".remote").join("metrics.db");
        self.host().await?.pull(&snapshot, &mirror, None).await?;
        let (tmp, target) = (local_dir.join(".metrics.db.tmp"), local_dir.join("metrics.db"));
        // A store of some hundred MB: off the async threads. One without the run's history stays out
        let kept = tokio::task::spawn_blocking(move || -> Result<Option<String>> {
            if let Some(why) = continuity::store_regresses(&target, &mirror)? {
                return Ok(Some(why));
            }
            std::fs::copy(&mirror, &tmp)?;
            crate::files::rename_retrying(&tmp, &target)?;
            Ok(None)
        })
        .await??;
        match kept {
            Some(why) => Err(super::StoreKept(why).into()),
            None => Ok(()),
        }
    }

    /// The variables the launcher records as the run meta `executor` (A11), as far as the last check knows them
    fn meta_env(&self) -> Vec<(String, String)> {
        let mut env = vec![("EXPMGR_HOST_ALIAS".to_string(), self.alias.clone())];
        for (var, key) in [("EXPMGR_GPU_DRIVER", "driver"), ("EXPMGR_CUDA", "nvcc")] {
            if let Some(v) = self.checked[key].as_str() {
                env.push((var.into(), v.into()));
            }
        }
        env
    }
}

impl Executor for SshHost {
    fn id(&self) -> &str {
        &self.alias
    }

    fn runs_here(&self) -> bool {
        false
    }

    fn refuses_trainings(&self) -> Option<&'static str> {
        cfg!(windows).then_some(WINDOWS_SERVER)
    }

    fn placement(&self) -> Option<crate::adapter::Placement> {
        let devices = u32::try_from(self.gpus?).ok()?;
        Some(crate::adapter::Placement { accelerator: "gpu".into(), devices, nodes: 1 })
    }

    /// A colab host waits for its runtime (a session that does not run is never connected to)
    fn waiting(&self) -> BoxFuture<'_, Option<Waiting>> {
        Box::pin(async move {
            let colab = self.colab.as_ref()?;
            let (alias, session) = (&self.alias, &colab.session);
            let reason = match colab.listed().await {
                Ok(true) => return None,
                Ok(false) => format!("waiting for the colab session {session} of {alias}: start it with `expmgr host start {alias}`"),
                Err(e) => return Some(Waiting { reason: format!("waiting for the Colab CLI: {e:#}"), startable: false }),
            };
            Some(Waiting { reason, startable: true })
        })
    }

    fn start_runtime(&self) -> BoxFuture<'_, Result<bool>> {
        Box::pin(async move {
            match &self.colab {
                Some(colab) => colab.start().await,
                None => Ok(false),
            }
        })
    }

    fn release(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            match &self.colab {
                Some(_) => self.forget_secrets().await,
                None => Ok(()),
            }
        })
    }

    fn disconnect(&self) -> BoxFuture<'_, ()> {
        Box::pin(self.transport.disconnect())
    }

    fn prepare<'a>(&'a self, s: &'a LaunchSpec, log: &'a Path) -> BoxFuture<'a, Result<()>> {
        Box::pin(self.prepare_run(s, log))
    }

    /// Jobs on a host come with P5 of the remote plan
    fn spawn<'a>(&'a self, _p: &'a ProcSpec) -> BoxFuture<'a, Result<Handle>> {
        Box::pin(async move { bail!("host {}: jobs run on this machine only so far; start the job without a host", self.alias) })
    }

    fn launch<'a>(&'a self, _e: &'a Experiment, s: &'a LaunchSpec) -> BoxFuture<'a, Result<Handle>> {
        Box::pin(async move {
            let layout = self.layout(s).await?;
            let map = self.mapper(&layout, s);
            // Only what the manifest lets pass ([env].pass) goes along from here; the host's own login environment
            // (PATH, HOME, ...) is the base there
            let passed = s.proc.pass.iter().flatten().filter(|n| !crate::manifest::BASE_ENV.contains(&n.as_str()));
            let passed = passed.filter_map(|name| std::env::var(name).ok().map(|v| (name.clone(), v))).collect();
            let explicit = s.proc.env.iter().map(|(k, v)| (k.clone(), map.apply(v))).chain(self.credentials_env(s)).collect();
            let env = launch_env(passed, explicit, self.meta_env());
            let run = &layout.run;
            self.continue_log(&s.run_dir, run).await?;
            // The variables on stdin: their values (tokens of [env].pass) never on the host's command lines
            let mut args = vec!["launch".to_string(), "--cwd".into(), layout.code.clone(), "--log".into(), format!("{run}/run.log"), "--env-stdin".into(), "--".into()];
            args.extend(s.proc.argv.iter().map(|a| map.apply(a)));
            let env: serde_json::Map<String, Value> = env.into_iter().map(|(k, v)| (k, Value::String(v))).collect();
            let started = self.agent_input(&args, Some(&serde_json::to_vec(&env)?)).await?;
            let id = HostId {
                alias: self.alias.clone(),
                pid: started["pid"].as_i64().context("remote.py launch named no pid")?,
                boot_id: started["boot_id"].as_str().unwrap_or_default().to_string(),
                run_dir: run.clone(),
            };
            self.watch().dirs.insert(run.clone(), self.now());
            Handle::new(&self.alias, started["started"].as_f64().unwrap_or_else(now), id)
        })
    }

    /// From the launch record on the host, if a launch of this run wrote it at `since` or later
    fn adopt<'a>(&'a self, log: &'a Path, since: f64) -> BoxFuture<'a, Option<Handle>> {
        Box::pin(async move {
            let run_dir = self.remote_run_dir(log.parent()?).ok()?;
            let argv = ["cat".to_string(), format!("{run_dir}/.expmgr-launch.json")];
            let out = self.host().await.ok()?.run(&argv, AGENT_TIMEOUT).await.ok().filter(|o| o.ok)?;
            let record: Value = serde_json::from_str(&out.stdout).ok()?;
            let started = record["started"].as_f64().filter(|t| *t >= since - 2.0)?;
            let id = HostId { alias: self.alias.clone(), pid: record["pid"].as_i64()?, boot_id: record["boot_id"].as_str()?.into(), run_dir };
            Handle::new(&self.alias, started, id).ok()
        })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, Poll> {
        Box::pin(async move {
            let Ok(id) = h.id::<HostId>() else { return Poll::single(RunState::Gone { exit: None }) };
            let asked = self.now();
            self.watch().dirs.insert(id.run_dir.clone(), asked);
            // The other runs of this tick register their directories first, so that one status serves them all
            tokio::task::yield_now().await;
            Poll::single(match self.status(asked).await {
                // Every watched directory is in the status; one that is not is never taken for a lost run
                Ok(status) if status["dirs"].get(&id.run_dir).is_some() => Self::state_of(&id, &status),
                Ok(_) => RunState::Unreachable { since: asked },
                // The colab session is gone, and with its runtime the training
                Err(e) if colab::session_missing(&e) => RunState::Gone { exit: None },
                Err(_) => RunState::Unreachable { since: self.watch().backoff.since().unwrap_or(asked) },
            })
        })
    }

    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        Box::pin(self.send_signal(h, sig, true))
    }

    fn signal_main<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        Box::pin(self.send_signal(h, sig, false))
    }

    fn sync<'a>(&'a self, h: &'a Handle, local_dir: &'a Path) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            match self.sync_run(h, local_dir).await {
                // The runtime is gone with its files: what came last is all there is
                Err(e) if colab::session_missing(&e) => Ok(()),
                other => other,
            }
        })
    }

    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a crate::adapter::Checkpoints) -> BoxFuture<'a, Result<Vec<Ckpt>>> {
        Box::pin(async move {
            match self.list_checkpoints(h, rule).await {
                Err(e) if colab::session_missing(&e) => Ok(vec![]),
                other => other,
            }
        })
    }

    /// Copied into the same place of the local run directory (rsync sends only what changed), at the host's bandwidth
    fn fetch<'a>(&'a self, h: &'a Handle, rel: &'a str, local_dir: &'a Path) -> BoxFuture<'a, Result<PathBuf>> {
        Box::pin(async move {
            let id = h.id::<HostId>()?;
            let local = local_dir.join(rel);
            self.host().await?.pull(&format!("{}/{rel}", id.run_dir), &local, self.costs.bwlimit_kbps).await?;
            Ok(local)
        })
    }

    fn describe(&self, h: &Handle) -> String {
        h.id::<HostId>().map_or_else(|_| format!("{} (unknown process)", self.alias), |id| format!("{} pid {}", id.alias, id.pid))
    }
}

impl SshHost {
    /// The log by byte offset, and the store when its mtime changed (by the status of the poll just before)
    async fn sync_run(&self, h: &Handle, local_dir: &Path) -> Result<()> {
        let id = h.id::<HostId>()?;
        let known = self.watch().last.as_ref().map(|(_, v)| v["dirs"][&id.run_dir].clone()).filter(|d| d.is_object());
        let d = match known {
            Some(d) => d,
            None => self.status(self.now()).await?["dirs"][&id.run_dir].clone(),
        };
        self.sync_log(&format!("{}/run.log", id.run_dir), d["log_bytes"].as_u64().unwrap_or(0), local_dir, LOG_CHUNK).await?;
        let mut store = Ok(());
        if let Some(mtime) = d["db_mtime"].as_f64() {
            let copied = self.watch().copied.get(&id.run_dir) == Some(&mtime);
            if !copied || !local_dir.join("metrics.db").exists() {
                store = self.sync_db(&id.run_dir, local_dir).await;
                // A store kept here (`StoreKept`) is compared again only when the host's changes
                if store.as_ref().err().is_none_or(|e| e.is::<super::StoreKept>()) {
                    self.watch().copied.insert(id.run_dir.clone(), mtime);
                }
            }
        }
        let last = self.watch().last.clone();
        if let Some((_, status)) = last {
            self.renew_credentials(&status).await;
        }
        store
    }

    /// The run's checkpoint entries by the adapter's rule, listed on the host
    async fn list_checkpoints(&self, h: &Handle, rule: &crate::adapter::Checkpoints) -> Result<Vec<Ckpt>> {
        self.list_entries(&h.id::<HostId>()?.run_dir, rule).await
    }

    /// The checkpoint entries below `dir` on the host by the adapter's rule
    async fn list_entries(&self, dir: &str, rule: &crate::adapter::Checkpoints) -> Result<Vec<Ckpt>> {
        if rule.pattern.is_empty() {
            return Ok(vec![]);
        }
        let mut args = vec!["ckpts".to_string(), "--dir".into(), dir.to_string(), "--pattern".into(), rule.pattern.clone()];
        if rule.directory {
            args.push("--directories".into());
        }
        let listed = self.agent(&args).await?;
        let files: Vec<(String, u64, f64)> = listed["ckpts"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|c| Some((c["rel"].as_str()?.to_string(), c["bytes"].as_u64()?, c["mtime"].as_f64()?)))
            .collect();
        let names: HashSet<String> = files.iter().map(|f| f.0.clone()).collect();
        Ok(rule.entries(files, |entry, marker| names.contains(&format!("{entry}/{marker}"))))
    }

    /// A signal to the training's process group (with the supervisor, which records how it ended) or to it alone
    async fn send_signal(&self, h: &Handle, sig: Signal, group: bool) -> Result<bool> {
        let id = h.id::<HostId>()?;
        let name = sig.to_string().trim_start_matches("SIG").to_string();
        let mut args = vec!["stop".to_string(), "--pid".into(), id.pid.to_string(), "--signal".into(), name];
        if group {
            args.push("--group".into());
        }
        Ok(self.agent(&args).await?["sent"] == true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host that does not answer is asked 15 s after the first failure, then at doubling waits up to 5 min, however
    /// often the scheduler polls; the polls in between answer Unreachable since the first failure without asking
    #[tokio::test]
    async fn an_unreachable_host_is_asked_less_and_less_often() {
        let host = Host::bare("gone", "/w");
        let missing = std::env::temp_dir().join("expmgr-test-no-such-host-root");
        let local = LocalPaths { repo: missing.clone(), python: missing.clone(), pylib: missing.clone(), experiments: missing.clone() };
        let mut x = SshHost::new(&host, Transport::Local { root: missing }, local, Default::default());
        let t = std::sync::Arc::new(Mutex::new(0.0));
        let clock = t.clone();
        x.clock = std::sync::Arc::new(move || *clock.lock().unwrap());
        let handle = Handle::new("gone", 0.0, HostId { alias: "gone".into(), pid: 1, boot_id: "b".into(), run_dir: "/w/r".into() }).unwrap();
        let mut asked_at = vec![];
        for second in 1000..2000 {
            *t.lock().unwrap() = second as f64;
            let before = x.watch().attempts;
            let state = x.poll(&handle).await.state;
            assert_eq!(state, RunState::Unreachable { since: 1000.0 }, "at {second}");
            if x.watch().attempts > before {
                asked_at.push(second);
            }
        }
        assert_eq!(asked_at, [1000, 1015, 1045, 1105, 1225, 1465, 1765]);
    }

    fn local_host(root: &Path) -> SshHost {
        let host = Host::bare("h", "/w");
        let p = root.to_path_buf();
        let local = LocalPaths { repo: p.clone(), python: p.clone(), pylib: p.clone(), experiments: p.clone() };
        SshHost::new(&host, Transport::Local { root: p }, local, Default::default())
    }

    /// The launch's own variables and the run meta's win over one of the same name that `[env].pass` lets through
    #[test]
    fn explicit_variables_win_over_passed_ones() {
        let pairs = |p: &[(&str, &str)]| p.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>();
        let env = launch_env(
            pairs(&[("EXPMGR_RUN_DIR", "/ambient"), ("HF_TOKEN", "t"), ("EXPMGR_HOST_ALIAS", "ambient")]),
            pairs(&[("EXPMGR_RUN_DIR", "/w/run"), ("PYTHONPATH", "/w/code")]),
            pairs(&[("EXPMGR_HOST_ALIAS", "gpu1")]),
        );
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!((get("EXPMGR_RUN_DIR"), get("HF_TOKEN"), get("EXPMGR_HOST_ALIAS")), (Some("/w/run"), Some("t"), Some("gpu1")));
        assert_eq!(env.len(), 4, "one entry per name: {env:?}");
    }

    /// A log that grew by more than one chunk since the last sync comes whole, its end included
    #[tokio::test]
    async fn the_log_is_synced_to_its_end() {
        let dir = tempfile::tempdir().unwrap();
        let remote = dir.path().join("remote.log");
        let text = "line one\nline two\nTraceback: the end\n";
        std::fs::write(&remote, text).unwrap();
        let local = dir.path().join("run");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::write(crate::app::run_log(&local), &text[..5]).unwrap();
        let x = local_host(dir.path());
        // `Local` runs in its root: the log by its name there
        x.sync_log("remote.log", text.len() as u64, &local, 4).await.unwrap();
        assert_eq!(std::fs::read_to_string(crate::app::run_log(&local)).unwrap(), text);
    }

    /// The new log of a machine may have lines already (the start before this one): they come too, after the marker
    #[cfg(unix)]
    #[tokio::test]
    async fn a_new_log_on_the_host_is_synced_from_its_first_byte() {
        let dir = tempfile::tempdir().unwrap();
        let (run, local) = (dir.path().join("w/run"), dir.path().join("run"));
        std::fs::create_dir_all(&run).unwrap();
        std::fs::create_dir_all(&local).unwrap();
        std::fs::write(crate::app::run_log(&local), "the first machine's log, cut her").unwrap();
        let new = "second\nlog\n";
        std::fs::write(run.join("run.log"), new).unwrap();
        let (x, run) = (local_host(dir.path()), run.display().to_string());
        x.continue_log(&local, &run).await.unwrap();
        x.sync_log(&format!("{run}/run.log"), new.len() as u64, &local, 4).await.unwrap();
        let text = std::fs::read_to_string(crate::app::run_log(&local)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!((lines[0], &lines[2..]), ("the first machine's log, cut her", &["second", "log"][..]), "{text}");
        assert!(lines[1].contains("the run goes on in a new log"), "{text}");
    }

    /// A checkpoint that is a directory is uploaded whole for a resume, also after an upload that broke off
    #[cfg(unix)]
    #[tokio::test]
    async fn a_directory_checkpoint_is_uploaded() {
        let dir = tempfile::tempdir().unwrap();
        let (run, ckpt) = (dir.path().join("w/run"), dir.path().join("run/ckpt/step=3"));
        std::fs::create_dir_all(ckpt.join("shards")).unwrap();
        std::fs::create_dir_all(run.join(".expmgr-upload")).unwrap();
        std::fs::write(ckpt.join("meta"), "m").unwrap();
        std::fs::write(ckpt.join("shards/0"), "s0").unwrap();
        local_host(dir.path()).upload_checkpoint(&ckpt, &run.display().to_string(), "ckpt/step=3").await.unwrap();
        let there = run.join("ckpt/step=3");
        assert_eq!(std::fs::read_to_string(there.join("meta")).unwrap(), "m");
        assert_eq!(std::fs::read_to_string(there.join("shards/0")).unwrap(), "s0");
        assert!(!run.join(".expmgr-upload").exists());
    }

    #[test]
    fn boot_ids_of_linux_and_of_a_mac() {
        assert!(same_boot("3c8f1d2a-uuid", "3c8f1d2a-uuid"));
        assert!(!same_boot("3c8f1d2a-uuid", "9b1e-other"));
        assert!(same_boot("{ sec = 1795809441, usec = 5 } Thu", "{ sec = 1795809443, usec = 1 } Thu"), "a drift");
        assert!(!same_boot("{ sec = 1795809441, usec = 5 }", "{ sec = 1795900000, usec = 1 }"), "a reboot");
    }

    #[test]
    fn states_follow_the_strongest_evidence() {
        let id = HostId { alias: "h".into(), pid: 7, boot_id: "b1".into(), run_dir: "/w/r".into() };
        let status = |boot: &str, d: Value| serde_json::json!({"boot_id": boot, "dirs": {"/w/r": d}});
        let alive = serde_json::json!({"launched": true, "pid": 7, "alive": true, "exit_code": null});
        assert_eq!(SshHost::state_of(&id, &status("b1", alive.clone())), RunState::Alive);
        assert_eq!(SshHost::state_of(&id, &status("b2", alive.clone())), RunState::Gone { exit: None }, "a reboot");
        let ended = serde_json::json!({"launched": true, "pid": 7, "alive": false, "exit_code": 3});
        assert_eq!(SshHost::state_of(&id, &status("b2", ended)), RunState::Gone { exit: Some(3) }, "its exit before the reboot");
        let other = serde_json::json!({"launched": true, "pid": 8, "alive": true});
        assert_eq!(SshHost::state_of(&id, &status("b1", other)), RunState::Gone { exit: None }, "another launch's record");
        assert_eq!(SshHost::state_of(&id, &status("b1", serde_json::json!({"launched": false}))), RunState::Gone { exit: None });
    }
}
