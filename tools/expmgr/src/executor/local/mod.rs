//! This machine: each process runs under a waiter, detached from the server, that records its pid in `<log>.pid` and
//! its exit code in `<log>.exit`; the handle is the waiter's pid. On Unix the waiter is a shell in its own session
//! (`unix`), on Windows the expmgr binary itself (`expmgr __wait`, see `windows`). Adoption and polling are common.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::{BoxFuture, Ckpt, Executor, Handle, LaunchSpec, Poll, ProcSpec, RunState, Signal, exit_path};
use crate::db::{Experiment, now};
use crate::procs;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as sys;
#[cfg(windows)]
pub mod windows;
#[cfg(windows)]
use windows as sys;

/// What identifies a local process (the id of its `Handle`; the field names are those of stored handles): the waiter's
/// pid, and where its records are
#[derive(Debug, Default, Serialize, Deserialize)]
struct LocalId {
    pid: i64,
    /// The boot of the machine it was started in (a pid of an earlier boot is not the process); empty if unknown
    #[serde(default)]
    boot_id: String,
    /// A training's run directory (empty for a job)
    #[serde(default)]
    run_dir: String,
    log: String,
}

pub struct LocalExecutor {
    /// Wrap processes that keep the machine awake in `caffeinate -i -s` (macOS)
    caffeinate: bool,
}

impl LocalExecutor {
    pub fn new(caffeinate: bool) -> Self {
        Self { caffeinate }
    }
}

/// This boot of the machine (whole seconds of its boot time); empty if unknown
fn boot_id() -> String {
    procs::boot_time().map(|t| format!("{t:.0}")).unwrap_or_default()
}

/// Whether a boot id recorded at spawn names the current boot. Compared with a tolerance: macOS derives its boot
/// time from the clock and the uptime, which can move it by a little (e.g. across sleep), and an exact match of the
/// rounded seconds would then close a live training as interrupted. A real reboot moves it by far more.
fn same_boot(recorded: &str, current: Option<f64>) -> bool {
    const TOLERANCE_S: f64 = 60.0;
    match (recorded.parse::<f64>(), current) {
        (Ok(recorded), Some(current)) => (recorded - current).abs() <= TOLERANCE_S,
        // Not recorded, or the boot time is unknown now: no evidence of a reboot
        _ => true,
    }
}

/// The exit code a waiter recorded
pub fn read_exit(log: &Path) -> Option<i32> {
    std::fs::read_to_string(exit_path(log)).ok()?.trim().parse().ok()
}

pub(crate) fn pid_path(log: &Path) -> std::path::PathBuf {
    let mut p = log.as_os_str().to_owned();
    p.push(".pid");
    p.into()
}

pub(crate) fn waiter_path(log: &Path) -> std::path::PathBuf {
    let mut p = log.as_os_str().to_owned();
    p.push(".waiter");
    p.into()
}

/// The pids a waiter recorded: (the process, its process group)
pub(crate) fn read_pids(log: &Path) -> Option<(i64, i64)> {
    let text = std::fs::read_to_string(pid_path(log)).ok()?;
    let mut it = text.split_whitespace().map(|x| x.parse::<i64>().ok());
    Some((it.next()??, it.next()??))
}

impl Executor for LocalExecutor {
    fn id(&self) -> &str {
        "local"
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, Result<Handle>> {
        Box::pin(async move {
            anyhow::ensure!(!p.argv.is_empty(), "the process has no command line (an empty argv): check the manifest entry that defines it");
            // A record of an earlier run with the same log (a resume appends to it)
            let _ = std::fs::remove_file(exit_path(&p.log));
            let _ = std::fs::remove_file(pid_path(&p.log));
            let _ = std::fs::remove_file(waiter_path(&p.log));
            let mut argv: Vec<String> = vec![];
            if p.keep_awake && self.caffeinate {
                argv.extend(["/usr/bin/caffeinate", "-i", "-s"].map(String::from));
            }
            argv.extend(p.argv.iter().cloned());
            let pid = sys::spawn(p, &argv).await?;
            Handle::new(self.id(), now(), LocalId { pid, boot_id: boot_id(), run_dir: String::new(), log: p.log.display().to_string() })
        })
    }

    fn launch<'a>(&'a self, _e: &'a Experiment, s: &'a LaunchSpec) -> BoxFuture<'a, Result<Handle>> {
        Box::pin(async move {
            let h = self.spawn(&s.proc).await?;
            let id = LocalId { run_dir: s.run_dir.display().to_string(), ..h.id()? };
            Handle::new(self.id(), h.started, id)
        })
    }

    fn adopt<'a>(&'a self, log: &'a Path, since: f64) -> BoxFuture<'a, Option<Handle>> {
        // Coarse filesystems (1 s mtime) and Linux kernel mtime ticks (trailing CLOCK_REALTIME by several ms) can
        // stamp `.waiter` slightly earlier than `since`
        const MTIME_SLACK_S: f64 = 2.0;
        Box::pin(async move {
            let file = waiter_path(log);
            let started = std::fs::metadata(&file).ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs_f64();
            // Written by a spawn of this launch, not left over from an earlier run with the same log
            if started < (since - MTIME_SLACK_S).max(0.0) {
                return None;
            }
            let pid = std::fs::read_to_string(&file).ok()?.trim().parse().ok()?;
            let run_dir = log.parent().map(|d| d.display().to_string()).unwrap_or_default();
            Handle::new(self.id(), started, LocalId { pid, boot_id: boot_id(), run_dir, log: log.display().to_string() }).ok()
        })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, Poll> {
        Box::pin(async move {
            let Ok(id) = h.id::<LocalId>() else { return Poll::single(RunState::Gone { exit: None }) };
            let same_boot = same_boot(&id.boot_id, procs::boot_time());
            Poll::single(if same_boot && procs::training_alive(Some(id.pid), Some(h.started)) {
                RunState::Alive
            } else {
                RunState::Gone { exit: read_exit(Path::new(&id.log)) }
            })
        })
    }

    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        Box::pin(async move { sys::signal(&h.id()?, h.started, sig).await })
    }

    fn signal_main<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        Box::pin(async move { sys::signal_main(&h.id()?, h.started, sig).await })
    }

    /// The run writes into its local directory already
    fn sync<'a>(&'a self, _h: &'a Handle, _local_dir: &'a Path) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a crate::adapter::Checkpoints) -> BoxFuture<'a, Result<Vec<Ckpt>>> {
        Box::pin(async move {
            let (run_dir, rule) = (PathBuf::from(h.id::<LocalId>()?.run_dir), rule.clone());
            // A directory walk: off the async threads
            Ok(tokio::task::spawn_blocking(move || rule.list(&run_dir)).await?)
        })
    }

    /// The entry is in the run directory already, which is `local_dir`
    fn fetch<'a>(&'a self, _h: &'a Handle, rel: &'a str, local_dir: &'a Path) -> BoxFuture<'a, Result<PathBuf>> {
        Box::pin(async move { Ok(local_dir.join(rel)) })
    }

    fn describe(&self, h: &Handle) -> String {
        h.id::<LocalId>().map_or_else(|_| "unknown process".into(), |id| format!("pid {}", id.pid))
    }

    /// Recognised by their process group (on Windows: the waiter they run under), led by the handle's pid
    fn external_processes(&self, ours: &[Handle], m: &crate::manifest::Manifest) -> Vec<procs::TrainingProcess> {
        let ours: std::collections::HashSet<i64> =
            ours.iter().filter_map(|h| h.id::<LocalId>().ok()).map(|id| procs::pgid_of(id.pid)).collect();
        procs::training_processes(m).into_iter().filter(|p| !ours.contains(&p.pgid)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) async fn wait_gone(ex: &LocalExecutor, h: &Handle) -> Option<i32> {
        for _ in 0..200 {
            if let RunState::Gone { exit } = ex.poll(h).await.state {
                return exit;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("still alive");
    }

    /// Until the process wrote `ready` into its log (false if it ended first)
    #[cfg_attr(unix, allow(dead_code))]
    pub(super) async fn wait_ready(ex: &LocalExecutor, h: &Handle) -> bool {
        let log = h.id::<LocalId>().unwrap().log;
        for _ in 0..200 {
            if std::fs::read_to_string(&log).unwrap_or_default().contains("ready") {
                return true;
            }
            if matches!(ex.poll(h).await.state, RunState::Gone { .. }) {
                return false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        false
    }

    /// The waiter shell: detached, exit codes of signals (128 + n), Python's SIGINT and SIGQUIT dispositions
    #[cfg(unix)]
    mod unix {
        use super::*;

        fn spec(dir: &Path, script: &str) -> ProcSpec {
            ProcSpec {
                argv: ["/bin/sh", "-c", script].map(String::from).into(),
                cwd: dir.to_path_buf(),
                env: vec![("TOY".into(), "x".into())],
                pass: None,
                log: dir.join("run.log"),
                keep_awake: false,
            }
        }

        #[tokio::test]
        async fn exit_code_is_recorded_and_read_by_a_new_executor() {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("run.log.exit"), "0\n").unwrap();
            let h = LocalExecutor::new(false).spawn(&spec(dir.path(), "sleep 0.3; echo \"out $TOY\"; exit 7")).await.unwrap();
            assert!(!dir.path().join("run.log.exit").exists(), "the record of an earlier run is removed");
            // Detached: re-parented (not a child of this process)
            let ppid = std::process::Command::new("ps").args(["-o", "ppid=", "-p", &h.id::<LocalId>().unwrap().pid.to_string()]).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&ppid.stdout).trim(), "1");
            // As after a restart of the server: another executor, the stored handle
            let stored: Handle = serde_json::from_str(&serde_json::to_string(&h).unwrap()).unwrap();
            assert_eq!(wait_gone(&LocalExecutor::new(false), &stored).await, Some(7));
            assert_eq!(std::fs::read_to_string(dir.path().join("run.log")).unwrap(), "out x\n");
        }

        #[tokio::test]
        async fn term_stops_the_process_and_kill_loses_the_exit_code() {
            let dir = tempfile::tempdir().unwrap();
            let ex = LocalExecutor::new(false);
            let h = ex.spawn(&spec(dir.path(), "sleep 30")).await.unwrap();
            assert_eq!(ex.poll(&h).await, Poll::single(RunState::Alive), "one member, alive");
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(ex.signal(&h, Signal::Term).await.unwrap());
            assert_eq!(wait_gone(&ex, &h).await, Some(Signal::Term.exit_code()));

            let h = ex.spawn(&spec(dir.path(), "sleep 30")).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            ex.signal(&h, Signal::Kill).await.unwrap();
            assert_eq!(wait_gone(&ex, &h).await, None);
            // A process of an earlier boot is gone, whatever runs under its pid now
            let id = LocalId { boot_id: "1".into(), pid: std::process::id() as i64, ..h.id().unwrap() };
            let earlier = Handle::new("local", h.started, id).unwrap();
            assert!(matches!(ex.poll(&earlier).await.state, RunState::Gone { .. }));
        }

        #[tokio::test]
        async fn sigint_reaches_python_child_and_waiter_records_exit() {
            let dir = tempfile::tempdir().unwrap();
            let ex = LocalExecutor::new(false);
            let script = r#"
    import signal, sys, time
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, f"SIGINT={signal.getsignal(signal.SIGINT)!r}"
    assert signal.getsignal(signal.SIGQUIT) == signal.SIG_DFL, f"SIGQUIT={signal.getsignal(signal.SIGQUIT)!r}"
    print("ready", flush=True)
    try:
        time.sleep(30)
    except KeyboardInterrupt:
        sys.exit(42)
    "#;
            let py_spec = ProcSpec {
                argv: vec![crate::procs::tests::test_python(), "-c".into(), script.into()],
                cwd: dir.path().to_path_buf(),
                env: vec![],
                pass: None,
                log: dir.path().join("run.log"),
                keep_awake: false,
            };
            let h = ex.spawn(&py_spec).await.unwrap();
            let mut ready = false;
            for _ in 0..100 {
                if std::fs::read_to_string(dir.path().join("run.log")).unwrap_or_default().contains("ready") {
                    ready = true;
                    break;
                }
                if matches!(ex.poll(&h).await.state, RunState::Gone { .. }) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            let log = std::fs::read_to_string(dir.path().join("run.log")).unwrap_or_default();
            assert!(ready, "python did not reach ready (SIGINT/SIGQUIT disposition broken?):\n{log}");
            assert!(ex.signal(&h, Signal::Int).await.unwrap());
            assert_eq!(wait_gone(&ex, &h).await, Some(42), "python did not exit cleanly on KeyboardInterrupt");

            // A child with default SIGINT disposition also dies on SIGINT and the waiter still records 128 + SIGINT
            let h = ex.spawn(&spec(dir.path(), "sleep 30")).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(ex.signal(&h, Signal::Int).await.unwrap());
            assert_eq!(wait_gone(&ex, &h).await, Some(Signal::Int.exit_code()));
        }
    }

    #[test]
    fn boot_ids_match_with_a_tolerance() {
        assert!(super::same_boot("1795809442", Some(1795809441.7)));
        assert!(super::same_boot("1795809441", Some(1795809443.2)), "a shift of a few seconds is the same boot");
        assert!(!super::same_boot("1795809441", Some(1795900000.0)), "a reboot");
        assert!(super::same_boot("", Some(1795809441.0)), "not recorded");
        assert!(super::same_boot("1795809441", None), "unknown now");
    }

    #[tokio::test]
    async fn checkpoints_are_listed_relative_to_the_run() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("lightning_logs/version_0/checkpoints")).unwrap();
        std::fs::write(dir.path().join("lightning_logs/version_0/checkpoints/last.ckpt"), "abc").unwrap();
        std::fs::write(dir.path().join("run.log"), "").unwrap();
        let h = Handle::new("local", 0.0, LocalId { run_dir: dir.path().display().to_string(), ..Default::default() }).unwrap();
        let rule = crate::adapter::Adapter::defaults(crate::adapter::Kind::LightningCli).checkpoints;
        let c = LocalExecutor::new(false).checkpoints(&h, &rule).await.unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].rel.as_str(), c[0].bytes), ("lightning_logs/version_0/checkpoints/last.ckpt", 3));
    }

    /// A handle as servers stored it before handles were opaque (`experiments.executor_state` of a live DB)
    #[tokio::test]
    async fn handles_stored_before_they_were_opaque_still_work() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("run.log");
        std::fs::write(exit_path(&log), "7\n").unwrap();
        let stored = serde_json::json!({"executor": "local", "pid": 2147483000_i64, "boot_id": "1795809442",
            "started": 1797000000.5, "run_dir": dir.path().display().to_string(), "log": log.display().to_string()});
        let h: Handle = serde_json::from_value(stored.clone()).unwrap();
        assert_eq!((h.executor.as_str(), h.started), ("local", 1797000000.5));
        let ex = LocalExecutor::new(false);
        assert_eq!(ex.describe(&h), "pid 2147483000");
        assert_eq!(ex.poll(&h).await.state, RunState::Gone { exit: Some(7) }, "its exit file is read by the stored log");
        assert_eq!(serde_json::to_value(&h).unwrap(), stored, "stored again in the same shape");
        // Rows of the first handles had no boot id or run dir
        let h: Handle = serde_json::from_str(r#"{"executor":"local","pid":1,"started":1.0,"log":"/x/run.log"}"#).unwrap();
        assert_eq!(h.id::<LocalId>().unwrap().run_dir, "");
    }

    #[tokio::test]
    async fn adopt_tolerates_coarse_mtime_and_rejects_stale_files() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("run.log");
        let waiter = super::waiter_path(&log);
        std::fs::write(&waiter, "12345\n").unwrap();
        let mtime = std::fs::metadata(&waiter)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let ex = LocalExecutor::new(false);
        // Coarse filesystem / kernel mtime tick slightly behind `since`: still adopted
        let adopted = ex.adopt(&log, mtime + 0.5).await;
        assert_eq!(adopted.map(|h| h.id::<LocalId>().unwrap().pid), Some(12345), "coarse mtime should be adopted");
        // Truly stale pre-launch waiter file: rejected
        assert!(ex.adopt(&log, mtime + 5.0).await.is_none(), "stale waiter file must be rejected");
        assert!(ex.adopt(&log, f64::INFINITY).await.is_none(), "unknown since must not adopt");
    }
}
