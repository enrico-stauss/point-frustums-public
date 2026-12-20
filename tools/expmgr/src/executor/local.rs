//! This machine: processes started in their own session through `sh`, re-parented to launchd/init, polled by pid.

use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use anyhow::{Context, Result};

use super::{BoxFuture, Ckpt, Executor, Handle, ProcSpec, RunState, Signal, exit_path};
use crate::db::now;
use crate::procs;

/// The waiter shell runs in its own session, already reparented to init/launchd by `detach_waiter` (never via `&` in a
/// non-interactive shell, which POSIX requires to set SIGINT and SIGQUIT to SIG_IGN, breaking Python's
/// `KeyboardInterrupt` on `expmgr stop`). Trapping with a no-op handler (`:`) rather than `SIG_IGN` (`''`) keeps the
/// waiter alive across group signals while letting the kernel reset the child's dispositions to SIG_DFL on exec. The
/// foreground sub-shell records the child's pid and the waiter's process group (`$$`) in `<log>.pid` before `exec "$@"`,
/// so a cancel can signal the process alone first and lingering workers can still be signalled by group after the waiter
/// ends. Once the child exits, the waiter ignores INT/QUIT/TERM/HUP while writing `<log>.exit` atomically; KILL ends
/// both, and the end is then unknown, as after a crash.
const WRAPPER: &str = concat!(
    r#"trap ':' INT QUIT TERM HUP; "#,
    r#"/bin/sh -c 'echo "$$ $1" >"$EXPMGR_LOG.pid"; shift; exec "$@" </dev/null >>"$EXPMGR_LOG" 2>&1' sh "$$" "$@"; "#,
    r#"c=$?; trap '' INT QUIT TERM HUP; "#,
    r#"echo "$c" >"$EXPMGR_LOG.exit.tmp" && /bin/mv -f "$EXPMGR_LOG.exit.tmp" "$EXPMGR_LOG.exit""#,
);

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

fn pid_path(log: &Path) -> std::path::PathBuf {
    let mut p = log.as_os_str().to_owned();
    p.push(".pid");
    p.into()
}

fn waiter_path(log: &Path) -> std::path::PathBuf {
    let mut p = log.as_os_str().to_owned();
    p.push(".waiter");
    p.into()
}

/// The pids a waiter recorded: (the process, its process group)
fn read_pids(log: &Path) -> Option<(i64, i64)> {
    let text = std::fs::read_to_string(pid_path(log)).ok()?;
    let mut it = text.split_whitespace().map(|x| x.parse::<i64>().ok());
    Some((it.next()??, it.next()??))
}

/// Format a positive pid as `<digits>\n` into `buf` without allocating (async-signal-safe, for `pre_exec`)
fn format_pid(mut pid: i64, buf: &mut [u8; 32]) -> &[u8] {
    let mut i = buf.len() - 1;
    buf[i] = b'\n';
    while pid > 0 {
        i -= 1;
        buf[i] = b'0' + (pid % 10) as u8;
        pid /= 10;
    }
    &buf[i..]
}

/// Write `buf` to `fd`, retrying on EINTR (async-signal-safe, for `pre_exec`)
fn write_all_fd(fd: libc::c_int, mut buf: &[u8]) {
    while !buf.is_empty() {
        // SAFETY: `buf` is valid for `buf.len()` bytes; `write(2)` is async-signal-safe
        let n = unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) };
        if n > 0 {
            buf = &buf[n as usize..];
        } else if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        } else {
            break;
        }
    }
}

/// Double-fork in `pre_exec` so the waiter is reparented to init/launchd in its own session without a shell `&` (which
/// would set SIGINT/SIGQUIT to SIG_IGN). The intermediate child records the waiter's pid in `<log>.waiter` (for
/// `adopt`), reports it on stdout, and exits; the waiter closes its copies of the server's pipes via `/dev/null` and
/// resets stop signals to SIG_DFL before `Command` execs `/bin/sh`.
unsafe fn detach_waiter(waiter_file: &CStr) -> std::io::Result<()> {
    // SAFETY: called inside `Command::pre_exec`; every syscall below is POSIX async-signal-safe
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if pid > 0 {
        let mut buf = [0u8; 32];
        let line = format_pid(i64::from(pid), &mut buf);
        let fd = unsafe {
            libc::open(waiter_file.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC, 0o666 as libc::c_int)
        };
        if fd >= 0 {
            write_all_fd(fd, line);
            unsafe { libc::close(fd) };
        }
        write_all_fd(libc::STDOUT_FILENO, line);
        // After `_exit(0)`, the grandchild still holds Rust's CLOEXEC error pipe until it execs `/bin/sh`: if that
        // exec fails, `spawn()` returns an error even though `<log>.waiter` and the pid on stdout were already written.
        unsafe { libc::_exit(0) };
    }
    // Waiter (grandchild): new session and process group (pgid == sid == pid), detached from the server's pipes
    if unsafe { libc::setsid() } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let devnull = unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_RDWR) };
    if devnull < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if unsafe { libc::dup2(devnull, libc::STDOUT_FILENO) } < 0 || unsafe { libc::dup2(devnull, libc::STDERR_FILENO) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if devnull > libc::STDERR_FILENO {
        unsafe { libc::close(devnull) };
    }
    for sig in [libc::SIGINT, libc::SIGQUIT, libc::SIGTERM, libc::SIGHUP] {
        unsafe { libc::signal(sig, libc::SIG_DFL) };
    }
    Ok(())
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
            let waiter = waiter_path(&p.log);
            let _ = std::fs::remove_file(&waiter);
            let waiter_cstr = CString::new(waiter.as_os_str().as_bytes()).context("waiter path contains NUL")?;
            let mut argv: Vec<String> = vec![];
            if p.keep_awake && self.caffeinate {
                argv.extend(["/usr/bin/caffeinate", "-i", "-s"].map(String::from));
            }
            argv.extend(p.argv.iter().cloned());
            let mut cmd = tokio::process::Command::new("/bin/sh");
            cmd.arg("-c")
                .arg(WRAPPER)
                .arg("sh")
                .args(&argv)
                .current_dir(&p.cwd)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            procs::restrict_env(&mut cmd, p.pass.as_deref());
            cmd.env("EXPMGR_LOG", &p.log);
            for (k, v) in &p.env {
                cmd.env(k, v);
            }
            // SAFETY: `detach_waiter` calls only POSIX async-signal-safe syscalls before exec
            unsafe {
                cmd.pre_exec(move || detach_waiter(&waiter_cstr));
            }
            let out = cmd.output().await.context("spawn the process")?;
            let pid: i64 = String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse()
                .with_context(|| format!("no pid from the launcher shell: {}", String::from_utf8_lossy(&out.stderr)))?;
            Ok(Handle {
                executor: self.id().into(),
                pid,
                boot_id: boot_id(),
                started: now(),
                run_dir: String::new(),
                log: p.log.display().to_string(),
            })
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
            Some(Handle { executor: self.id().into(), pid, boot_id: boot_id(), started, run_dir, log: log.display().to_string() })
        })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, RunState> {
        Box::pin(async move {
            let same_boot = same_boot(&h.boot_id, procs::boot_time());
            if same_boot && procs::training_alive(Some(h.pid), Some(h.started)) {
                RunState::Alive
            } else {
                RunState::Gone { exit: read_exit(Path::new(&h.log)) }
            }
        })
    }

    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        let sig = sig.number();
        Box::pin(async move {
            if procs::alive(h.pid) {
                return Ok(procs::signal_tree(h.pid, sig));
            }
            // The waiter ended: what is left of the group (e.g. workers that outlived the process)
            Ok(read_pids(Path::new(&h.log)).is_some_and(|(_, group)| group > 1 && procs::signal_group(group, sig)))
        })
    }

    fn signal_main<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, Result<bool>> {
        Box::pin(async move {
            match read_pids(Path::new(&h.log)) {
                // SAFETY: plain kill(2) on the recorded pid, which the waiter still holds (no reuse while it waits)
                Some((main, _)) if procs::alive(h.pid) => Ok(unsafe { libc::kill(main as libc::pid_t, sig.number()) } == 0),
                _ => self.signal(h, sig).await,
            }
        })
    }

    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a crate::adapter::Checkpoints) -> BoxFuture<'a, Result<Vec<Ckpt>>> {
        Box::pin(async move { Ok(rule.list(Path::new(&h.run_dir))) })
    }
}

#[cfg(test)]
mod tests {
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

    async fn wait_gone(ex: &LocalExecutor, h: &Handle) -> Option<i32> {
        for _ in 0..100 {
            if let RunState::Gone { exit } = ex.poll(h).await {
                return exit;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("still alive");
    }

    #[tokio::test]
    async fn exit_code_is_recorded_and_read_by_a_new_executor() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("run.log.exit"), "0\n").unwrap();
        let h = LocalExecutor::new(false).spawn(&spec(dir.path(), "sleep 0.3; echo \"out $TOY\"; exit 7")).await.unwrap();
        assert!(!dir.path().join("run.log.exit").exists(), "the record of an earlier run is removed");
        // Detached: re-parented (not a child of this process)
        let ppid = std::process::Command::new("ps").args(["-o", "ppid=", "-p", &h.pid.to_string()]).output().unwrap();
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
        assert_eq!(ex.poll(&h).await, RunState::Alive);
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(ex.signal(&h, Signal::Term).await.unwrap());
        assert_eq!(wait_gone(&ex, &h).await, Some(Signal::Term.exit_code()));

        let h = ex.spawn(&spec(dir.path(), "sleep 30")).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        ex.signal(&h, Signal::Kill).await.unwrap();
        assert_eq!(wait_gone(&ex, &h).await, None);
        // A process of an earlier boot is gone, whatever runs under its pid now
        let earlier = Handle { boot_id: "1".into(), pid: std::process::id() as i64, ..h };
        assert!(matches!(ex.poll(&earlier).await, RunState::Gone { .. }));
    }

    fn test_python() -> String {
        std::env::var("EXPMGR_TEST_PYTHON").unwrap_or_else(|_| {
            crate::settings::main_checkout(Path::new(env!("CARGO_MANIFEST_DIR")))
                .ok()
                .map(|root| root.join(".venv/bin/python"))
                .filter(|p| p.exists())
                .map_or_else(|| "python3".into(), |p| p.display().to_string())
        })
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
            argv: vec![test_python(), "-c".into(), script.into()],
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
            if matches!(ex.poll(&h).await, RunState::Gone { .. }) {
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
        let h = Handle {
            executor: "local".into(),
            pid: 0,
            boot_id: String::new(),
            started: 0.0,
            run_dir: dir.path().display().to_string(),
            log: String::new(),
        };
        let rule = crate::adapter::Adapter::defaults(crate::adapter::Kind::LightningCli).checkpoints;
        let c = LocalExecutor::new(false).checkpoints(&h, &rule).await.unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].rel.as_str(), c[0].bytes), ("lightning_logs/version_0/checkpoints/last.ckpt", 3));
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
        assert_eq!(adopted.as_ref().map(|h| h.pid), Some(12345), "coarse mtime should be adopted");
        // Truly stale pre-launch waiter file: rejected
        assert!(ex.adopt(&log, mtime + 5.0).await.is_none(), "stale waiter file must be rejected");
        assert!(ex.adopt(&log, f64::INFINITY).await.is_none(), "unknown since must not adopt");
    }
}
