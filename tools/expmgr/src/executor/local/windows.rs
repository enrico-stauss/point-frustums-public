//! The local executor on Windows. Windows has no fork, sessions or process-group signals, so the waiter is the expmgr
//! binary itself (`expmgr __wait <log> -- argv...`), started detached from the server:
//!
//! - **Detach.** The waiter starts in a new process group with a console of its own that has no window
//!   (`CREATE_NO_WINDOW`; not `DETACHED_PROCESS`, which would give every console child a visible console of its own and
//!   leave no console to send a break through), and breaks away from the server's job object where that is allowed, so
//!   that it outlives the server. It records its pid in `<log>.waiter`, starts the process in a new process group (on
//!   its console, output appended to the log), records `<child> <child>` (pid and process group) in `<log>.pid`, and
//!   `<log>.exit` atomically when the process ends: the files of the Unix waiter, so adoption and polling are common.
//! - **Int, Term, Hup** are a console break (`CTRL_BREAK_EVENT`) to the process's group, sent by a helper
//!   (`expmgr __break <console pid> <group>`) that attaches to the waiter's console: a break reaches only processes of
//!   the sender's console, and attaching would detach the server from its own. Python receives it as `SIGBREAK`
//!   (`expmgr.interrupt_on_break` makes that a KeyboardInterrupt); the waiter ignores console events.
//! - **Kill** terminates the waiter's job object (`Local\expmgr-job-<waiter pid>`): the process, everything it started
//!   and the waiter, which then records no exit code, as a SIGKILL of the group on Unix.

use std::ffi::OsString;
use std::io::{Seek as _, Write as _};
use std::os::windows::process::CommandExt as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use windows_sys::Win32::Foundation::TRUE;
use windows_sys::Win32::System::Console::{AttachConsole, CTRL_BREAK_EVENT, FreeConsole, GenerateConsoleCtrlEvent, SetConsoleCtrlHandler};
use windows_sys::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW, OpenJobObjectW, TerminateJobObject};
use windows_sys::Win32::System::Threading::{
    CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, GetCurrentProcess, PROCESS_TERMINATE, TerminateProcess,
};

use super::{LocalId, pid_path, read_pids, waiter_path};
use crate::executor::{ProcSpec, Signal, exit_path};
use crate::procs::{self, windows::Owned, windows::wide};

/// The hidden subcommand that waits for a process
pub const WAIT: &str = "__wait";
/// The hidden subcommand that sends a console break to a process group
pub const BREAK: &str = "__break";
/// The access right that `TerminateJobObject` needs (JOB_OBJECT_TERMINATE)
const JOB_OBJECT_TERMINATE: u32 = 0x0008;
const ERROR_ACCESS_DENIED: i32 = 5;

/// The expmgr binary, which serves as the waiter and the break helper. Under `cargo test` this program is a test
/// harness below the target directory, and the binary cargo builds for the integration tests lies in one of its
/// ancestors (`target/<profile>/expmgr.exe`)
pub fn expmgr_exe() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("the path of this program")?;
    if exe.file_stem().is_some_and(|s| s.eq_ignore_ascii_case("expmgr")) {
        return Ok(exe);
    }
    exe.ancestors()
        .skip(1)
        .take(6)
        .map(|d| d.join("expmgr.exe"))
        .find(|p| p.is_file())
        .with_context(|| format!("no expmgr.exe near {}: build it (cargo build) to start processes", exe.display()))
}

/// Start the waiter detached; its pid once it recorded it
pub(super) async fn spawn(p: &ProcSpec, argv: &[String]) -> Result<i64> {
    let mut cmd = tokio::process::Command::new(expmgr_exe()?);
    cmd.arg(WAIT)
        .arg(&p.log)
        .arg("--")
        .args(argv)
        .current_dir(&p.cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    procs::restrict_env(&mut cmd, p.pass.as_deref());
    for (k, v) in &p.env {
        cmd.env(k, v);
    }
    let flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
    cmd.creation_flags(flags | CREATE_BREAKAWAY_FROM_JOB);
    let child = match cmd.spawn() {
        // The server's job (a CI runner, a terminal) does not allow breaking away: the waiter stays in it
        Err(e) if e.raw_os_error() == Some(ERROR_ACCESS_DENIED) => cmd.creation_flags(flags).spawn(),
        other => other,
    };
    let pid = i64::from(child.context("start the expmgr waiter")?.id().context("the waiter ended at once")?);
    // Adoption reads `.waiter`: return only once the waiter wrote it, as the Unix spawn does
    let waiter = waiter_path(&p.log);
    for _ in 0..200 {
        if std::fs::read_to_string(&waiter).ok().and_then(|t| t.trim().parse::<i64>().ok()) == Some(pid) {
            return Ok(pid);
        }
        if !procs::alive(pid) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    bail!("the expmgr waiter (pid {pid}) did not record itself in {}: see the log {}", waiter.display(), p.log.display())
}

/// The process recorded in `<log>.pid` while it runs (not a later process with its pid: created by the time the
/// waiter recorded it)
fn live_child(log: &Path) -> Option<i64> {
    let (child, _) = read_pids(log)?;
    let recorded = crate::files::mtime(&std::fs::metadata(pid_path(log)).ok()?);
    (procs::alive(child) && procs::windows::started_by(child, recorded)).then_some(child)
}

fn job_name(waiter: i64) -> Vec<u16> {
    wide(format!("Local\\expmgr-job-{waiter}").as_ref())
}

/// End the waiter's job: the process tree and the waiter
fn terminate_job(waiter: i64) -> bool {
    // SAFETY: a NUL terminated name; a null handle is the error
    let job = unsafe { OpenJobObjectW(JOB_OBJECT_TERMINATE, 0, job_name(waiter).as_ptr()) };
    if job.is_null() {
        return false;
    }
    let job = Owned(job);
    // SAFETY: a job handle with JOB_OBJECT_TERMINATE
    unsafe { TerminateJobObject(job.0, Signal::Kill.exit_code() as u32) != 0 }
}

/// End one process (its exit code: that of a SIGKILL)
fn terminate(pid: i64) -> bool {
    let Some(p) = Owned::process(pid, PROCESS_TERMINATE) else { return false };
    // SAFETY: a process handle with PROCESS_TERMINATE
    unsafe { TerminateProcess(p.0, Signal::Kill.exit_code() as u32) != 0 }
}

/// A console break to `group`, through a helper attached to the console of `console`
async fn send_break(console: i64, group: i64) -> Result<bool> {
    let status = tokio::process::Command::new(expmgr_exe()?)
        .args([BREAK, &console.to_string(), &group.to_string()])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .await
        .context("start the expmgr break helper")?;
    Ok(status.success())
}

/// Kill: the job (else the process alone); the others: a console break to the process's group, through the waiter's
/// console (else, once the waiter ended, the process's own)
pub(super) async fn signal(h: &LocalId, started: f64, sig: Signal) -> Result<bool> {
    let log = Path::new(&h.log);
    let waiter = procs::training_alive(Some(h.pid), Some(started));
    let child = live_child(log);
    if sig == Signal::Kill {
        return Ok((waiter && terminate_job(h.pid)) || child.is_some_and(terminate));
    }
    let Some((_, group)) = read_pids(log) else { return Ok(false) };
    match (waiter, child) {
        (true, _) => send_break(h.pid, group).await,
        (false, Some(child)) => send_break(child, group).await,
        (false, None) => Ok(false),
    }
}

/// A break always reaches the whole group (the process's workers too); only Kill can take the process alone
pub(super) async fn signal_main(h: &LocalId, started: f64, sig: Signal) -> Result<bool> {
    match live_child(Path::new(&h.log)) {
        Some(child) if sig == Signal::Kill => Ok(terminate(child)),
        _ => signal(h, started, sig).await,
    }
}

/// The hidden subcommands of the binary; None if `args` names none
pub fn helper_main(args: &[OsString]) -> Option<i32> {
    match args.get(1)?.to_str()? {
        WAIT => Some(wait_main(&args[2..])),
        BREAK => Some(break_main(&args[2..])),
        _ => None,
    }
}

/// Write a file whole or not at all (the server polls it)
fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, text)?;
    // The server (or a virus scanner) may have the target open for a moment: the rename is tried again
    crate::files::rename_retrying(Path::new(&tmp), path)
}

unsafe extern "system" fn ignore_event(_event: u32) -> windows_sys::core::BOOL {
    TRUE
}

/// `__wait <log> -- argv...`: run the process, record its pid and exit code (see the module's description)
fn wait_main(args: &[OsString]) -> i32 {
    let [log, sep, argv @ ..] = args else { return 2 };
    if sep != "--" || argv.is_empty() {
        return 2;
    }
    let log = PathBuf::from(log);
    // SAFETY: a handler that returns TRUE for every console event: the waiter outlives breaks to its console
    unsafe { SetConsoleCtrlHandler(Some(ignore_event), TRUE) };
    // Held until the waiter ends; without it (e.g. no nested jobs) Kill falls back to the process alone
    let _job = own_job();
    if write_atomic(&waiter_path(&log), &format!("{}\n", std::process::id())).is_err() {
        return 1;
    }
    let code = run_child(&log, argv);
    match write_atomic(&exit_path(&log), &format!("{code}\n")) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

/// A job named after this process, with this process in it (its children follow it into the job)
fn own_job() -> Option<Owned> {
    // SAFETY: default security, a NUL terminated name; a null handle is the error
    let job = unsafe { CreateJobObjectW(std::ptr::null(), job_name(i64::from(std::process::id())).as_ptr()) };
    if job.is_null() {
        return None;
    }
    let job = Owned(job);
    // SAFETY: a job handle and the pseudo handle of this process
    (unsafe { AssignProcessToJobObject(job.0, GetCurrentProcess()) } != 0).then_some(job)
}

/// Run the process with its output appended to the log; its exit code (127 if it could not start, as a shell)
fn run_child(log: &Path, argv: &[OsString]) -> i32 {
    // Write access, not append-only: an append-only handle (FILE_APPEND_DATA without FILE_WRITE_DATA) makes the
    // writes of MSYS/Cygwin programs (Git's sh) fail. The waiter alone opens the log while the child runs.
    let Ok(mut out) = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(log) else { return 126 };
    if out.seek(std::io::SeekFrom::End(0)).is_err() {
        return 126;
    }
    let (Ok(stdout), Ok(stderr)) = (out.try_clone(), out.try_clone()) else { return 126 };
    let spawned = std::process::Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(std::process::Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .creation_flags(CREATE_NEW_PROCESS_GROUP)
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => {
            let _ = writeln!(out, "expmgr: cannot start {}: {e}", argv[0].to_string_lossy());
            return 127;
        }
    };
    let id = child.id();
    let _ = write_atomic(&pid_path(log), &format!("{id} {id}\n"));
    // Windows has no signal deaths: the code is the process's, or the one TerminateProcess gave
    child.wait().ok().and_then(|s| s.code()).unwrap_or(1)
}

/// `__break <console pid> <group>`: send a console break to a process group on the console of another process
fn break_main(args: &[OsString]) -> i32 {
    let parse = |a: Option<&OsString>| a.and_then(|a| a.to_str()?.parse::<u32>().ok());
    let (Some(console), Some(group)) = (parse(args.first()), parse(args.get(1))) else { return 2 };
    // SAFETY: console calls on this process only. SetConsoleCtrlHandler(NULL, TRUE) ignores CTRL_C only, not the
    // break; this process survives the break because it is not in the target group (the child started a group of its
    // own, CREATE_NEW_PROCESS_GROUP)
    unsafe {
        FreeConsole();
        if AttachConsole(console) == 0 {
            return 3;
        }
        SetConsoleCtrlHandler(None, TRUE);
        let sent = GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, group);
        FreeConsole();
        if sent != 0 { 0 } else { 4 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{Executor, Handle};
    use crate::executor::RunState;
    use crate::executor::local::LocalExecutor;
    use crate::executor::local::tests::{wait_gone, wait_ready};

    /// A Python fake training: its script after a line that makes a break a KeyboardInterrupt (as the launcher does)
    fn py(dir: &Path, script: &str) -> ProcSpec {
        let pylib = Path::new(env!("CARGO_MANIFEST_DIR")).join("python");
        let preamble = format!("import sys; sys.path.insert(0, {:?}); from expmgr import interrupt_on_break; interrupt_on_break()\n", pylib.display().to_string());
        ProcSpec {
            argv: vec![crate::procs::tests::test_python(), "-c".into(), format!("{preamble}{script}")],
            cwd: dir.to_path_buf(),
            env: vec![("TOY".into(), "x".into())],
            pass: None,
            log: dir.join("run.log"),
            keep_awake: false,
        }
    }

    /// Sleeps in short steps: on Windows only SIGINT wakes a sleeping `time.sleep`, the handler of SIGBREAK runs at the
    /// next step (a training's loop gets there at once)
    const SLEEPER: &str = "import time\nprint('ready', flush=True)\ntry:\n    for _ in range(600):\n        time.sleep(0.1)\nexcept KeyboardInterrupt:\n    sys.exit(42)\n";

    #[tokio::test]
    async fn exit_code_is_recorded_and_read_by_a_new_executor() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("run.log.exit"), "0\n").unwrap();
        let script = "import os, time\ntime.sleep(0.3)\nprint('out', os.environ['TOY'], flush=True)\nsys.exit(7)\n";
        let h = LocalExecutor::new(false).spawn(&py(dir.path(), script)).await.unwrap();
        assert!(!dir.path().join("run.log.exit").exists(), "the record of an earlier run is removed");
        let waiter = std::fs::read_to_string(dir.path().join("run.log.waiter")).unwrap();
        assert_eq!(waiter.trim(), h.id::<LocalId>().unwrap().pid.to_string());
        // As after a restart of the server: another executor, the stored handle
        let stored: Handle = serde_json::from_str(&serde_json::to_string(&h).unwrap()).unwrap();
        assert_eq!(wait_gone(&LocalExecutor::new(false), &stored).await, Some(7));
        assert_eq!(std::fs::read_to_string(dir.path().join("run.log")).unwrap().trim_end(), "out x");
        let (child, group) = read_pids(&dir.path().join("run.log")).unwrap();
        assert_eq!(child, group, "the process leads its own process group");
    }

    #[tokio::test]
    async fn a_break_interrupts_python_and_ends_one_that_does_not_handle_it() {
        let dir = tempfile::tempdir().unwrap();
        let ex = LocalExecutor::new(false);
        let h = ex.spawn(&py(dir.path(), SLEEPER)).await.unwrap();
        assert!(wait_ready(&ex, &h).await, "{}", std::fs::read_to_string(dir.path().join("run.log")).unwrap_or_default());
        assert!(ex.signal(&h, Signal::Int).await.unwrap());
        assert_eq!(wait_gone(&ex, &h).await, Some(42), "KeyboardInterrupt: {}", std::fs::read_to_string(dir.path().join("run.log")).unwrap_or_default());

        // Without the handler Python dies of the break: STATUS_CONTROL_C_EXIT, read as an interrupt
        let script = "import signal, time\nsignal.signal(signal.SIGBREAK, signal.SIG_DFL)\nprint('ready', flush=True)\ntime.sleep(60)\n";
        let h = ex.spawn(&py(dir.path(), script)).await.unwrap();
        assert!(wait_ready(&ex, &h).await);
        assert!(ex.signal(&h, Signal::Term).await.unwrap());
        let exit = wait_gone(&ex, &h).await;
        assert_eq!(exit.and_then(|c| Signal::from_exit_code(c.into())), Some(Signal::Int), "{exit:?}");
    }

    #[tokio::test]
    async fn kill_ends_the_process_tree_and_loses_the_exit_code() {
        let dir = tempfile::tempdir().unwrap();
        let ex = LocalExecutor::new(false);
        // A worker of the process, as a DataLoader starts one
        let script = "import subprocess, time\nw = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n\
                      print('worker', w.pid, flush=True)\nprint('ready', flush=True)\ntime.sleep(60)\n";
        let h = ex.spawn(&py(dir.path(), script)).await.unwrap();
        assert!(wait_ready(&ex, &h).await);
        let log = std::fs::read_to_string(dir.path().join("run.log")).unwrap();
        let worker: i64 = log.lines().find_map(|l| l.strip_prefix("worker ")).unwrap().trim().parse().unwrap();
        assert!(procs::alive(worker));
        assert!(ex.signal(&h, Signal::Kill).await.unwrap());
        assert_eq!(wait_gone(&ex, &h).await, None, "the waiter went with the job");
        for _ in 0..100 {
            if !procs::alive(worker) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(!procs::alive(worker), "the worker went with the job");
        // A process of an earlier boot is gone, whatever runs under its pid now
        let id = LocalId { boot_id: "1".into(), pid: i64::from(std::process::id()), ..h.id().unwrap() };
        let earlier = Handle::new("local", h.started, id).unwrap();
        assert!(matches!(ex.poll(&earlier).await.state, RunState::Gone { .. }));
    }

    #[tokio::test]
    async fn kill_of_the_process_alone_is_recorded_by_its_waiter() {
        let dir = tempfile::tempdir().unwrap();
        let ex = LocalExecutor::new(false);
        let h = ex.spawn(&py(dir.path(), SLEEPER)).await.unwrap();
        assert!(wait_ready(&ex, &h).await);
        assert!(ex.signal_main(&h, Signal::Kill).await.unwrap());
        assert_eq!(wait_gone(&ex, &h).await, Some(Signal::Kill.exit_code()));
    }

    #[tokio::test]
    async fn a_program_that_does_not_exist_ends_with_127() {
        let dir = tempfile::tempdir().unwrap();
        let ex = LocalExecutor::new(false);
        let spec = ProcSpec { argv: vec!["expmgr-no-such-program".into()], ..py(dir.path(), "") };
        let h = ex.spawn(&spec).await.unwrap();
        assert_eq!(wait_gone(&ex, &h).await, Some(127));
        assert!(std::fs::read_to_string(dir.path().join("run.log")).unwrap().contains("cannot start expmgr-no-such-program"));
    }

    #[test]
    fn helpers_refuse_wrong_arguments() {
        let args = |a: &[&str]| a.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(helper_main(&args(&["expmgr", "serve"])), None);
        assert_eq!(helper_main(&args(&["expmgr", WAIT, "log"])), Some(2));
        assert_eq!(helper_main(&args(&["expmgr", WAIT, "log", "x", "prog"])), Some(2), "no -- before the command");
        assert_eq!(helper_main(&args(&["expmgr", BREAK, "x"])), Some(2));
    }
}
