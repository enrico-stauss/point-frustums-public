//! The local executor on Unix: a double fork puts a waiter shell in its own session (reparented to init/launchd);
//! signals go to its process group with kill(2).

use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;

use anyhow::{Context, Result};

use super::{LocalId, read_pids, waiter_path};
use crate::executor::{ProcSpec, Signal};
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

/// Start the waiter shell detached (double fork) with the process; the waiter's pid
pub(super) async fn spawn(p: &ProcSpec, argv: &[String]) -> Result<i64> {
    let waiter = waiter_path(&p.log);
    let waiter_cstr = CString::new(waiter.as_os_str().as_bytes()).context("waiter path contains NUL")?;
    let mut cmd = tokio::process::Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(WRAPPER)
        .arg("sh")
        .args(argv)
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
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .with_context(|| format!("no pid from the launcher shell: {}", String::from_utf8_lossy(&out.stderr)))
}

/// Signal the waiter's process group (the process, its workers and the waiter, which survives all but KILL); once the
/// waiter ended, what is left of the group (e.g. workers that outlived the process)
pub(super) async fn signal(h: &LocalId, _started: f64, sig: Signal) -> Result<bool> {
    let sig = sig.number();
    if procs::alive(h.pid) {
        return Ok(procs::signal_tree(h.pid, sig));
    }
    Ok(read_pids(std::path::Path::new(&h.log)).is_some_and(|(_, group)| group > 1 && procs::signal_group(group, sig)))
}

/// Signal the process alone while its waiter holds its pid, else as `signal`
pub(super) async fn signal_main(h: &LocalId, started: f64, sig: Signal) -> Result<bool> {
    match read_pids(std::path::Path::new(&h.log)) {
        // SAFETY: plain kill(2) on the recorded pid, which the waiter still holds (no reuse while it waits)
        Some((main, _)) if procs::alive(h.pid) => Ok(unsafe { libc::kill(main as libc::pid_t, sig.number()) } == 0),
        _ => signal(h, started, sig).await,
    }
}
