//! Running helper commands, and inspecting/signalling training processes.

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Output of a finished helper command
pub struct Output {
    pub ok: bool,
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl Output {
    pub fn log(&self) -> String {
        let mut log = self.stdout.clone();
        if !self.stderr.is_empty() {
            if !log.is_empty() {
                log.push('\n');
            }
            log.push_str(&self.stderr);
        }
        log
    }

    pub fn check(self, what: &str) -> Result<Self> {
        if !self.ok {
            bail!("{what} failed ({:?}): {}", self.code, tail(&self.log(), 4000));
        }
        Ok(self)
    }
}

pub fn tail(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    chars[chars.len().saturating_sub(n)..].iter().collect()
}

/// Keep only the `pass` variables of the server's environment (all of it if None); set variables before calling this
/// would be removed, so set them after
pub fn restrict_env(cmd: &mut tokio::process::Command, pass: Option<&[String]>) {
    let Some(pass) = pass else { return };
    cmd.env_clear();
    for name in pass {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
}

/// Run a command to completion (async)
pub async fn run(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)]) -> Result<Output> {
    run_with(program, args, cwd, env, None).await
}

/// `run`, with `pass` restricting the inherited environment (see restrict_env)
pub async fn run_with(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)], pass: Option<&[String]>) -> Result<Output> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).current_dir(cwd).stdin(std::process::Stdio::null()).kill_on_drop(true);
    restrict_env(&mut cmd, pass);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().await.with_context(|| format!("spawn {program} {args:?}"))?;
    Ok(Output {
        ok: out.status.success(),
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Run a command to completion in its own process group (so it can be cancelled with its workers, see signal_group);
/// `on_spawn` gets its pid
pub async fn run_in_group(
    program: &str,
    args: &[&str],
    cwd: &Path,
    env: &[(&str, String)],
    pass: Option<&[String]>,
    on_spawn: impl FnOnce(i64),
) -> Result<Output> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .process_group(0)
        .kill_on_drop(true);
    restrict_env(&mut cmd, pass);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let child = cmd.spawn().with_context(|| format!("spawn {program} {args:?}"))?;
    if let Some(pid) = child.id() {
        on_spawn(pid as i64);
    }
    let out = child.wait_with_output().await?;
    Ok(Output {
        ok: out.status.success(),
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Whether a process exists (and is not a zombie)
pub fn alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 only checks for existence/permission
    if unsafe { libc::kill(pid as libc::pid_t, 0) } != 0 {
        return false;
    }
    // A zombie (exited, not yet reaped) still "exists"
    !zombie(pid)
}

/// Whether a process that `kill(pid, 0)` found has exited but is not reaped yet (asked from the kernel, no `ps`).
/// macOS answers no process info for a zombie: ESRCH for a pid that signals still reach
#[cfg(target_os = "macos")]
fn zombie(pid: i64) -> bool {
    let mut info: libc::proc_bsdshortinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdshortinfo>() as libc::c_int;
    // SAFETY: the buffer is a proc_bsdshortinfo of the size given
    let n = unsafe { libc::proc_pidinfo(pid as libc::c_int, libc::PROC_PIDT_SHORTBSDINFO, 0, (&raw mut info).cast(), size) };
    if n == size {
        return info.pbsi_status == libc::SZOMB;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(not(target_os = "macos"))]
fn zombie(pid: i64) -> bool {
    // /proc/<pid>/stat: "pid (command) S ...", the state after the last ')' (the command may contain one)
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|s| s.rsplit_once(')').and_then(|(_, rest)| rest.trim_start().chars().next()))
        == Some('Z')
}

/// When the machine booted (seconds since the epoch; macOS `kern.boottime`, Linux `btime` of /proc/stat)
pub fn boot_time() -> Option<f64> {
    if let Ok(stat) = std::fs::read_to_string("/proc/stat") {
        return stat.lines().find_map(|l| l.strip_prefix("btime ")).and_then(|v| v.trim().parse().ok());
    }
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "kern.boottime"]).output().ok()?;
    parse_boottime(&String::from_utf8_lossy(&out.stdout))
}

/// `{ sec = 1796000000, usec = 123 } Sun Dec  6 ...` -> seconds
fn parse_boottime(text: &str) -> Option<f64> {
    let sec: f64 = text.split("sec =").nth(1)?.split(',').next()?.trim().parse().ok()?;
    let usec: f64 = text.split("usec =").nth(1).and_then(|r| r.split('}').next()).and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
    Some(sec + usec / 1e6)
}

/// Whether the training started at `started` (seconds since the epoch) with this pid still runs. A pid recorded
/// before the last boot belongs to a process of that earlier boot, even if the number has been reused since.
pub fn training_alive(pid: Option<i64>, started: Option<f64>) -> bool {
    let Some(pid) = pid else { return false };
    if let (Some(started), Some(boot)) = (started, boot_time()) {
        if started < boot {
            return false;
        }
    }
    alive(pid)
}

/// Send a signal to the process group led by `pid` (training processes are started with setsid)
pub fn signal_group(pid: i64, signal: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: plain kill(2) on a negative pid (process group)
    unsafe { libc::kill(-(pid as libc::pid_t), signal) == 0 }
}

/// The process group of a process (the pid itself if unknown)
pub fn pgid_of(pid: i64) -> i64 {
    // SAFETY: getpgid(2) on any pid
    let g = unsafe { libc::getpgid(pid as libc::pid_t) };
    if g > 0 { g as i64 } else { pid }
}

/// Signal the process group of `pid` (training processes run in their own session, the group includes the DataLoader
/// workers); falls back to the process itself
pub fn signal_tree(pid: i64, signal: i32) -> bool {
    let pgid = pgid_of(pid);
    let own_group = pgid_of(std::process::id() as i64);
    if pgid > 1 && pgid != own_group && signal_group(pgid, signal) {
        return true;
    }
    // SAFETY: plain kill(2)
    unsafe { libc::kill(pid as libc::pid_t, signal) == 0 }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct TrainingProcess {
    pub pid: i64,
    pub pgid: i64,
    pub command: String,
    /// training | queue script
    pub kind: String,
}

/// All training processes on the machine (the manifest's `[external].patterns`, or the expmgr launcher) and the shell
/// scripts that queue trainings outside of expmgr (`training_logs/configs-*/run_*.sh`): a waiting script starts its
/// next training when the current one ends, at the same moment expmgr would start the head of its queue
pub fn training_processes(manifest: &crate::manifest::Manifest) -> Vec<TrainingProcess> {
    let Ok(out) = std::process::Command::new("ps").args(["-axo", "pid=,pgid=,command="]).output() else {
        return vec![];
    };
    parse_processes(&String::from_utf8_lossy(&out.stdout), manifest)
}

pub fn parse_processes(ps: &str, manifest: &crate::manifest::Manifest) -> Vec<TrainingProcess> {
    let mut scripts = std::collections::BTreeSet::new();
    ps.lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let pid = parts.next()?.parse().ok()?;
            let pgid = parts.next()?.parse().ok()?;
            let command: String = parts.collect::<Vec<_>>().join(" ");
            let python = command.contains("python") || command.contains("Python");
            let training = python
                && (manifest.is_external_training(&command) || command.contains("expmgr.launch"))
                && !command.contains("--print_config");
            if training {
                return Some(TrainingProcess { pid, pgid, command, kind: "training".into() });
            }
            // A queue script (once, not also its caffeinate wrapper)
            let script = command
                .split_whitespace()
                .find(|t| t.contains("training_logs/configs-") && t.contains("/run_") && t.ends_with(".sh"))?
                .to_string();
            scripts.insert(script).then_some(TrainingProcess { pid, pgid, command, kind: "queue script".into() })
        })
        .collect()
}

/// The names of legacy runs with a live training process (`... --config .../<name>.yaml` or `.../<name>/...`)
pub fn legacy_run_names(processes: &[TrainingProcess]) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for p in processes {
        for token in p.command.split_whitespace() {
            for part in token.split('/') {
                if let Some(stem) = part.strip_suffix(".yaml") {
                    names.insert(stem.to_string());
                }
            }
        }
    }
    names
}

pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(path.to_string_lossy().as_bytes()).ok()?;
    // SAFETY: statvfs fills the struct for a valid NUL terminated path
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut s) == 0 { Some(s.f_bavail as u64 * s.f_frsize as u64) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exited_unreaped_child_is_not_alive() {
        assert!(alive(std::process::id() as i64));
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i64;
        // Not waited for: a zombie once it exits
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while alive(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!alive(pid) && zombie(pid));
        child.wait().unwrap();
        assert!(!alive(pid));
    }

    #[test]
    fn boot_time_is_parsed() {
        assert_eq!(parse_boottime("{ sec = 1796000000, usec = 500000 } Sun Dec  6 08:00:00 2026"), Some(1796000000.5));
        assert_eq!(parse_boottime("garbage"), None);
        let boot = boot_time().expect("boot time");
        assert!(boot > 1.0e9 && boot <= crate::db::now());
        // A pid recorded before the boot is not alive, whatever runs under that number now
        assert!(!training_alive(Some(std::process::id() as i64), Some(boot - 10.0)));
        assert!(training_alive(Some(std::process::id() as i64), Some(crate::db::now())));
    }

    #[test]
    fn trainings_and_queue_scripts() {
        let ps = "  717 57893 /opt/homebrew/Python.app/Contents/MacOS/Python -P -m point_frustums fit --config configs/point_frustums.yaml --config training_logs/configs-comparison/cmp-max-muon.yaml
 31504 31501 zsh training_logs/configs-comparison/run_next.sh
 31506 31504 caffeinate -i -s zsh training_logs/configs-comparison/run_next.sh
 4242 4242 /x/python -P -m point_frustums fit --config a.yaml --print_config
 5000 5000 /x/python -m expmgr.launch fit --config /e/experiment.yaml
 6000 6000 vim training_logs/configs-comparison/cmp-max.yaml";
        let p = parse_processes(ps, &crate::manifest::Manifest::default());
        let kinds: Vec<(i64, &str)> = p.iter().map(|x| (x.pid, x.kind.as_str())).collect();
        assert_eq!(kinds, [(717, "training"), (31504, "queue script"), (5000, "training")]);
    }

    #[test]
    fn legacy_names_from_command_lines() {
        let p = |c: &str| TrainingProcess { pid: 1, pgid: 1, command: c.into(), kind: "training".into() };
        let names = legacy_run_names(&[p(
            "Python -P -m point_frustums fit --config configs/point_frustums.yaml --config training_logs/configs-comparison/cmp-max-muon.yaml",
        )]);
        assert!(names.contains("cmp-max-muon") && names.contains("point_frustums"));
    }

    #[test]
    fn own_process_is_alive_and_unknown_is_not() {
        assert!(alive(std::process::id() as i64));
        assert!(!alive(0));
        assert!(!alive(999_999));
    }

    #[tokio::test]
    async fn run_reports_failure() {
        let out = run("sh", &["-c", "echo out; echo err >&2; exit 3"], Path::new("/"), &[]).await.unwrap();
        assert!(!out.ok && out.code == Some(3) && out.log() == "out\n\nerr\n");
        assert!(out.check("x").is_err());
    }

    #[tokio::test]
    async fn environment_is_restricted_to_the_allowlist() {
        let set = [("EXPMGR_SET", "1".to_string())];
        let pass = ["PATH".to_string(), "EXPMGR_TEST_NOT_SET".to_string()];
        let out = run_with("sh", &["-c", "env"], Path::new("/"), &set, Some(&pass)).await.unwrap();
        let names: Vec<&str> = out.stdout.lines().filter_map(|l| l.split_once('=')).map(|(k, _)| k).collect();
        assert!(names.contains(&"PATH") && names.contains(&"EXPMGR_SET") && !names.contains(&"HOME"), "{names:?}");
        let all = run("sh", &["-c", "env"], Path::new("/"), &[]).await.unwrap();
        assert!(all.stdout.contains("HOME="));
    }
}
