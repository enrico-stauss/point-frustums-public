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

/// Run a command to completion (async)
pub async fn run(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)]) -> Result<Output> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).current_dir(cwd).stdin(std::process::Stdio::null()).kill_on_drop(true);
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
    match std::process::Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).output() {
        Ok(out) => !String::from_utf8_lossy(&out.stdout).trim_start().starts_with('Z'),
        Err(_) => true,
    }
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

/// All training processes on the machine (`point_frustums fit`, or the expmgr launcher) and the shell scripts that queue
/// trainings outside of expmgr (`training_logs/configs-*/run_*.sh`): a waiting script starts its next training when
/// the current one ends, at the same moment expmgr would start the head of its queue
pub fn training_processes() -> Vec<TrainingProcess> {
    let Ok(out) = std::process::Command::new("ps").args(["-axo", "pid=,pgid=,command="]).output() else {
        return vec![];
    };
    parse_processes(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_processes(ps: &str) -> Vec<TrainingProcess> {
    let mut scripts = std::collections::BTreeSet::new();
    ps.lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let pid = parts.next()?.parse().ok()?;
            let pgid = parts.next()?.parse().ok()?;
            let command: String = parts.collect::<Vec<_>>().join(" ");
            let python = command.contains("python") || command.contains("Python");
            let training = python
                && ((command.contains("point_frustums") && command.contains(" fit")) || command.contains("expmgr.launch"))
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
    fn trainings_and_queue_scripts() {
        let ps = "  717 57893 /opt/homebrew/Python.app/Contents/MacOS/Python -P -m point_frustums fit --config configs/point_frustums.yaml --config training_logs/configs-comparison/cmp-max-muon.yaml
 31504 31501 zsh training_logs/configs-comparison/run_next.sh
 31506 31504 caffeinate -i -s zsh training_logs/configs-comparison/run_next.sh
 4242 4242 /x/python -P -m point_frustums fit --config a.yaml --print_config
 5000 5000 /x/python -m expmgr.launch fit --config /e/experiment.yaml
 6000 6000 vim training_logs/configs-comparison/cmp-max.yaml";
        let p = parse_processes(ps);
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
}
