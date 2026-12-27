//! Running helper commands, and inspecting/signalling training processes. What differs by platform (liveness, the
//! boot time, process listing, disk space, signals) is in `unix` and `windows`, behind the same names.

use std::path::Path;

use anyhow::{Context, Result, bail};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as sys;
#[cfg(unix)]
pub use unix::{parse_processes, signal_group, signal_tree};
#[cfg(windows)]
pub(crate) mod windows;
#[cfg(windows)]
use windows as sys;

pub use sys::{FsId, alive, boot_time, disk_free_bytes, filesystem_id, pgid_of, training_processes};

/// Output of a finished helper command
pub struct Output {
    pub ok: bool,
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl Output {
    fn of(out: std::process::Output) -> Self {
        Self {
            ok: out.status.success(),
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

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
    let mut cmd = command(program, args, cwd, env, pass);
    let out = cmd.stdin(std::process::Stdio::null()).kill_on_drop(true).output().await;
    Ok(Output::of(out.with_context(|| format!("spawn {program} {args:?}"))?))
}

/// `run`, with `input` on its stdin
pub async fn run_input(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)], input: &str) -> Result<Output> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;
    let mut cmd = command(program, args, cwd, env, None);
    let child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true).spawn();
    let mut child = child.with_context(|| format!("spawn {program} {args:?}"))?;
    let stdin = child.stdin.take();
    // While its output is read. A command that ends early leaves some of it unread; its exit code says why
    let write = async move {
        if let Some(mut stdin) = stdin {
            let _ = stdin.write_all(input.as_bytes()).await;
        }
    };
    let ((), out) = tokio::join!(write, child.wait_with_output());
    Ok(Output::of(out?))
}

/// `run_with` for a command that ends itself, and what it started, when its stdin closes (`remote.py step`): that
/// happens when this future is dropped or this server ends. It is not killed, so that it can do so
pub async fn run_held(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)], pass: Option<&[String]>) -> Result<Output> {
    use std::process::Stdio;
    let mut cmd = command(program, args, cwd, env, pass);
    let child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn();
    let mut child = child.with_context(|| format!("spawn {program} {args:?}"))?;
    let stdin = child.stdin.take();
    let out = child.wait_with_output().await?;
    drop(stdin);
    Ok(Output::of(out))
}

fn command(program: &str, args: &[&str], cwd: &Path, env: &[(&str, String)], pass: Option<&[String]>) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).current_dir(cwd);
    restrict_env(&mut cmd, pass);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd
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
    alive(pid) && started.is_none_or(|t| sys::started_by(pid, t))
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct TrainingProcess {
    pub pid: i64,
    pub pgid: i64,
    pub command: String,
    /// Always "training" (shown in the UI)
    pub kind: String,
}

/// Whether a command line is a training: the manifest's `[external].patterns`, or the expmgr launcher, in Python;
/// not a config resolution (`--print_config`)
fn is_training(command: &str, manifest: &crate::manifest::Manifest) -> bool {
    let python = command.contains("python") || command.contains("Python");
    python && (manifest.is_external_training(command) || command.contains("expmgr.launch")) && !command.contains("--print_config")
}

/// The names of legacy runs with a live training process (`... --config .../<name>.yaml` or `.../<name>/...`)
pub fn legacy_run_names(processes: &[TrainingProcess]) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for p in processes {
        for token in p.command.split_whitespace() {
            for part in token.split(['/', '\\']) {
                if let Some(stem) = part.strip_suffix(".yaml") {
                    names.insert(stem.to_string());
                }
            }
        }
    }
    names
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn legacy_names_from_command_lines() {
        let p = |c: &str| TrainingProcess { pid: 1, pgid: 1, command: c.into(), kind: "training".into() };
        let names = legacy_run_names(&[p(
            "Python -P -m point_frustums fit --config configs/point_frustums.yaml --config training_logs/configs-comparison/cmp-max-muon.yaml",
        )]);
        assert!(names.contains("cmp-max-muon") && names.contains("point_frustums"));
        let names = legacy_run_names(&[p(r"python.exe -m point_frustums fit --config C:\pf\training_logs\cmp\cmp-max.yaml")]);
        assert!(names.contains("cmp-max"), "{names:?}");
    }

    #[test]
    fn own_process_is_alive_and_unknown_is_not() {
        assert!(alive(std::process::id() as i64));
        assert!(!alive(0));
        assert!(!alive(999_999));
    }

    #[test]
    fn a_pid_of_an_earlier_boot_is_not_a_training() {
        let boot = boot_time().expect("boot time");
        assert!(boot > 1.0e9 && boot <= crate::db::now());
        // A pid recorded before the boot is not alive, whatever runs under that number now
        assert!(!training_alive(Some(std::process::id() as i64), Some(boot - 10.0)));
        assert!(training_alive(Some(std::process::id() as i64), Some(crate::db::now())));
    }

    /// The test interpreter (as the executor's tests take it)
    pub(crate) fn test_python() -> String {
        std::env::var("EXPMGR_TEST_PYTHON").unwrap_or_else(|_| {
            crate::settings::main_checkout(Path::new(env!("CARGO_MANIFEST_DIR")))
                .ok()
                .map(|root| root.join(crate::manifest::VENV_PYTHON))
                .filter(|p| p.exists())
                .map_or_else(|| "python3".into(), |p| p.display().to_string())
        })
    }

    #[test]
    fn a_running_launcher_is_listed_as_a_training() {
        // The launcher's module name in the command line, as `python -m expmgr.launch fit ...` has it
        let mut child = std::process::Command::new(test_python())
            .args(["-c", "import time; time.sleep(30)", "expmgr.launch", "fit"])
            .spawn()
            .unwrap();
        let pid = i64::from(child.id());
        let mut found = vec![];
        for _ in 0..50 {
            found = training_processes(&crate::manifest::Manifest::default());
            if found.iter().any(|p| p.pid == pid) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = child.kill();
        let _ = child.wait();
        let p = found.iter().find(|p| p.pid == pid).unwrap_or_else(|| panic!("{pid} not in {found:?}"));
        assert!(p.command.contains("expmgr.launch"), "{p:?}");
    }

    #[test]
    fn disk_space_and_filesystems_are_known() {
        let dir = tempfile::tempdir().unwrap();
        assert!(disk_free_bytes(dir.path()).is_some_and(|b| b > 0));
        let id = filesystem_id(dir.path()).expect("a filesystem");
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        assert_eq!(filesystem_id(&dir.path().join("sub")), Some(id), "a directory lies on its parent's filesystem");
    }
}
