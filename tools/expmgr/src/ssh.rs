//! How expmgr reaches a host: run an argv there and collect its output. A transport only carries commands; what runs
//! where (trainings, jobs) is the executors' business (executor/).

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::procs::{Output, tail};

pub enum Transport {
    /// A `Host` of ~/.ssh/config: user, key and port stay there, expmgr stores only the alias
    Ssh { alias: String },
    /// This machine, with `root` standing in for the host's home directory: runs the same shell line as `Ssh`, so
    /// that the remote paths are tested end to end without sshd
    Local { root: PathBuf },
}

/// One argv as a POSIX shell line. ssh hands the remote login shell a single string, so every element is quoted,
/// also the plain ones (`A=1` unquoted would be an assignment, `~` a tilde expansion)
pub fn shell_line(argv: &[String]) -> String {
    let quote = |a: &String| format!("'{}'", a.replace('\'', r"'\''"));
    argv.iter().map(quote).collect::<Vec<_>>().join(" ")
}

/// Where the shared connections' sockets live. Not in the state directory: a socket path must stay under 104 bytes
/// on macOS, and `<state>/ssh/%C` of the live state is 123
fn control_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set, so there is no ~/.ssh for the ssh control sockets")?;
    Ok(PathBuf::from(home).join(".ssh/expmgr"))
}

impl Transport {
    fn command(&self, argv: &[String]) -> Result<tokio::process::Command> {
        let line = shell_line(argv);
        let mut cmd = match self {
            Transport::Ssh { alias } => {
                let mut cmd = tokio::process::Command::new("ssh");
                let control = format!("ControlPath={}/%C", control_dir()?.display());
                let options = ["BatchMode=yes", "ControlMaster=auto", "ControlPersist=10m", &control];
                cmd.args(options.iter().flat_map(|o| ["-o", o])).args([alias.as_str(), "--", &line]);
                cmd
            }
            Transport::Local { root } => {
                let mut cmd = tokio::process::Command::new("/bin/sh");
                cmd.args(["-c", &line]).current_dir(root);
                cmd
            }
        };
        cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
        Ok(cmd)
    }

    fn name(&self) -> String {
        match self {
            Transport::Ssh { alias } => alias.clone(),
            Transport::Local { root } => format!("local:{}", root.display()),
        }
    }

    /// Run `argv` on the host and wait for it, at most `timeout` (then it is killed). A failed connection is an
    /// error; a command that ran and failed is an `Output` with its exit code
    pub async fn run(&self, argv: &[String], timeout: Duration) -> Result<Output> {
        if let Transport::Ssh { .. } = self {
            let mut dir = tokio::fs::DirBuilder::new();
            dir.recursive(true).mode(0o700).create(control_dir()?).await?;
        }
        let what = argv.first().map_or("", String::as_str);
        let output = self.command(argv)?.output();
        let out = match tokio::time::timeout(timeout, output).await {
            Ok(out) => out.with_context(|| format!("starting `{what}` on {}", self.name()))?,
            Err(_) => {
                let secs = timeout.as_secs();
                bail!("`{what}` on {} did not end within {secs} s; check that the host is up", self.name())
            }
        };
        let out = Output {
            ok: out.status.success(),
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        };
        // ssh exits 255 when it could not connect or log in (a remote command's own 255 is rare enough to read so)
        if let (Transport::Ssh { alias }, Some(255)) = (self, out.code) {
            bail!(
                "ssh {alias} failed ({}): make `ssh {alias} true` work without a prompt (the Host entry in ~/.ssh/config, \
                 its key in ssh-agent; BatchMode allows no password or passphrase)",
                tail(out.stderr.trim(), 500)
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(cmd: &tokio::process::Command) -> Vec<String> {
        cmd.as_std().get_args().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    const TRICKY: [&str; 11] = ["plain", "a b", "it's", "\"dq\"", "$HOME", "`id`", "l1\nl2", "", "*", "A=1", "~ \\ ä"];

    #[test]
    fn ssh_command_shares_connections_and_passes_one_quoted_line() {
        let ssh = Transport::Ssh { alias: "gpu1".into() };
        let argv: Vec<String> = ["echo", "a b", "it's"].map(String::from).to_vec();
        let a = args(&ssh.command(&argv).unwrap());
        let control = format!("ControlPath={}/%C", control_dir().unwrap().display());
        let options = ["BatchMode=yes", "ControlMaster=auto", "ControlPersist=10m", control.as_str()];
        assert_eq!(a[..8], options.iter().flat_map(|o| ["-o", o]).collect::<Vec<_>>()[..]);
        assert_eq!(a[8..], ["gpu1", "--", r"'echo' 'a b' 'it'\''s'"]);
    }

    /// The line survives a real shell: every element arrives as it was, through `Local` (which runs it like sshd)
    #[tokio::test]
    async fn local_round_trips_every_argument() {
        let root = tempfile::tempdir().unwrap();
        let local = Transport::Local { root: root.path().to_path_buf() };
        let mut argv = vec!["printf".to_string(), "%s\\0".to_string()];
        argv.extend(TRICKY.map(String::from));
        let out = local.run(&argv, Duration::from_secs(10)).await.unwrap();
        assert!(out.ok, "{}", out.stderr);
        let got: Vec<&str> = out.stdout.split('\0').collect();
        assert_eq!(got[..TRICKY.len()], TRICKY[..]);

        let pwd = local.run(&["pwd".to_string()], Duration::from_secs(10)).await.unwrap();
        assert_eq!(PathBuf::from(pwd.stdout.trim()).canonicalize().unwrap(), root.path().canonicalize().unwrap());
        let argv = ["sh", "-c", "echo no >&2; exit 3"].map(String::from);
        let failed = local.run(&argv, Duration::from_secs(10)).await.unwrap();
        assert_eq!((failed.ok, failed.code, failed.stderr.as_str()), (false, Some(3), "no\n"));
        let slow = local.run(&["sleep".into(), "5".into()], Duration::from_millis(200)).await;
        assert!(slow.err().unwrap().to_string().contains("did not end within"));
    }

    /// Only with a reachable `ssh localhost` (BatchMode): `cargo test -- --ignored ssh_localhost`
    #[tokio::test]
    #[ignore]
    async fn ssh_localhost_round_trips_every_argument() {
        let ssh = Transport::Ssh { alias: "localhost".into() };
        let mut argv = vec!["printf".to_string(), "%s\\0".to_string()];
        argv.extend(TRICKY.map(String::from));
        let out = ssh.run(&argv, Duration::from_secs(30)).await.unwrap();
        assert_eq!(out.stdout.split('\0').collect::<Vec<_>>()[..TRICKY.len()], TRICKY[..]);
    }
}
