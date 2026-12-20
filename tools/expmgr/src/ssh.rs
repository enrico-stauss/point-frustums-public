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

/// Fails fast on a dead host instead of hanging until the caller's timeout; ssh then exits 255 with its reason.
/// ConnectTimeout also bounds the banner exchange through a ProxyCommand, and a cold Colab bridge took ~22 s
const TIMEOUTS: [&str; 3] = ["ConnectTimeout=30", "ServerAliveInterval=15", "ServerAliveCountMax=4"];

/// The longest socket path macOS takes (Linux: 108), with its terminating NUL
#[cfg(unix)]
const SOCKET_PATH_MAX: usize = 104;

/// The longest socket path ssh makes in `dir`: `%C` is 40 hex digits, and the master first binds a temporary
/// `<path>.<16 random chars>` before it renames it
#[cfg(unix)]
fn socket_path_fits(dir: &std::path::Path) -> bool {
    dir.as_os_str().len() + "/".len() + 40 + ".XXXXXXXXXXXXXXXX".len() < SOCKET_PATH_MAX
}

#[cfg(unix)]
fn tmp_control_dir(uid: u32) -> PathBuf {
    PathBuf::from(format!("/tmp/expmgr-{uid}"))
}

/// Where the shared connections' sockets live: runtime files, gone with a reboot, and a short path (a socket path
/// stays under 104 bytes on macOS, which `<state>/ssh/%C` of the live state passes). Linux: `$XDG_RUNTIME_DIR`;
/// macOS and fallback: `/tmp/expmgr-<uid>`
#[cfg(unix)]
fn control_dir() -> PathBuf {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR").filter(|d| cfg!(target_os = "linux") && !d.is_empty());
    match runtime.map(|d| PathBuf::from(d).join("expmgr-ssh")) {
        Some(dir) if socket_path_fits(&dir) => dir,
        _ => tmp_control_dir(unsafe { libc::getuid() }),
    }
}

/// The control directory, 0700 and ours: anyone who can reach a master socket runs commands on its host as us
#[cfg(unix)]
async fn ensure_control_dir(dir: &std::path::Path) -> Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let shown = dir.display();
    match tokio::fs::DirBuilder::new().mode(0o700).create(dir).await {
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
            return Err(e).with_context(|| format!("creating the ssh control directory {shown}"));
        }
        _ => {}
    }
    let meta = tokio::fs::symlink_metadata(dir).await.with_context(|| format!("reading {shown}"))?;
    if !meta.is_dir() || meta.uid() != unsafe { libc::getuid() } {
        bail!("the ssh control directory {shown} is not a directory of this user; remove it and check again");
    }
    if meta.mode() & 0o077 != 0 {
        let private = std::fs::Permissions::from_mode(0o700);
        tokio::fs::set_permissions(dir, private).await.with_context(|| format!("making {shown} private"))?;
    }
    Ok(())
}

/// One master connection per host that later commands reuse (~0.8 s instead of a new login)
#[cfg(unix)]
fn sharing_options() -> Vec<String> {
    let path = format!("ControlPath={}/%C", control_dir().display());
    vec!["ControlMaster=auto".to_string(), "ControlPersist=10m".to_string(), path]
}

/// Windows' OpenSSH has no connection sharing: there every command opens its own connection
#[cfg(windows)]
fn sharing_options() -> Vec<String> {
    Vec::new()
}

impl Transport {
    fn command(&self, argv: &[String]) -> tokio::process::Command {
        let line = shell_line(argv);
        let mut cmd = match self {
            Transport::Ssh { alias } => {
                let base = ["BatchMode=yes"].iter().chain(&TIMEOUTS).map(|o| o.to_string());
                let options: Vec<String> = base.chain(sharing_options()).collect();
                let mut cmd = tokio::process::Command::new("ssh");
                cmd.args(options.iter().flat_map(|o| ["-o", o])).args([alias.as_str(), "--", &line]);
                cmd
            }
            Transport::Local { root } => {
                // `sh` from PATH: /bin/sh does not exist on Windows, where Git for Windows provides it
                let mut cmd = tokio::process::Command::new("sh");
                cmd.args(["-c", &line]).current_dir(root);
                cmd
            }
        };
        cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
        cmd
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
        #[cfg(unix)]
        if let Transport::Ssh { .. } = self {
            ensure_control_dir(&control_dir()).await?;
        }
        let what = argv.first().map_or("", String::as_str);
        let output = self.command(argv).output();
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
        let a = args(&ssh.command(&argv));
        let options = ["BatchMode=yes", "ConnectTimeout=30", "ServerAliveInterval=15", "ServerAliveCountMax=4"];
        let mut options: Vec<String> = options.map(String::from).to_vec();
        options.extend(sharing_options());
        #[cfg(unix)]
        assert!(options.contains(&format!("ControlPath={}/%C", control_dir().display())), "{options:?}");
        let n = 2 * options.len();
        assert_eq!(a[..n], options.iter().flat_map(|o| ["-o", o]).collect::<Vec<_>>()[..]);
        assert_eq!(a[n..], ["gpu1", "--", r"'echo' 'a b' 'it'\''s'"]);
    }

    /// A socket path stays under the limit in the directory this machine uses and in the fallback of any user
    #[cfg(unix)]
    #[test]
    fn control_socket_paths_fit() {
        for dir in [control_dir(), tmp_control_dir(u32::MAX)] {
            assert!(socket_path_fits(&dir), "{}", dir.display());
        }
        assert!(!socket_path_fits(&PathBuf::from("/").join("x".repeat(46))));
    }

    /// The control directory is made private, an existing one is tightened, and one that is not ours is refused
    #[cfg(unix)]
    #[tokio::test]
    async fn control_dir_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ctl");
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        ensure_control_dir(&dir).await.unwrap();
        assert_eq!(mode(&dir), 0o700);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        ensure_control_dir(&dir).await.unwrap();
        assert_eq!(mode(&dir), 0o700);
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        let err = ensure_control_dir(&link).await.unwrap_err().to_string();
        assert!(err.contains("not a directory of this user"), "{err}");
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

        // The command runs in `root`: a file only there is found by a relative name (`pwd` would print an MSYS path
        // such as /c/Users/... under Git Bash on Windows)
        std::fs::write(root.path().join("expmgr-root-marker"), "").unwrap();
        let argv = ["test", "-f", "expmgr-root-marker"].map(String::from);
        assert!(local.run(&argv, Duration::from_secs(10)).await.unwrap().ok, "Local does not run in its root");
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
