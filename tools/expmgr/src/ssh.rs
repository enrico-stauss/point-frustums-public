//! How expmgr reaches a host: run an argv there and collect its output. A transport only carries commands; what runs
//! where (trainings, jobs) is the executors' business (executor/).

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::procs::{Output, tail};

pub enum Transport {
    /// A `Host` of ~/.ssh/config: user, key and port stay there, expmgr stores only the alias
    Ssh(Target),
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

/// A host as ssh reaches it: its alias in `~/.ssh/config`, and the server it belongs to (by its state directory), since
/// two servers may have another machine behind the same alias
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    pub state: PathBuf,
    pub alias: String,
}

/// Where a host's provider says it is now; a host without an entry is where `~/.ssh/config` says
static ADDRESSES: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<Target, String>>> = std::sync::LazyLock::new(Default::default);

impl Target {
    pub fn new(state: &std::path::Path, alias: &str) -> Self {
        Self { state: state.into(), alias: alias.into() }
    }

    pub fn address(&self) -> Option<String> {
        ADDRESSES.lock().unwrap_or_else(|e| e.into_inner()).get(self).cloned()
    }

    /// Connect to it at `to` from now on (None: where `~/.ssh/config` says). Close the shared connection to another
    /// address first (`leave_address`)
    pub fn set_address(&self, to: Option<&str>) {
        let mut all = ADDRESSES.lock().unwrap_or_else(|e| e.into_inner());
        match to {
            Some(a) => all.insert(self.clone(), a.to_string()),
            None => all.remove(self),
        };
    }

    /// Close the shared connection to the address it has if that is not `to`: afterwards the options that name its
    /// socket are not known any more
    pub async fn leave_address(&self, to: Option<&str>) {
        #[cfg(unix)]
        if self.address().is_some_and(|a| Some(a.as_str()) != to) {
            control(self, "exit").await;
        }
        #[cfg(windows)]
        let _ = to;
    }

    /// The address a provider gave. The host's key is filed under the alias then, since the address may be another
    /// machine's tomorrow. Given to ssh, it wins over the HostName of `~/.ssh/config`, whose user and key still hold
    fn address_options(&self) -> Vec<String> {
        self.address().map(|a| vec![format!("HostName={a}"), format!("HostKeyAlias={}", self.alias)]).unwrap_or_default()
    }

    /// The options of every ssh connection to it: no prompt, the timeouts, its address, the shared connection
    fn options(&self) -> Vec<String> {
        let base = ["BatchMode=yes"].iter().chain(&TIMEOUTS).map(|o| o.to_string());
        base.chain(self.address_options()).chain(sharing_options()).collect()
    }

    /// ssh with expmgr's options as one command line, for the tools that start ssh themselves (rsync's `-e`, git's
    /// GIT_SSH_COMMAND). Both split it at spaces: the options hold none (the control directory has no spaces)
    fn command_line(&self) -> String {
        std::iter::once("ssh".to_string()).chain(self.options().into_iter().flat_map(|o| ["-o".to_string(), o])).collect::<Vec<_>>().join(" ")
    }

    /// rsync's remote shell: expmgr's ssh, so a transfer goes through the host's master connection
    fn rsync_shell(&self) -> [String; 2] {
        ["-e".to_string(), self.command_line()]
    }

    /// git's ssh: expmgr's, so a push goes through the host's master connection
    fn git_ssh_env(&self) -> (&'static str, String) {
        ("GIT_SSH_COMMAND", self.command_line())
    }
}

/// The ssh program (a test's fake in its thread)
fn ssh_program() -> PathBuf {
    #[cfg(test)]
    if let Some(fake) = tests::FAKE_SSH.with(|f| f.borrow().clone()) {
        return fake;
    }
    PathBuf::from("ssh")
}

/// The error of an ssh that could not connect or log in (exit 255)
fn connect_error(alias: &str, stderr: &str) -> anyhow::Error {
    let said = tail(stderr.trim(), 500);
    let said = if said.is_empty() { "exit 255, no message from ssh or its ProxyCommand".to_string() } else { said.to_string() };
    anyhow::anyhow!(
        "ssh {alias} failed ({said}): make `ssh {alias} true` work without a prompt (the Host entry in ~/.ssh/config, \
         its key in ssh-agent; BatchMode allows no password or passphrase)"
    )
}

/// The host's master connection, opened once: every ssh, rsync and git of a host shares it (ControlMaster=auto
/// alone does not suffice: commands that start together while there is no master each open their own connection,
/// and a Colab runtime refuses a second one with HTTP 429). A lock per host orders the check and the opening
#[cfg(unix)]
async fn ensure_master(at: &Target) -> Result<()> {
    let alias = at.alias.as_str();
    use std::collections::HashMap;
    use std::sync::{Arc, LazyLock, Mutex};
    static OPENING: LazyLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> = LazyLock::new(Default::default);
    ensure_control_dir(&control_dir()).await?;
    let lock = OPENING.lock().unwrap().entry(alias.to_string()).or_default().clone();
    let _opening = lock.lock().await;
    let ssh = |options: &[String], args: &[&str]| {
        let mut cmd = tokio::process::Command::new(ssh_program());
        cmd.args(options.iter().flat_map(|o| ["-o", o])).args(args).stdin(std::process::Stdio::null()).kill_on_drop(true);
        cmd
    };
    let options = at.options();
    // A running master answers on its socket, without a connection
    if ssh(&options, &["-O", "check", alias]).output().await.is_ok_and(|o| o.status.success()) {
        return Ok(());
    }
    // `ssh alias true` becomes the master and stays (ControlPersist) after `true` ended
    let open = tokio::time::timeout(Duration::from_secs(120), ssh(&options, &[alias, "--", "true"]).output()).await;
    match open {
        Ok(Ok(out)) if out.status.code() == Some(255) => {
            // With ControlPersist ssh sends a ProxyCommand's stderr to /dev/null, and with it why the connection
            // failed (e.g. "colab session ... is not running"): one connect without sharing says it. No master
            // runs, so this is the only connection to the host
            let plain: Vec<String> = ["BatchMode=yes"].iter().chain(&TIMEOUTS).map(|o| o.to_string()).chain(at.address_options()).chain(["ControlPath=none".into()]).collect();
            let why = tokio::time::timeout(Duration::from_secs(120), ssh(&plain, &[alias, "--", "true"]).output()).await;
            let mut stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if let Ok(Ok(why)) = why {
                if why.status.success() {
                    return Ok(());
                }
                let why = String::from_utf8_lossy(&why.stderr).trim().to_string();
                if !why.is_empty() && !stderr.contains(&why) {
                    stderr = if stderr.is_empty() { why } else { format!("{why}\n{stderr}") };
                }
            }
            Err(connect_error(alias, &stderr))
        }
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(anyhow::Error::from(e).context(format!("starting ssh {alias}"))),
        Err(_) => bail!("connecting to {alias} did not end within 120 s; check that the host is up"),
    }
}

/// Windows' OpenSSH has no connection sharing: every command opens its own connection
#[cfg(windows)]
async fn ensure_master(_at: &Target) -> Result<()> {
    Ok(())
}

/// How long the master process may take to answer: a stuck one counts as none
#[cfg(unix)]
const CONTROL_TIMEOUT: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 10 });

/// Ask the shared connection to the host for `op` (`ssh -O check`, `-O exit`): whether it did it
#[cfg(unix)]
async fn control(at: &Target, op: &str) -> bool {
    use std::process::Stdio;
    let mut cmd = tokio::process::Command::new(ssh_program());
    cmd.args(at.options().iter().flat_map(|o| ["-o", o])).args(["-O", op, &at.alias]);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
    matches!(tokio::time::timeout(CONTROL_TIMEOUT, cmd.status()).await, Ok(Ok(status)) if status.success())
}

/// A path on a host as rsync and git take it in `alias:path`: the remote shell reads it, and rsync since 3.2.4 quotes
/// it itself while older ones and openrsync do not, so only characters that need no quoting either way pass
fn plain_remote_path(path: &str) -> Result<&str> {
    if !is_plain_path(path) || !path.starts_with('/') {
        bail!("the path {path:?} on the host is not plain (letters, digits and /._-+@=, only): choose a workdir and \
               experiment names of these characters (`expmgr host set <alias> --workdir ...`)");
    }
    Ok(path)
}

/// Whether a path on a host has only the characters that rsync and git take unquoted (see `plain_remote_path`)
pub fn is_plain_path(path: &str) -> bool {
    path.bytes().all(|b| b.is_ascii_alphanumeric() || b"/._-+@=,".contains(&b))
}

/// What a command on a host reads on its stdin
enum Stdin<'a> {
    Null,
    /// These bytes, then the end
    Bytes(&'a [u8]),
    /// Nothing, and it stays open until the caller has the output or gives up
    Held,
}

/// The file in `Local`'s root where it records each command line it runs (tests and rehearsals)
pub const LOCAL_COMMANDS: &str = ".expmgr-commands";

/// How long a file transfer may take (a checkpoint of a few GB over a slow link)
const TRANSFER_TIMEOUT: Duration = Duration::from_secs(6 * 3600);

impl Transport {
    fn command(&self, argv: &[String]) -> tokio::process::Command {
        let line = shell_line(argv);
        let mut cmd = match self {
            Transport::Ssh(at) => {
                let mut cmd = tokio::process::Command::new(ssh_program());
                cmd.args(at.options().iter().flat_map(|o| ["-o", o])).args([at.alias.as_str(), "--", &line]);
                cmd
            }
            Transport::Local { root } => {
                // What `ps` on a host would show of the command, for the tests that no secret is in it
                if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(root.join(LOCAL_COMMANDS)) {
                    use std::io::Write;
                    let _ = writeln!(log, "{line}");
                }
                // `sh` from PATH: /bin/sh does not exist on Windows, where Git for Windows provides it
                // The shell stays the command's parent (`exit $?`: no `exec` of the last command): killing it leaves the
                // command, as a killed ssh does on a host. A command that a signal ended shows as 128 + its number
                let mut cmd = tokio::process::Command::new("sh");
                cmd.args(["-c", &format!("{line}; exit $?")]).current_dir(root);
                cmd
            }
        };
        cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
        cmd
    }

    fn name(&self) -> String {
        match self {
            Transport::Ssh(at) => at.alias.clone(),
            Transport::Local { root } => format!("local:{}", root.display()),
        }
    }

    /// Whether a shared connection to the host is open, so that a command runs without a new connection (and without
    /// the ProxyCommand). `Local` and Windows have none
    pub async fn connected(&self) -> bool {
        match self {
            #[cfg(unix)]
            Transport::Ssh(at) => {
                control(at, "check").await
            }
            _ => false,
        }
    }

    /// Close the shared connection to the host, if one is open (`ssh -O exit`)
    pub async fn disconnect(&self) {
        #[cfg(unix)]
        if let Transport::Ssh(at) = self {
            control(at, "exit").await;
        }
    }

    /// Run `argv` on the host and wait for it, at most `timeout` (then it is killed). A failed connection is an
    /// error; a command that ran and failed is an `Output` with its exit code
    pub async fn run(&self, argv: &[String], timeout: Duration) -> Result<Output> {
        let (mut out, stdout) = self.run_raw(argv, timeout).await?;
        out.stdout = String::from_utf8_lossy(&stdout).into_owned();
        Ok(out)
    }

    /// `run`, with stdout as the bytes it was (`Output::stdout` stays empty): a part of a file cut at any byte
    pub async fn run_raw(&self, argv: &[String], timeout: Duration) -> Result<(Output, Vec<u8>)> {
        self.run_input(argv, None, timeout).await
    }

    /// `run` a command that ends itself when its stdin closes (`remote.py step`): killing the local ssh ends nothing on
    /// the host, but dropping this future, the end of this server and a lost connection all close that stdin
    pub async fn run_held(&self, argv: &[String], timeout: Duration) -> Result<Output> {
        let (mut out, stdout) = self.run_stdin(argv, Stdin::Held, timeout).await?;
        out.stdout = String::from_utf8_lossy(&stdout).into_owned();
        Ok(out)
    }

    /// `run_raw` with `input` on the command's stdin (closed after it): content of any size, and nothing that `ps`
    /// on the host shows (an argument is at most 128 KiB on Linux, and visible to every user there)
    pub async fn run_input(&self, argv: &[String], input: Option<&[u8]>, timeout: Duration) -> Result<(Output, Vec<u8>)> {
        self.run_stdin(argv, input.map_or(Stdin::Null, Stdin::Bytes), timeout).await
    }

    async fn run_stdin(&self, argv: &[String], input: Stdin<'_>, timeout: Duration) -> Result<(Output, Vec<u8>)> {
        if let Transport::Ssh(at) = self {
            ensure_master(at).await?;
        }
        let what = argv.first().map_or("", String::as_str);
        let mut cmd = self.command(argv);
        if !matches!(input, Stdin::Null) {
            cmd.stdin(std::process::Stdio::piped());
        }
        let output = async {
            let mut child = cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn()?;
            let mut stdin = child.stdin.take();
            let feed = async {
                if let Stdin::Bytes(input) = input {
                    use tokio::io::AsyncWriteExt;
                    if let Some(mut pipe) = stdin.take() {
                        // A command that ends without reading all of it (an error) closes the pipe: its exit tells
                        let _ = pipe.write_all(input).await;
                    }
                }
            };
            let (_, out) = tokio::join!(feed, child.wait_with_output());
            drop(stdin);
            out
        };
        let out = match tokio::time::timeout(timeout, output).await {
            Ok(out) => out.with_context(|| format!("starting `{what}` on {}", self.name()))?,
            Err(_) => {
                let secs = timeout.as_secs();
                bail!("`{what}` on {} did not end within {secs} s; check that the host is up", self.name())
            }
        };
        let result = Output {
            ok: out.status.success(),
            code: out.status.code(),
            stdout: String::new(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        };
        // ssh exits 255 when it could not connect or log in (a remote command's own 255 is rare enough to read so)
        if let (Transport::Ssh(at), Some(255)) = (self, result.code) {
            return Err(connect_error(&at.alias, &result.stderr));
        }
        Ok((result, out.stdout))
    }

    /// Copy the local directory `src` to `dst` on the host (made, and made equal to it); without the files `skip`
    /// names. Over ssh with rsync, `Local` copies
    pub async fn push_dir(&self, src: &std::path::Path, dst: &str, exclude: &[&str]) -> Result<()> {
        match self {
            Transport::Ssh(at) => {
                let dst = plain_remote_path(dst)?;
                self.run(&["mkdir".into(), "-p".into(), dst.into()], Duration::from_secs(60)).await?.check("mkdir on the host")?;
                let mut args = vec!["-a".to_string(), "--delete".into(), "--partial".into()];
                args.extend(at.rsync_shell());
                args.extend(exclude.iter().map(|x| format!("--exclude={x}")));
                args.extend([format!("{}/", src.display()), format!("{}:{dst}/", at.alias)]);
                ensure_master(at).await?;
                rsync(&args).await
            }
            Transport::Local { .. } => {
                // All of it: what rsync leaves out (caches) does no harm in a copy
                let (src, dst) = (src.to_path_buf(), std::path::PathBuf::from(dst));
                tokio::task::spawn_blocking(move || crate::files::copy_tree(&src, &dst)).await?.context("copying to the host")
            }
        }
    }

    /// Copy the local file `src` to `dst` on the host (its directory made), whole or not at all: a dropped transfer
    /// leaves its part in `PARTIAL_DIR`, where the next one goes on; rsync skips a file the host has already
    pub async fn push_file(&self, src: &std::path::Path, dst: &str) -> Result<()> {
        match self {
            Transport::Ssh(at) => {
                let dst = plain_remote_path(dst)?;
                let dir = dst.rsplit_once('/').map_or("/", |(d, _)| d).to_string();
                self.run(&["mkdir".into(), "-p".into(), dir], Duration::from_secs(60)).await?.check("mkdir on the host")?;
                let mut args = vec!["-a".to_string(), format!("--partial-dir={PARTIAL_DIR}")];
                args.extend(at.rsync_shell());
                args.extend([src.display().to_string(), format!("{}:{dst}", at.alias)]);
                ensure_master(at).await?;
                rsync(&args).await
            }
            Transport::Local { root } => {
                let (src, dst) = (src.to_path_buf(), root.join(dst));
                if let Some(parent) = dst.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                tokio::task::spawn_blocking(move || copy_like_rsync(&src, &dst)).await?.context("copying to the host")
            }
        }
    }

    /// Copy the file or directory `src` on the host to the local `dst` (a directory's files into `dst`), at most
    /// `bwlimit_kbps` KiB/s. Over ssh with rsync, which sends only what changed against a `dst` already there. A file
    /// appears at `dst` only whole: a dropped transfer leaves its part in `PARTIAL_DIR` next to it, where the next one
    /// goes on from
    pub async fn pull(&self, src: &str, dst: &std::path::Path, bwlimit_kbps: Option<i64>) -> Result<()> {
        match self {
            Transport::Ssh(at) => {
                let src = plain_remote_path(src)?;
                let parent = dst.parent().context("the local copy has no directory")?;
                tokio::fs::create_dir_all(parent).await?;
                // A directory's files into `dst` itself (the trailing slash), a file as `dst`
                let probe = ["test".to_string(), "-d".into(), src.into()];
                let dir = self.run(&probe, Duration::from_secs(60)).await?.ok;
                let (src, dst) = if dir { (format!("{src}/"), format!("{}/", dst.display())) } else { (src.to_string(), dst.display().to_string()) };
                let mut args = vec!["-az".to_string(), format!("--partial-dir={PARTIAL_DIR}")];
                args.extend(bwlimit_kbps.map(|k| format!("--bwlimit={k}")));
                args.extend(at.rsync_shell());
                args.extend([format!("{}:{src}", at.alias), dst]);
                ensure_master(at).await?;
                rsync(&args).await
            }
            Transport::Local { root } => {
                let (src, dst) = (root.join(src), dst.to_path_buf());
                if let Some(parent) = dst.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                tokio::task::spawn_blocking(move || copy_like_rsync(&src, &dst)).await?.context("copying from the host")
            }
        }
    }

    /// Where `git push` reaches a directory on the host, and the variables that make git's ssh use expmgr's options
    /// (its master connection, open when this returns)
    pub async fn git_remote(&self, path: &str) -> Result<(String, Vec<(&'static str, String)>)> {
        match self {
            Transport::Ssh(at) => {
                let url = format!("{}:{}", at.alias, plain_remote_path(path)?);
                ensure_master(at).await?;
                Ok((url, vec![at.git_ssh_env()]))
            }
            Transport::Local { .. } => Ok((path.to_string(), vec![])),
        }
    }
}

/// Where a pull keeps the part of a file whose transfer dropped (rsync's --partial-dir, next to the file): never a
/// file of the run, so that a listing of the local copy finds only whole ones
pub const PARTIAL_DIR: &str = ".expmgr-partial";

/// `Local`'s pull as rsync -a does it: a file whole at once (a temporary name, then a rename) with its mtime, so that
/// the local copy compares equal to the host's
fn copy_like_rsync(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    if src.is_dir() {
        return crate::files::copy_tree(src, dst);
    }
    let tmp = dst.with_file_name(format!(".{}.expmgr-tmp", dst.file_name().unwrap_or_default().to_string_lossy()));
    std::fs::copy(src, &tmp)?;
    std::fs::File::options().write(true).open(&tmp)?.set_modified(std::fs::metadata(src)?.modified()?)?;
    crate::files::rename_retrying(&tmp, dst)
}

/// rsync with `--partial` or `--partial-dir` in its args: a transfer the connection dropped (Colab's bridge does on long ones) goes on
/// from the part it left at the next attempt
async fn rsync(args: &[String]) -> Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let cwd = std::env::temp_dir();
    let run = crate::procs::run("rsync", &args, &cwd, &[]);
    let out = tokio::time::timeout(TRANSFER_TIMEOUT, run).await.context("rsync did not end within 6 h")??;
    out.check("rsync (it must be installed here and on the host)")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The ssh program of the commands made in this thread (a `#[tokio::test]` runs in one)
        pub(super) static FAKE_SSH: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
    }

    /// A host that is not there: ssh exits 255 and, like with ControlPersist, a ProxyCommand's words reach only a
    /// connection without sharing. The error says them
    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_connect_says_why() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("ssh");
        let script = r#"#!/bin/sh
case "$*" in *ControlPersist*) exit 255;; esac
echo "colab session pf-test is not running; not creating one" >&2
exit 255
"#;
        std::fs::write(&fake, script).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        FAKE_SSH.with(|f| *f.borrow_mut() = Some(fake));
        let ssh = Transport::Ssh(at("expmgr-test-fake"));
        let err = ssh.run(&["true".to_string()], Duration::from_secs(30)).await.err().expect("no host").to_string();
        FAKE_SSH.with(|f| *f.borrow_mut() = None);
        assert!(err.contains("ssh expmgr-test-fake failed (colab session pf-test is not running; not creating one)"), "{err}");
        assert!(connect_error("h", "").to_string().contains("(exit 255, no message from ssh or its ProxyCommand)"));
    }

    fn at(alias: &str) -> Target {
        Target::new(std::path::Path::new("/state"), alias)
    }

    fn args(cmd: &tokio::process::Command) -> Vec<String> {
        cmd.as_std().get_args().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    const TRICKY: [&str; 11] = ["plain", "a b", "it's", "\"dq\"", "$HOME", "`id`", "l1\nl2", "", "*", "A=1", "~ \\ ä"];

    #[test]
    fn ssh_command_shares_connections_and_passes_one_quoted_line() {
        let ssh = Transport::Ssh(at("gpu1"));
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

    /// rsync and git start ssh themselves: with the transport's options, so they share its master connection
    #[test]
    fn rsync_and_git_share_the_master_connection() {
        let ssh = args(&Transport::Ssh(at("gpu1")).command(&["true".to_string()]));
        let transport_line = format!("ssh {}", ssh[..ssh.len() - 3].join(" "));
        let [flag, rsync_line] = at("gpu1").rsync_shell();
        let (git_var, git_line) = at("gpu1").git_ssh_env();
        assert_eq!((flag.as_str(), git_var), ("-e", "GIT_SSH_COMMAND"));
        assert_eq!(rsync_line, transport_line);
        assert_eq!(git_line, transport_line);
        #[cfg(unix)]
        for option in ["ControlMaster=auto".to_string(), "ControlPersist=10m".into(), format!("ControlPath={}/%C", control_dir().display())] {
            assert!(rsync_line.contains(&format!("-o {option}")), "{rsync_line}");
        }
    }

    /// The address a provider gives reaches ssh, rsync and git, for this host of this server only, until it gives another
    #[test]
    fn a_providers_address_is_used_by_every_tool() {
        let given = |at: &Target| {
            let ssh = args(&Transport::Ssh(at.clone()).command(&["true".into()])).join(" ");
            [ssh, at.rsync_shell()[1].clone(), at.git_ssh_env().1]
        };
        let vm = at("moving-vm");
        vm.set_address(Some("203.0.113.7"));
        for line in given(&vm) {
            assert!(line.contains("-o HostName=203.0.113.7 -o HostKeyAlias=moving-vm"), "{line}");
        }
        for other in [at("another-vm"), Target::new(std::path::Path::new("/other"), "moving-vm")] {
            assert!(given(&other).iter().all(|line| !line.contains("HostName")), "{other:?}");
        }
        vm.set_address(Some("203.0.113.8"));
        assert!(given(&vm).iter().all(|line| line.contains("203.0.113.8") && !line.contains("203.0.113.7")));
        vm.set_address(None);
        assert!(given(&vm).iter().all(|line| !line.contains("HostName")));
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
        let ssh = Transport::Ssh(at("localhost"));
        let mut argv = vec!["printf".to_string(), "%s\\0".to_string()];
        argv.extend(TRICKY.map(String::from));
        let out = ssh.run(&argv, Duration::from_secs(30)).await.unwrap();
        assert_eq!(out.stdout.split('\0').collect::<Vec<_>>()[..TRICKY.len()], TRICKY[..]);
    }

    /// A shared connection whose process hangs counts as not open, soon: a host check must not hang with it
    #[cfg(unix)]
    #[tokio::test]
    async fn a_stuck_master_is_not_connected() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let ssh = dir.path().join("ssh");
        std::fs::write(&ssh, "#!/bin/sh\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&ssh, std::fs::Permissions::from_mode(0o755)).unwrap();
        FAKE_SSH.with(|f| *f.borrow_mut() = Some(ssh));
        let asked = std::time::Instant::now();
        assert!(!Transport::Ssh(at("h")).connected().await);
        assert!(asked.elapsed() < Duration::from_secs(10), "{:?}", asked.elapsed());
    }
}
