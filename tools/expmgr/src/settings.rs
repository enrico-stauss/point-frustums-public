use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::manifest::Manifest;

/// Paths and switches of a server instance. All paths are absolute.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The main checkout of the project repository (git worktrees are added from here)
    pub repo: PathBuf,
    /// expmgr's own state: the central database, the auth token, the extension cache, imported runs
    pub state: PathBuf,
    /// One directory per experiment: <experiments>/<name>/{code,run}
    pub experiments: PathBuf,
    /// The directory with the runs logged to TensorBoard before expmgr (imported read-only)
    pub legacy_logs: PathBuf,
    /// The Python interpreter of the project's virtual environment
    pub python: PathBuf,
    /// The directory containing the `expmgr` Python package (logger, launcher, importer, renderer)
    pub pylib: PathBuf,
    /// Do not start an experiment while a training process that expmgr did not start is running
    pub block_on_external: bool,
    /// Require a session (paired device) or the CLI key for every API request (the default)
    pub auth: bool,
    /// The user of this machine's CLI key (users.rs)
    pub user: Option<String>,
    /// Who alone may force something on another user's experiment, besides the CLI key (empty: everybody)
    pub admins: Vec<String>,
    /// The header in which a reverse proxy names the user it logged in, e.g. Tailscale-User-Login (None: no such login)
    pub user_header: Option<axum::http::HeaderName>,
    /// Where that header counts from: whoever else reaches the port could send it
    pub trusted_proxies: Vec<crate::auth::Net>,
    /// Whose experiment starts next when several users wait
    pub queue_policy: crate::app::QueuePolicy,
    /// The address the server listens on (for the links `expmgr pair` prints)
    pub bind: String,
    /// Other machines may connect only from these networks (loopback always may)
    pub allow: Vec<crate::auth::Net>,
    /// The URL devices open (pairing links), e.g. http://mac.fritz.box:8770 (default: derived from `bind`)
    pub public_url: Option<String>,
    /// The interval of the scheduler loop
    pub tick: std::time::Duration,
    /// Stop: SIGINT first; SIGTERM if the training still runs after the first duration, SIGKILL after the second
    pub stop_grace: [std::time::Duration; 2],
    /// How long a read takes an ended run's cached checkpoint listing as it is (its checkpoints rarely change; expmgr
    /// forgets the listing where it changes them itself)
    pub listing_ttl: std::time::Duration,
    /// The largest code submission (`expmgr new --here`), in bytes
    pub submit_max: u64,
    /// How long the repository's remote may take to answer (`expmgr new --fetch`)
    pub fetch_timeout: std::time::Duration,
    /// Re-import running legacy (TensorBoard) runs at this interval
    pub reimport_every: std::time::Duration,
    /// Wrap training processes in `caffeinate -i -s` (macOS), so that the machine does not sleep
    pub caffeinate: bool,
    /// A preview (`serve --read-only`): no scheduler, no jobs, no import; every request that changes something is
    /// refused but logging in. It serves a snapshot of the real state's database in its own state directory
    pub read_only: bool,
    /// Reach every host through `Transport::Local` with this directory as its working directory instead of ssh: the
    /// host's workdir is then a directory of this machine (tests and rehearsals of the ssh-host executor)
    pub hosts_local_root: Option<PathBuf>,
    /// The Colab CLI that starts, stops and checks colab hosts' runtimes (default: ~/.local/bin/colab, where `uv tool
    /// install` puts it, else `colab` on PATH; tests: a fake)
    pub colab_cli: PathBuf,
    /// The user's ssh configuration, whose entries are offered as hosts
    pub ssh_config: PathBuf,
    /// How R2 credentials for hosts and jobs are minted: the Keychain (`security`) and Cloudflare's API (tests: fakes)
    pub r2_minter: crate::r2::Minter,
    /// This binary: the command that prints a job's bucket credentials (tests run in another one)
    pub exe: PathBuf,
    /// The project manifest (expmgr.toml) read at start; the server's current one is `App::manifest` (POST /reload)
    pub manifest: Manifest,
}

impl Settings {
    /// The defaults, overridden by the repository's manifest (the CLI overrides both)
    pub fn new(repo: &Path) -> Result<Self> {
        let repo = crate::files::canonicalize(repo).with_context(|| format!("repository {repo:?}"))?;
        let manifest = Manifest::load(&repo)?;
        Ok(Self::with_manifest(repo, manifest))
    }

    /// For client commands, which only need the state directory (the CLI key): an invalid manifest does not stop
    /// them. Its `project.state` is used if it can still be read, else the default; the warning says why
    pub fn for_client(repo: &Path) -> Result<(Self, Option<String>)> {
        let repo = crate::files::canonicalize(repo).with_context(|| format!("repository {repo:?}"))?;
        match Manifest::load(&repo) {
            Ok(m) => Ok((Self::with_manifest(repo, m), None)),
            Err(e) => {
                let mut manifest = Manifest::default();
                if let Some(state) = crate::manifest::state_of_invalid(&repo) {
                    manifest.project.state = state;
                }
                let warning = format!("ignoring the invalid manifest ({e:#}); state {}", repo.join(&manifest.project.state).display());
                Ok((Self::with_manifest(repo, manifest), Some(warning)))
            }
        }
    }

    fn with_manifest(repo: PathBuf, manifest: Manifest) -> Self {
        let logs = repo.join("training_logs");
        Self {
            state: crate::files::native(&repo.join(&manifest.project.state)),
            experiments: crate::files::native(&repo.join(&manifest.project.experiments)),
            legacy_logs: logs.clone(),
            python: crate::files::native(&repo.join(&manifest.project.python)),
            pylib: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python"),
            block_on_external: true,
            auth: true,
            user: None,
            admins: vec![],
            user_header: None,
            trusted_proxies: ["127.0.0.0/8", "::1"].map(|n| n.parse().expect("a network")).to_vec(),
            queue_policy: Default::default(),
            bind: "127.0.0.1:8770".into(),
            allow: vec![],
            public_url: None,
            tick: std::time::Duration::from_secs(3),
            stop_grace: [std::time::Duration::from_secs(120), std::time::Duration::from_secs(30)],
            listing_ttl: std::time::Duration::from_secs(60),
            submit_max: 100 << 20,
            fetch_timeout: std::time::Duration::from_secs(120),
            reimport_every: std::time::Duration::from_secs(300),
            caffeinate: cfg!(target_os = "macos"),
            read_only: false,
            hosts_local_root: None,
            ssh_config: crate::files::home_dir().unwrap_or_default().join(".ssh/config"),
            colab_cli: crate::files::home_dir().map(|h| h.join(".local/bin/colab")).filter(|p| p.exists()).unwrap_or_else(|| "colab".into()),
            r2_minter: crate::r2::Minter::default(),
            exe: std::env::current_exe().unwrap_or_else(|_| "expmgr".into()),
            manifest,
            repo,
        }
    }

    pub fn db_path(&self) -> PathBuf {
        self.state.join("expmgr.db")
    }

    /// The name of the login cookie: browsers keep cookies per host, not per port, so a second server on the same
    /// machine (a preview) needs its own name, or its login replaces the other's. The default port keeps the plain name
    pub fn cookie_name(&self) -> String {
        match self.bind.rsplit(':').next().and_then(|p| p.parse::<u16>().ok()) {
            Some(port) if port != 8770 => format!("expmgr_session_{port}"),
            _ => "expmgr_session".into(),
        }
    }

    /// The CLI key (see auth.rs); the server creates it
    pub fn cli_key_path(&self) -> PathBuf {
        self.state.join("cli-key")
    }

    pub fn ext_cache(&self) -> PathBuf {
        self.state.join("ext")
    }

    pub fn imported_dir(&self) -> PathBuf {
        self.state.join("imported")
    }

    /// Code submissions while they are received and checked; what a server finds here at its start was cut short
    pub fn uploads_dir(&self) -> PathBuf {
        self.state.join("uploads")
    }

    pub fn experiment_dir(&self, name: &str) -> PathBuf {
        crate::files::native(&self.experiments.join(name))
    }

    /// The CLI key, for client commands
    pub fn cli_key(&self) -> Result<String> {
        let path = self.cli_key_path();
        let key = std::fs::read_to_string(&path)
            .with_context(|| format!("no CLI key at {path:?}: the server creates it at start (expmgr serve)"))?;
        Ok(key.trim().to_string())
    }
}

/// Hold `server.lock` in the state dir for as long as the returned file lives: two servers on one state dir would run
/// two schedulers and start the head of the queue twice. The OS releases the lock when the process ends, also on a
/// crash, so a stale file never blocks a start.
pub fn lock_state(state: &Path) -> Result<std::fs::File> {
    use std::io::Write;
    std::fs::create_dir_all(state).with_context(|| format!("create {state:?}"))?;
    let path = state.join("server.lock");
    let mut file = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&path)?;
    // Windows' lock keeps other processes from reading the file too: the holder's pid goes beside it there
    let pid_file = if cfg!(windows) { state.join("server.pid") } else { path.clone() };
    if file.try_lock().is_err() {
        let holder = std::fs::read_to_string(&pid_file).unwrap_or_default();
        anyhow::bail!(
            "another expmgr server already uses the state dir {} (pid {}); stop it first, or start this one with \
             another --state",
            state.display(),
            holder.trim()
        );
    }
    if cfg!(windows) {
        std::fs::write(&pid_file, std::process::id().to_string())?;
    } else {
        file.set_len(0)?;
        write!(file, "{}", std::process::id())?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {

    #[test]
    fn cookie_name_per_port() {
        let mut s = Settings::with_manifest(std::env::temp_dir(), Manifest::default());
        for (bind, name) in [("0.0.0.0:8770", "expmgr_session"), ("127.0.0.1:8771", "expmgr_session_8771"), ("nonsense", "expmgr_session")] {
            s.bind = bind.into();
            assert_eq!(s.cookie_name(), name);
        }
    }

    #[test]
    fn one_server_per_state_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let held = super::lock_state(tmp.path()).unwrap();
        let err = super::lock_state(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("another expmgr server") && err.contains(&std::process::id().to_string()), "{err}");
        drop(held);
        // Free again. Retried briefly: a process another test forks in parallel holds a copy of the descriptor
        // until its exec closes it (the file is close-on-exec)
        let free = (0..50).any(|_| super::lock_state(tmp.path()).is_ok() || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            false
        });
        assert!(free, "the lock is released with its file");
    }

    use super::*;

    #[test]
    fn clients_survive_an_invalid_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let repo = crate::files::canonicalize(dir.path()).unwrap();
        let file = repo.join(crate::manifest::FILE);
        // A typo elsewhere: the state key still counts
        std::fs::write(&file, "[project]\nstate = \"st\"\n[train]\nmodul = \"x\"\n").unwrap();
        assert!(Settings::new(&repo).is_err());
        let (s, warning) = Settings::for_client(&repo).unwrap();
        assert_eq!(s.state, repo.join("st"));
        assert!(warning.unwrap().contains("modul"));
        // Not even TOML: the default state
        std::fs::write(&file, "[project\n").unwrap();
        let (s, warning) = Settings::for_client(&repo).unwrap();
        assert_eq!(s.state, repo.join("training_logs/expmgr"));
        assert!(warning.is_some());
        // None at all: a server refuses to start, a client warns and uses the default state
        std::fs::remove_file(&file).unwrap();
        for said in [Settings::new(&repo).unwrap_err().to_string(), Settings::for_client(&repo).unwrap().1.unwrap()] {
            assert!(said.contains(crate::manifest::FILE) && said.contains("`expmgr init`"), "{said}");
        }
    }
}

/// The main checkout of the repository containing `dir` (also when `dir` is inside a linked worktree)
pub fn main_checkout(dir: &Path) -> Result<PathBuf> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(dir)
        .output()
        .context("git rev-parse")?;
    anyhow::ensure!(out.status.success(), "{dir:?} is not inside a git repository");
    let common = PathBuf::from(String::from_utf8(out.stdout)?.trim());
    Ok(common.parent().context("git common dir has no parent")?.to_path_buf())
}
