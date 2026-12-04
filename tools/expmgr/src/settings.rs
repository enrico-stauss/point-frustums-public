use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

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
    /// Require the token for every request (the default); only tests disable this
    pub auth: bool,
    /// The interval of the scheduler loop
    pub tick: std::time::Duration,
    /// Re-import running legacy (TensorBoard) runs at this interval
    pub reimport_every: std::time::Duration,
    /// The command that launches an experiment: the Python module run with `fit --config <experiment.yaml>`
    pub launch_module: String,
    /// The base config that new experiments are resolved from (relative to the experiment's worktree)
    pub base_config: String,
    /// Wrap training processes in `caffeinate -i -s` (macOS), so that the machine does not sleep
    pub caffeinate: bool,
}

impl Settings {
    pub fn new(repo: &Path) -> Result<Self> {
        let repo = repo.canonicalize().with_context(|| format!("repository {repo:?}"))?;
        let logs = repo.join("training_logs");
        Ok(Self {
            state: logs.join("expmgr"),
            experiments: logs.join("experiments"),
            legacy_logs: logs.clone(),
            python: repo.join(".venv/bin/python"),
            pylib: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python"),
            block_on_external: true,
            auth: true,
            tick: std::time::Duration::from_secs(3),
            reimport_every: std::time::Duration::from_secs(300),
            launch_module: "expmgr.launch".into(),
            base_config: "configs/point_frustums.yaml".into(),
            caffeinate: cfg!(target_os = "macos"),
            repo,
        })
    }

    pub fn db_path(&self) -> PathBuf {
        self.state.join("expmgr.db")
    }

    pub fn token_path(&self) -> PathBuf {
        self.state.join("token")
    }

    pub fn ext_cache(&self) -> PathBuf {
        self.state.join("ext")
    }

    pub fn imported_dir(&self) -> PathBuf {
        self.state.join("imported")
    }

    pub fn experiment_dir(&self, name: &str) -> PathBuf {
        self.experiments.join(name)
    }

    /// The auth token: created (random, 32 hex characters) on first use
    pub fn token(&self) -> Result<String> {
        let path = self.token_path();
        if let Ok(token) = std::fs::read_to_string(&path) {
            let token = token.trim().to_string();
            if !token.is_empty() {
                return Ok(token);
            }
        }
        std::fs::create_dir_all(&self.state)?;
        let token: String = (0..16).map(|_| format!("{:02x}", rand::random::<u8>())).collect();
        std::fs::write(&path, &token)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(token)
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
