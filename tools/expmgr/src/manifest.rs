//! The project manifest `expmgr.toml` at the root of the main checkout: what expmgr needs to know about the project
//! (its training module, base config, compiled extension, ...). Every key is optional; the defaults are the values
//! expmgr had hard-coded for point-frustums, so a repository without a manifest behaves as before. Precedence: CLI flag
//! > manifest > default.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const FILE: &str = "expmgr.toml";

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Manifest {
    pub project: Project,
    pub train: Train,
    pub worktree: Worktree,
    pub build: Build,
    pub external: External,
    pub env: Env,
    pub summary: Vec<Summary>,
    // Sections of later phases: accepted (so that one manifest serves several expmgr versions), not yet used
    #[serde(skip_serializing)]
    pub jobs: Option<toml::Value>,
    #[serde(skip_serializing)]
    pub slots: Option<toml::Value>,
    #[serde(skip_serializing)]
    pub file_roots: Option<toml::Value>,
    #[serde(skip_serializing)]
    pub datasets: Option<toml::Value>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            project: Project::default(),
            train: Train::default(),
            worktree: Worktree::default(),
            build: Build::default(),
            external: External::default(),
            env: Env::default(),
            summary: Summary::defaults(),
            jobs: None,
            slots: None,
            file_roots: None,
            datasets: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Project {
    /// Shown in the UI (default: the name of the repository directory)
    pub name: Option<String>,
    /// The interpreter of the project's virtual environment (relative to the repository)
    pub python: PathBuf,
    /// expmgr's state directory: database, CLI key, extension cache
    pub state: PathBuf,
    /// One directory per experiment: <experiments>/<name>/{code,run}
    pub experiments: PathBuf,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            name: None,
            python: ".venv/bin/python".into(),
            state: "training_logs/expmgr".into(),
            experiments: "training_logs/experiments".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Train {
    /// The module whose LightningCLI resolves and validates configs (`python -m <module> fit ... --print_config`)
    pub module: String,
    /// The config new experiments are resolved from (relative to the experiment's worktree)
    pub base_config: String,
    /// Directories (relative to the repository; `*` and `?` match within one path component) searched recursively for
    /// overlay configs
    pub overlay_dirs: Vec<String>,
    /// `module:function` called in the training process for the point cloud frames (not used yet)
    pub frame_hook: Option<String>,
}

impl Default for Train {
    fn default() -> Self {
        Self {
            module: "point_frustums".into(),
            base_config: "configs/point_frustums.yaml".into(),
            overlay_dirs: vec!["configs".into(), "training_logs/configs*".into()],
            frame_hook: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Worktree {
    /// Files of the main checkout (machine specific, ignored by git) symlinked into every experiment worktree
    pub link: Vec<String>,
}

impl Default for Worktree {
    fn default() -> Self {
        Self { link: vec![".data-root.yaml".into()] }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Build {
    /// Builds the compiled extension in the worktree (argv; `{python}` is replaced)
    pub command: Vec<String>,
    /// The sources of the extension: their git hashes key the cache. Without the first one the project has no
    /// extension to build; an empty list disables the build
    pub key_paths: Vec<String>,
    /// What the build produces and the cache holds (relative to the worktree; `*` and `?` in the file name only)
    pub artifacts: Vec<String>,
}

impl Default for Build {
    fn default() -> Self {
        Self {
            command: ["{python}", "setup.py", "build_ext", "--inplace"].map(String::from).into(),
            key_paths: vec!["point_frustums/ops/csrc".into(), "setup.py".into()],
            artifacts: vec!["point_frustums/_C*.so".into()],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct External {
    /// Python command lines that are trainings started outside of expmgr (they hold the queue): all words of a pattern
    /// occur, the first anywhere, the others at the start of an argument
    pub patterns: Vec<String>,
}

impl Default for External {
    fn default() -> Self {
        Self { patterns: vec!["point_frustums fit".into()] }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Env {
    /// If given, child processes (trainings, helpers, builds) get only these variables of the server's environment
    /// besides BASE_ENV and the ones expmgr sets; without it they inherit all of it
    pub pass: Option<Vec<String>>,
}

/// A key metric of a run (`[[summary]]`): its last and best value are listed per experiment, in the order of the
/// manifest. A manifest that has the section replaces the whole default list
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    /// The name in the API (`summary.<key>`) and in sort keys
    pub key: String,
    /// The scalar tag in the run's metrics store
    pub tag: String,
    /// The column heading (default: the key)
    #[serde(default)]
    pub label: Option<String>,
    /// Which direction is better: decides the best value and the colour of differences
    #[serde(default)]
    pub better: Better,
    /// Decimal places shown
    #[serde(default = "Summary::default_digits")]
    pub digits: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Better {
    #[default]
    Max,
    Min,
}

impl Summary {
    fn default_digits() -> u8 {
        4
    }

    fn defaults() -> Vec<Self> {
        let s = |key: &str, tag: &str, label: &str, better, digits| Self { key: key.into(), tag: tag.into(), label: Some(label.into()), better, digits };
        vec![
            s("nds", "Metric/NDS/val", "NDS", Better::Max, 4),
            s("map", "Metric/mAP/val", "mAP", Better::Max, 4),
            s("val_loss", "Loss/sum/val", "Val loss", Better::Min, 3),
        ]
    }

    pub fn label(&self) -> &str {
        self.label.as_deref().unwrap_or(&self.key)
    }
}

/// What every child process keeps when `[env].pass` restricts the environment
pub const BASE_ENV: &[&str] = &["PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM"];

impl Manifest {
    /// The manifest of a repository (the defaults if it has none)
    pub fn load(repo: &Path) -> Result<Self> {
        let path = repo.join(FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).with_context(|| format!("{}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        let m: Self = toml::from_str(text)?;
        m.validate()?;
        Ok(m)
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.train.module.is_empty(), "train.module is empty");
        ensure!(!self.train.base_config.is_empty(), "train.base_config is empty");
        if !self.build.key_paths.is_empty() {
            ensure!(!self.build.command.is_empty(), "build.command is empty, but build.key_paths name sources");
            ensure!(!self.build.artifacts.is_empty(), "build.artifacts is empty, but build.key_paths name sources");
        }
        for arg in &self.build.command {
            let rest = arg.replace("{python}", "");
            ensure!(!rest.contains('{'), "build.command: unknown placeholder in {arg:?} (only {{python}})");
        }
        for p in &self.build.key_paths {
            ensure!(!has_wildcard(p), "build.key_paths: no wildcards ({p:?})");
        }
        for a in &self.build.artifacts {
            let (dir, name) = split_artifact(a);
            ensure!(!name.is_empty() && !has_wildcard(dir), "build.artifacts: wildcards in the file name only ({a:?})");
        }
        for name in self.env.pass.iter().flatten() {
            ensure!(!name.is_empty() && !name.contains('='), "env.pass holds names, not values ({name:?})");
        }
        for p in &self.external.patterns {
            ensure!(!p.trim().is_empty(), "external.patterns: empty pattern");
        }
        let mut keys = std::collections::HashSet::new();
        for m in &self.summary {
            ensure!(
                !m.key.is_empty() && m.key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
                "summary.key: letters, digits and _ only ({:?})",
                m.key
            );
            ensure!(keys.insert(&m.key), "summary.key {:?} appears twice", m.key);
            ensure!(!m.tag.is_empty(), "summary.tag of {:?} is empty", m.key);
            ensure!(m.digits <= 12, "summary.digits of {:?}: at most 12", m.key);
        }
        if let Some(h) = &self.train.frame_hook {
            ensure!(h.contains(':'), "train.frame_hook is module:function ({h:?})");
        }
        Ok(())
    }

    /// The build command for a worktree
    pub fn build_argv(&self, python: &str) -> Vec<String> {
        self.build.command.iter().map(|a| a.replace("{python}", python)).collect()
    }

    /// Whether a ps command line is a training started outside of expmgr
    pub fn is_external_training(&self, command: &str) -> bool {
        self.external.patterns.iter().any(|p| matches_command(p, command))
    }

    /// The overlay directories that exist (absolute)
    pub fn overlay_dirs(&self, repo: &Path) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = self.train.overlay_dirs.iter().flat_map(|p| expand(repo, p)).filter(|p| p.is_dir()).collect();
        dirs.dedup();
        dirs
    }

    /// The artifact patterns as (directory relative to the worktree, file name pattern)
    pub fn artifacts(&self) -> impl Iterator<Item = (&str, &str)> {
        self.build.artifacts.iter().map(|a| split_artifact(a))
    }
}

/// `project.state` of a manifest that does not load as a whole, if that key alone can still be read
pub fn state_of_invalid(repo: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(repo.join(FILE)).ok()?;
    let table: toml::Table = toml::from_str(&text).ok()?;
    Some(PathBuf::from(table.get("project")?.get("state")?.as_str()?))
}

fn split_artifact(a: &str) -> (&str, &str) {
    a.rsplit_once('/').unwrap_or(("", a))
}

fn has_wildcard(s: &str) -> bool {
    s.contains(['*', '?'])
}

/// Words of `pattern` in `command`: the first anywhere, the others at the start of an argument (` fit`, not `outfit`)
pub fn matches_command(pattern: &str, command: &str) -> bool {
    let mut words = pattern.split_whitespace();
    let Some(first) = words.next() else { return false };
    command.contains(first) && words.all(|w| command.contains(&format!(" {w}")))
}

/// `*` (any run of characters) and `?` (one character) within a single name
pub fn glob_match(pattern: &str, name: &str) -> bool {
    fn go(p: &[char], n: &[char]) -> bool {
        match p.first() {
            None => n.is_empty(),
            Some('*') => (0..=n.len()).any(|i| go(&p[1..], &n[i..])),
            Some('?') => !n.is_empty() && go(&p[1..], &n[1..]),
            Some(c) => n.first() == Some(c) && go(&p[1..], &n[1..]),
        }
    }
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    go(&p, &n)
}

/// The paths below `root` that a relative pattern names (wildcards per component), sorted
pub fn expand(root: &Path, pattern: &str) -> Vec<PathBuf> {
    let mut paths = vec![root.to_path_buf()];
    for part in pattern.split('/').filter(|c| !c.is_empty() && *c != ".") {
        if !has_wildcard(part) {
            paths = paths.into_iter().map(|p| p.join(part)).filter(|p| p.exists()).collect();
            continue;
        }
        let mut next = vec![];
        for p in paths {
            let Ok(entries) = std::fs::read_dir(&p) else { continue };
            next.extend(entries.flatten().filter(|e| glob_match(part, &e.file_name().to_string_lossy())).map(|e| e.path()));
        }
        next.sort();
        paths = next;
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_manifest_is_the_default() {
        assert_eq!(Manifest::parse("").unwrap(), Manifest::default());
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Manifest::load(dir.path()).unwrap(), Manifest::default());
    }

    #[test]
    fn the_repository_manifest_reproduces_the_defaults() {
        // expmgr.toml of point-frustums states today's values explicitly
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let m = Manifest::load(&repo).unwrap();
        assert_eq!(m.train, Train::default());
        assert_eq!(m.worktree, Worktree::default());
        assert_eq!(m.build, Build::default());
        assert_eq!(m.external, External::default());
        assert_eq!(m.env, Env::default());
        assert_eq!(m.summary, Summary::defaults());
        let d = Project::default();
        assert_eq!((&m.project.python, &m.project.state, &m.project.experiments), (&d.python, &d.state, &d.experiments));
    }

    #[test]
    fn keys_override_their_default_only() {
        let m = Manifest::parse("[train]\nmodule = \"toy\"\n[build]\nkey_paths = []\n").unwrap();
        assert_eq!(m.train.module, "toy");
        assert_eq!(m.train.base_config, Train::default().base_config);
        assert!(m.build.key_paths.is_empty());
        assert_eq!(m.worktree, Worktree::default());
    }

    #[test]
    fn later_sections_are_accepted_and_typos_are_not() {
        assert!(Manifest::parse("[slots]\nanalysis = 1\n[[jobs]]\nkind = \"x\"\n").is_ok());
        assert!(Manifest::parse("[trian]\nmodule = \"x\"\n").is_err());
        assert!(Manifest::parse("[train]\nmodul = \"x\"\n").is_err());
        assert!(Manifest::parse("[train]\nmodule = 3\n").is_err());
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(Manifest::parse("[build]\ncommand = [\"{pyhton}\", \"setup.py\"]\n").is_err());
        assert!(Manifest::parse("[build]\nartifacts = [\"*/x.so\"]\n").is_err());
        assert!(Manifest::parse("[build]\ncommand = []\n").is_err());
        assert!(Manifest::parse("[build]\ncommand = []\nkey_paths = []\n").is_ok());
        assert!(Manifest::parse("[env]\npass = [\"A=1\"]\n").is_err());
        assert!(Manifest::parse("[train]\nframe_hook = \"mod.fn\"\n").is_err());
        assert!(Manifest::parse("[train]\nbase_config = \"\"\n").is_err());
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(FILE), "[train\n").unwrap();
        assert!(format!("{:#}", Manifest::load(dir.path()).unwrap_err()).contains(FILE));
    }

    #[test]
    fn summary_replaces_the_defaults() {
        let m = Manifest::parse("[[summary]]\nkey = \"acc\"\ntag = \"val/acc\"\n[[summary]]\nkey = \"loss\"\ntag = \"val/loss\"\nbetter = \"min\"\ndigits = 3\n").unwrap();
        assert_eq!(m.summary.len(), 2);
        assert_eq!((m.summary[0].label(), m.summary[0].better, m.summary[0].digits), ("acc", Better::Max, 4));
        assert_eq!((m.summary[1].better, m.summary[1].digits), (Better::Min, 3));
        assert_eq!(Manifest::default().summary[2].label(), "Val loss");
        assert!(Manifest::parse("summary = []\n").unwrap().summary.is_empty());
        assert!(Manifest::parse("[[summary]]\nkey = \"a\"\n").is_err(), "the tag is required");
        assert!(Manifest::parse("[[summary]]\nkey = \"a b\"\ntag = \"t\"\n").is_err());
        assert!(Manifest::parse("[[summary]]\nkey = \"a\"\ntag = \"t\"\n[[summary]]\nkey = \"a\"\ntag = \"u\"\n").is_err());
        assert!(Manifest::parse("[[summary]]\nkey = \"a\"\ntag = \"t\"\nbetter = \"up\"\n").is_err());
    }

    #[test]
    fn external_patterns_match_words() {
        let m = Manifest::default();
        assert!(m.is_external_training("/x/python -P -m point_frustums fit --config a.yaml"));
        assert!(!m.is_external_training("/x/python -m point_frustums.outfit"));
        assert!(!m.is_external_training("/x/python -m other fit"));
        assert!(!matches_command("", "anything"));
    }

    #[test]
    fn globs() {
        assert!(glob_match("_C*.so", "_C.cpython-312-darwin.so"));
        assert!(!glob_match("_C*.so", "_C.cpython-312-darwin.so.tmp"));
        assert!(glob_match("configs*", "configs") && glob_match("configs*", "configs-cmp") && glob_match("a?c", "abc"));
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for d in ["configs/sub", "training_logs/configs-a", "training_logs/configs-b", "training_logs/other"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(root.join("training_logs/configs-file"), "").unwrap();
        let rel = |v: Vec<PathBuf>| v.iter().map(|p| p.strip_prefix(root).unwrap().display().to_string()).collect::<Vec<_>>();
        assert_eq!(rel(Manifest::default().overlay_dirs(root)), ["configs", "training_logs/configs-a", "training_logs/configs-b"]);
        assert!(expand(root, "missing/*").is_empty());
        let m = Manifest::default();
        assert_eq!(m.artifacts().collect::<Vec<_>>(), [("point_frustums", "_C*.so")]);
        assert_eq!(m.build_argv("/py")[0], "/py");
    }
}
