//! The project manifest `expmgr.toml` at the root of the main checkout: what expmgr needs to know about the project
//! (its training module, base config, compiled extension, ...). Every key is optional; the defaults are the values
//! expmgr had hard-coded for point-frustums, so a repository without a manifest behaves as before. Precedence: CLI flag
//! > manifest > default.

use std::collections::BTreeMap;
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
    pub jobs: Vec<JobDef>,
    /// Capacity per slot name (counted per executor); merged over DEFAULT_SLOTS
    pub slots: BTreeMap<String, u32>,
    pub locks: Locks,
    pub datasets: Datasets,
    // Sections of later phases: accepted (so that one manifest serves several expmgr versions), not yet used
    #[serde(skip_serializing)]
    pub file_roots: Option<toml::Value>,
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
            jobs: vec![],
            slots: BTreeMap::new(),
            locks: Locks::default(),
            datasets: Datasets::default(),
            file_roots: None,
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

/// Locks and the disk check of jobs (locks.rs)
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Locks {
    /// Space that must stay free on a filesystem after the needs of a job and the reservations of the running ones
    pub disk_margin_gb: f64,
}

impl Default for Locks {
    fn default() -> Self {
        Self { disk_margin_gb: 10.0 }
    }
}

/// The dataset descriptors (`expmgr.dataset/1`) shown on the Data page (datasets.rs)
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Datasets {
    /// Where the descriptors are: paths relative to the repository or absolute, `*` and `?` within a component
    pub descriptors: Vec<String>,
    /// The command that writes the descriptors (`{python}`, `{repo}`; runs in the repository as the built-in job
    /// `datasets.describe`, slot `meta`). It prints the paths of the descriptors it wrote, one per line (or names
    /// them in its result: `{"descriptors": [...]}`). None: no refresh from expmgr
    pub describe: Option<Vec<String>>,
    /// Appended to `describe` for a full refresh (slow: the producer loads the dataset's metadata)
    pub describe_full: Vec<String>,
}

impl Default for Datasets {
    fn default() -> Self {
        Self { descriptors: vec!["litdata/*/dataset.json".into()], describe: None, describe_full: vec![] }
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

/// A job the project offers (`[[jobs]]`): a command expmgr starts detached with validated parameters, in a slot,
/// with progress, result and cancel through files and signals (see jobs.rs)
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JobDef {
    /// Unique name, e.g. `nuscenes.build`
    pub kind: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub scope: Scope,
    /// A name of `[slots]`: at most its capacity of the jobs in it run at once per executor; none: no limit
    #[serde(default)]
    pub slot: Option<String>,
    #[serde(default = "JobDef::default_executor")]
    pub executor: String,
    /// The command, with placeholders (see PLACEHOLDERS); no shell
    pub argv: Vec<String>,
    #[serde(default)]
    pub params: Vec<Param>,
    /// What the job writes (a file; relative to its cwd): `{out}`, removed (and `{out}.partial`) when it is cancelled
    #[serde(default)]
    pub out: Option<String>,
    /// `worktree` (default of the experiment scopes) or `repo`
    #[serde(default)]
    pub cwd: Option<Cwd>,
    /// Locations it reads and writes (absolute paths, `s3://`, `ssh://`): what locks consider (without `check`)
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    /// Run with the path of a JSON file of the parameters appended; prints the check result (see jobs::CheckResult)
    #[serde(default)]
    pub check: Option<Vec<String>>,
    /// After a cancel (SIGTERM to the job's process), the process group gets SIGKILL this much later
    #[serde(default = "JobDef::default_kill_after_s")]
    pub kill_after_s: u64,
    /// A free label (e.g. a dataset id) that pages use to place the job
    #[serde(default)]
    pub group: Option<String>,
    /// The data type the job produces (`ledger/v1`, `frames/v1`, ...): a viewer of that type is offered even before
    /// such data exists
    #[serde(default)]
    pub produces: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    #[default]
    Global,
    Experiment,
    Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Cwd {
    Worktree,
    Repo,
}

/// A parameter of a job (also the type list of plan 3's checks)
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Param {
    pub name: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(rename = "type")]
    pub kind: ParamType,
    #[serde(default)]
    pub default: Option<serde_json::Value>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    /// The values of an enum, the allowed values of a multi
    #[serde(default)]
    pub choices: Vec<String>,
    /// A regular expression the whole string matches
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub help: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ParamType {
    Int,
    Float,
    Bool,
    Enum,
    String,
    Multi,
}

/// Slots every manifest has (capacity 1 unless `[slots]` says otherwise): `analysis` (renders, ledgers), `data`
/// (dataset builds and syncs), `meta` (dataset descriptions, so that a refresh never waits behind a build)
pub const DEFAULT_SLOTS: &[(&str, u32)] = &[("analysis", 1), ("data", 1), ("meta", 1)];

/// The placeholders of job templates (besides `{param.<name>}`), and the scope they need
pub const PLACEHOLDERS: &[(&str, Scope)] = &[
    ("python", Scope::Global),
    ("repo", Scope::Global),
    ("job_id", Scope::Global),
    ("out", Scope::Global),
    ("experiment", Scope::Experiment),
    ("worktree", Scope::Experiment),
    ("run_dir", Scope::Experiment),
    ("config", Scope::Experiment),
    ("ckpt", Scope::Checkpoint),
    ("ckpt_stem", Scope::Checkpoint),
    ("ckpt_mtime", Scope::Checkpoint),
];

impl JobDef {
    fn default_executor() -> String {
        "local".into()
    }

    fn default_kill_after_s() -> u64 {
        5
    }

    pub fn cwd(&self) -> Cwd {
        self.cwd.unwrap_or(if self.scope == Scope::Global { Cwd::Repo } else { Cwd::Worktree })
    }

    fn validate(&self, slots: &BTreeMap<String, u32>) -> Result<()> {
        let k = &self.kind;
        ensure!(
            !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')),
            "jobs.kind: letters, digits and . _ - only ({k:?})"
        );
        ensure!(!self.argv.is_empty(), "jobs {k:?}: argv is empty");
        ensure!(!self.executor.is_empty(), "jobs {k:?}: executor is empty");
        if let Some(slot) = &self.slot {
            ensure!(slots.contains_key(slot), "jobs {k:?}: unknown slot {slot:?} (see [slots])");
        }
        // A data job changes datasets: the locks need to know what it touches
        if self.slot.as_deref() == Some("data") {
            ensure!(
                self.check.is_some() || !self.reads.is_empty() || !self.writes.is_empty(),
                "jobs {k:?}: a job in the data slot declares check or reads/writes"
            );
        }
        if self.scope == Scope::Global {
            ensure!(self.cwd() == Cwd::Repo, "jobs {k:?}: a global job runs in the repository (cwd = \"repo\")");
        }
        let mut names = std::collections::HashSet::new();
        for p in &self.params {
            ensure!(
                !p.name.is_empty() && p.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
                "jobs {k:?}: param name: letters, digits and _ only ({:?})",
                p.name
            );
            ensure!(names.insert(&p.name), "jobs {k:?}: param {:?} appears twice", p.name);
            if matches!(p.kind, ParamType::Enum) {
                ensure!(!p.choices.is_empty(), "jobs {k:?}: enum param {:?} has no choices", p.name);
            }
            if let Some(pattern) = &p.pattern {
                full_match_regex(pattern).with_context(|| format!("jobs {k:?}: param {:?}: pattern", p.name))?;
            }
            if let Some(d) = &p.default {
                p.value(Some(d)).with_context(|| format!("jobs {k:?}: param {:?}: default", p.name))?;
            }
        }
        let check = |what: &str, t: &str, job_id: bool| -> Result<()> {
            pieces(t).with_context(|| format!("jobs {k:?}: {what}"))?;
            for name in placeholders(t) {
                if let Some(param) = name.strip_prefix("param.") {
                    ensure!(names.contains(&param.to_string()), "jobs {k:?}: {what}: no param {param:?}");
                    continue;
                }
                let Some((_, scope)) = PLACEHOLDERS.iter().find(|(n, _)| *n == name) else {
                    anyhow::bail!("jobs {k:?}: {what}: unknown placeholder {{{name}}}");
                };
                ensure!(scope_covers(self.scope, *scope), "jobs {k:?}: {what}: {{{name}}} needs scope {scope:?}");
                ensure!(name != "out" || (self.out.is_some() && what != "out"), "jobs {k:?}: {what}: {{out}} without out");
                ensure!(name != "job_id" || job_id, "jobs {k:?}: {what}: {{job_id}} is not known yet");
            }
            Ok(())
        };
        for a in &self.argv {
            check("argv", a, true)?;
        }
        for a in self.check.iter().flatten() {
            check("check", a, false)?;
        }
        if let Some(out) = &self.out {
            check("out", out, true)?;
        }
        for l in self.reads.iter().chain(&self.writes) {
            check("reads/writes", l, true)?;
        }
        Ok(())
    }
}

/// Whether a job of scope `job` knows the placeholders of scope `needed`
fn scope_covers(job: Scope, needed: Scope) -> bool {
    match needed {
        Scope::Global => true,
        Scope::Experiment => job != Scope::Global,
        Scope::Checkpoint => job == Scope::Checkpoint,
    }
}

/// A piece of a template: text, or a `{name}` placeholder (`{{` and `}}` are literal braces)
#[derive(Debug, PartialEq)]
pub enum Piece<'a> {
    Text(String),
    Var(&'a str),
}

pub fn pieces(t: &str) -> Result<Vec<Piece<'_>>> {
    let mut out = vec![];
    let mut text = String::new();
    let mut rest = t;
    while let Some(c) = rest.chars().next() {
        if rest.starts_with("{{") || rest.starts_with("}}") {
            text.push(c);
            rest = &rest[2..];
        } else if c == '{' {
            let end = rest.find('}').with_context(|| format!("unclosed {{ in {t:?} (a literal brace is {{{{)"))?;
            out.push(Piece::Text(std::mem::take(&mut text)));
            out.push(Piece::Var(&rest[1..end]));
            rest = &rest[end + 1..];
        } else {
            ensure!(c != '}', "a single }} in {t:?} (a literal brace is }}}})");
            text.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out.push(Piece::Text(text));
    Ok(out.into_iter().filter(|p| *p != Piece::Text(String::new())).collect())
}

/// The `{name}` placeholders of a template (none if it is malformed: the manifest validation reports that)
pub fn placeholders(t: &str) -> Vec<&str> {
    pieces(t).unwrap_or_default().into_iter().filter_map(|p| if let Piece::Var(v) = p { Some(v) } else { None }).collect()
}

pub fn full_match_regex(pattern: &str) -> Result<regex_automata::meta::Regex> {
    Ok(regex_automata::meta::Regex::new(&format!("^(?:{pattern})$"))?)
}

impl Param {
    /// The validated value of a parameter (the default if not given): a JSON value of its type. Numbers and booleans
    /// may come as strings (from a form or the command line)
    pub fn value(&self, given: Option<&serde_json::Value>) -> Result<serde_json::Value> {
        use serde_json::Value as V;
        let n = &self.name;
        let v = match given.filter(|v| !v.is_null()).or(self.default.as_ref()) {
            Some(v) => v,
            None => anyhow::bail!("{n}: required"),
        };
        let text = v.as_str().map(str::trim);
        let range = |x: f64| -> Result<()> {
            ensure!(self.min.is_none_or(|m| x >= m), "{n}: at least {}", self.min.unwrap_or_default());
            ensure!(self.max.is_none_or(|m| x <= m), "{n}: at most {}", self.max.unwrap_or_default());
            Ok(())
        };
        Ok(match self.kind {
            ParamType::Int => {
                let x = v.as_i64().or_else(|| text.and_then(|t| t.parse().ok())).with_context(|| format!("{n}: an integer"))?;
                range(x as f64)?;
                V::from(x)
            }
            ParamType::Float => {
                let x = v.as_f64().or_else(|| text.and_then(|t| t.parse().ok())).filter(|x: &f64| x.is_finite());
                let x = x.with_context(|| format!("{n}: a number"))?;
                range(x)?;
                V::from(x)
            }
            ParamType::Bool => V::Bool(match (v.as_bool(), text) {
                (Some(b), _) => b,
                (_, Some("true" | "1" | "yes")) => true,
                (_, Some("false" | "0" | "no")) => false,
                _ => anyhow::bail!("{n}: true or false"),
            }),
            ParamType::Enum => {
                let t = text.with_context(|| format!("{n}: one of {:?}", self.choices))?;
                ensure!(self.choices.iter().any(|c| c == t), "{n}: one of {:?}", self.choices);
                V::from(t)
            }
            ParamType::String => {
                let t = v.as_str().with_context(|| format!("{n}: a string"))?;
                if let Some(p) = &self.pattern {
                    ensure!(full_match_regex(p)?.is_match(t), "{n}: does not match {p:?}");
                }
                V::from(t)
            }
            ParamType::Multi => {
                let items: Vec<String> = match v {
                    V::Array(a) => a.iter().map(|x| x.as_str().map(String::from).with_context(|| format!("{n}: strings"))).collect::<Result<_>>()?,
                    V::String(s) => s.split(',').map(str::trim).filter(|x| !x.is_empty()).map(String::from).collect(),
                    _ => anyhow::bail!("{n}: a list"),
                };
                for i in &items {
                    ensure!(self.choices.is_empty() || self.choices.contains(i), "{n}: {i:?} is not one of {:?}", self.choices);
                    if let Some(p) = &self.pattern {
                        ensure!(full_match_regex(p)?.is_match(i), "{n}: {i:?} does not match {p:?}");
                    }
                }
                V::from(items)
            }
        })
    }
}

/// A validated parameter value as it appears in a command (a multi: comma separated)
pub fn param_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(","),
        other => other.to_string(),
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
        for d in &self.datasets.descriptors {
            ensure!(!d.trim().is_empty(), "datasets.descriptors: empty path");
        }
        if let Some(argv) = &self.datasets.describe {
            ensure!(!argv.is_empty(), "datasets.describe is empty");
        }
        for a in self.datasets.describe.iter().flatten().chain(&self.datasets.describe_full) {
            for name in placeholders(a) {
                ensure!(name == "python" || name == "repo", "datasets.describe: unknown placeholder {{{name}}} (only {{python}} and {{repo}})");
            }
            pieces(a).context("datasets.describe")?;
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
        ensure!(self.locks.disk_margin_gb >= 0.0, "locks.disk_margin_gb: at least 0");
        let slots = self.slots();
        for (name, n) in &slots {
            ensure!(*n >= 1, "slots.{name}: at least 1");
        }
        let mut kinds = std::collections::HashSet::new();
        for j in &self.jobs {
            j.validate(&slots)?;
            ensure!(kinds.insert(&j.kind), "jobs.kind {:?} appears twice", j.kind);
            ensure!(j.kind != crate::datasets::DESCRIBE, "jobs.kind {:?} is built in (see [datasets].describe)", j.kind);
        }
        Ok(())
    }

    /// The slots and their capacities: DEFAULT_SLOTS with `[slots]` over them
    pub fn slots(&self) -> BTreeMap<String, u32> {
        let mut slots: BTreeMap<String, u32> = DEFAULT_SLOTS.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        slots.extend(self.slots.iter().map(|(k, v)| (k.clone(), *v)));
        slots
    }

    pub fn job(&self, kind: &str) -> Option<&JobDef> {
        self.jobs.iter().find(|j| j.kind == kind)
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
        assert!(Manifest::parse("[slots]\nanalysis = 1\n[[jobs]]\nkind = \"x\"\nargv = [\"true\"]\n").is_ok());
        assert!(Manifest::parse("[file_roots]\nx = 1\n").is_ok());
        assert!(Manifest::parse("[datasets]\ny = 2\n").is_err());
        let m = Manifest::parse("[datasets]\ndescribe = [\"{python}\", \"-m\", \"d\", \"--stream\", \"{repo}/s\"]\ndescribe_full = [\"--full\"]\n").unwrap();
        assert_eq!((m.datasets.describe.unwrap().len(), m.datasets.descriptors), (5, Datasets::default().descriptors));
        assert!(Manifest::parse("[datasets]\ndescribe = [\"{config}\"]\n").is_err());
        assert!(Manifest::parse("[datasets]\ndescribe = []\n").is_err());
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
    fn jobs_are_validated() {
        let job = |extra: &str| Manifest::parse(&format!("[[jobs]]\nkind = \"a.b\"\nargv = [\"{{python}}\", \"x\"]\n{extra}"));
        let m = job("scope = \"checkpoint\"\nslot = \"analysis\"\nproduces = \"ledger/v1\"\nout = \"{run_dir}/{ckpt_stem}-{param.n}.db\"\n[[jobs.params]]\nname = \"n\"\ntype = \"int\"\ndefault = 600\n").unwrap();
        let j = &m.jobs[0];
        assert_eq!((j.scope, j.cwd(), j.kill_after_s, j.executor.as_str()), (Scope::Checkpoint, Cwd::Worktree, 5, "local"));
        assert_eq!(m.job("a.b").unwrap().produces.as_deref(), Some("ledger/v1"));
        assert_eq!(m.slots()["meta"], 1);
        assert!(job("slot = \"gpu\"\n").is_err(), "unknown slot");
        assert!(Manifest::parse("[slots]\ngpu = 2\n[[jobs]]\nkind = \"a\"\nargv = [\"x\"]\nslot = \"gpu\"\n").is_ok());
        assert!(job("slot = \"data\"\n").is_err(), "a data job declares what it touches");
        assert!(job("slot = \"data\"\nwrites = [\"s3://b/p\"]\n").is_ok());
        assert!(job("slot = \"data\"\ncheck = [\"{python}\", \"-m\", \"c\"]\n").is_ok());
        assert!(job("out = \"{ckpt}.db\"\n").is_err(), "a global job has no checkpoint");
        assert!(job("out = \"{nope}\"\n").is_err());
        assert!(job("out = \"{param.n}\"\n").is_err(), "no such param");
        assert!(job("check = [\"c\", \"{job_id}\"]\n").is_err(), "the check runs before the job exists");
        assert!(job("check = [\"c\", \"{out}\"]\n").is_err(), "no out");
        assert!(job("cwd = \"worktree\"\n").is_err(), "a global job runs in the repository");
        assert!(job("[[jobs.params]]\nname = \"e\"\ntype = \"enum\"\n").is_err(), "an enum has choices");
        assert!(job("[[jobs.params]]\nname = \"s\"\ntype = \"string\"\npattern = \"(\"\n").is_err());
        assert!(job("[[jobs.params]]\nname = \"n\"\ntype = \"int\"\nmax = 3\ndefault = 5\n").is_err(), "default out of range");
        assert!(Manifest::parse("[[jobs]]\nkind = \"a\"\nargv = [\"x\"]\n[[jobs]]\nkind = \"a\"\nargv = [\"y\"]\n").is_err());
        assert!(Manifest::parse("[[jobs]]\nkind = \"a\"\nargv = [\"print({{1: 2}})\"]\n").is_ok());
        assert!(Manifest::parse("[[jobs]]\nkind = \"a\"\nargv = [\"print({1: 2})\"]\n").is_err());
    }

    #[test]
    fn param_values() {
        let p = |t: &str| -> Param { toml::from_str(t).unwrap() };
        let int = p("name = \"n\"\ntype = \"int\"\nmin = 1\nmax = 10\n");
        assert_eq!(int.value(Some(&serde_json::json!("7"))).unwrap(), 7);
        assert!(int.value(Some(&serde_json::json!(11))).is_err() && int.value(None).is_err() && int.value(Some(&serde_json::json!(1.5))).is_err());
        let multi = p("name = \"m\"\ntype = \"multi\"\nchoices = [\"a\", \"b\"]\ndefault = [\"a\"]\n");
        assert_eq!(multi.value(None).unwrap(), serde_json::json!(["a"]));
        assert_eq!(param_text(&multi.value(Some(&serde_json::json!("a, b"))).unwrap()), "a,b");
        assert!(multi.value(Some(&serde_json::json!(["c"]))).is_err());
        let s = p("name = \"s\"\ntype = \"string\"\npattern = \"[a-z]+\"\n");
        assert!(s.value(Some(&serde_json::json!("abc"))).is_ok() && s.value(Some(&serde_json::json!("abc1"))).is_err());
        let b = p("name = \"b\"\ntype = \"bool\"\ndefault = false\n");
        assert_eq!(b.value(Some(&serde_json::json!("true"))).unwrap(), true);
        let e = p("name = \"e\"\ntype = \"enum\"\nchoices = [\"val\", \"train\"]\n");
        assert!(e.value(Some(&serde_json::json!("val"))).is_ok() && e.value(Some(&serde_json::json!("test"))).is_err());
        let f = p("name = \"f\"\ntype = \"float\"\n");
        assert_eq!(param_text(&f.value(Some(&serde_json::json!(0.5))).unwrap()), "0.5");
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
