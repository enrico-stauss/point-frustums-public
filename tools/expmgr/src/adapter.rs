//! The framework adapter (`[adapter]` of the manifest): what a training is, so that the core speaks only "command +
//! resolved config + run dir". It names the training's command line, how configs are resolved, which config keys are
//! output directories, what a checkpoint is (a file or a directory, when it is complete, its step, the newest one),
//! how a resume passes one, which signal asks the training to stop, and how the neutral multi-process environment
//! and a hardware placement map onto the framework. `kind` picks the defaults; every other key overrides one.
//! `lightning-cli` is today's behaviour (the default); `argv` is a plain command (a numpy or JAX loop, Hydra, ...).
//!
//! An experiment stores the whole adapter it starts with (`experiments.adapter`), and everything about its run reads
//! that copy (`App::adapter_of`): an edit of the manifest changes later starts only. A stored copy outlives binaries:
//! a key it lacks takes its default, and one this binary does not know is ignored, so a rollback keeps its runs. A new
//! key that an older binary must not ignore needs a higher `SCHEMA_VERSION` (db/version.rs).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::executor::{Ckpt, Signal};
use crate::manifest::{glob_match, placeholders};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    #[default]
    LightningCli,
    Argv,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Adapter {
    pub kind: Kind,
    /// The training (argv, run in the worktree): `{python}`, `{module}`, `{config}`, `{run_dir}`, `{worktree}`
    pub train: Vec<String>,
    /// Resolves config files in order into one complete config on stdout, or fails with the reason on stderr. The
    /// argument `{configs}` stands for `config_arg` once per file. None: a config is stored as given, a single file
    /// at a time
    #[serde(default)]
    pub resolve: Option<Vec<String>>,
    /// Checks an experiment's config (`{config}`, run in the worktree): exit code 0, or fails with the reason on
    /// stderr. None: its configs are not checked, which is said and not taken for valid
    #[serde(default)]
    pub validate: Option<Vec<String>>,
    /// The arguments of one file in `{configs}` (`{file}`)
    pub config_arg: Vec<String>,
    /// Config keys that name output directories (`key: value` lines): pointed at the run directory at creation
    pub output_keys: Vec<String>,
    /// Config keys whose relative local paths resolve against the repository root at creation (so trainings running in
    /// a worktree read the repository's data and locks see absolute locations)
    #[serde(default)]
    pub path_keys: Vec<String>,
    pub checkpoints: Checkpoints,
    /// How a resumed training gets its checkpoint: arguments appended to `train` and variables set, with `{ckpt}`
    /// (absolute path) and `{step}`
    pub resume_args: Vec<String>,
    pub resume_env: BTreeMap<String, String>,
    /// Asks the training to checkpoint and exit; the core escalates to SIGTERM and SIGKILL after the grace periods
    pub stop_signal: StopSignal,
    /// The variables a member of a multi-process launch gets (none: not set)
    pub members: MemberEnv,
    /// Arguments that pass a hardware placement (`{accelerator}`, `{devices}`, `{nodes}`, `{overlay}`: the overlay
    /// file the lightning-cli adapter writes)
    pub hardware_args: Vec<String>,
    /// The name of a run's TensorBoard event files (`*` and `?`), which a pull with `tb` brings; empty: none
    #[serde(default)]
    pub events: String,
    /// The config keys of the training's data stream: a host reads its bucket with credentials scoped to it, and a
    /// host with a cache directory sets the cache keys there
    #[serde(default)]
    pub stream: Option<StreamKeys>,
}

/// Config keys (`key: value` lines) of a streamed dataset: where it is read from, where its chunks are cached, and the
/// cache's size limit
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct StreamKeys {
    pub root: String,
    pub cache_dir: String,
    pub cache_size: String,
}

/// What a checkpoint of a run is (entries found below the run directory)
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Checkpoints {
    /// The name of an entry (`*` and `?`); empty: the training writes none
    pub pattern: String,
    /// Entries are directories (Orbax `<step>/`), not files
    pub directory: bool,
    /// A directory entry is complete once this file exists in it (a commit marker); files are complete
    #[serde(default)]
    pub complete: Option<String>,
    /// The step is the number after the last occurrence of this text in the name ("" : at its start)
    #[serde(default)]
    pub step_after: Option<String>,
    pub newest: Newest,
    /// Among entries of the same time (within 1 s), the one of this name is the newest (Lightning's `last.ckpt`)
    #[serde(default)]
    pub prefer: Option<String>,
    /// The name of an entry overwritten in place every few minutes: a pull policy copies it only for a run that recovers
    /// by itself (`restart_policy`), else only a pull that names it does; it is neither `last` nor `best` of a pull
    #[serde(default)]
    pub rolling: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Newest {
    Mtime,
    Step,
}

/// The stop signals a training may ask for: the ones the local executor's waiter shell survives
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum StopSignal {
    INT,
    TERM,
    HUP,
}

impl StopSignal {
    pub fn signal(self) -> Signal {
        match self {
            Self::INT => Signal::Int,
            Self::TERM => Signal::Term,
            Self::HUP => Signal::Hup,
        }
    }
}

/// Variable names for the neutral description of a multi-process launch (one member per process the executor starts:
/// a node for Lightning, a host for JAX)
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct MemberEnv {
    pub coordinator: Option<String>,
    pub port: Option<String>,
    pub count: Option<String>,
    pub id: Option<String>,
}

/// A member of a multi-process launch as an executor describes it
pub struct Member {
    pub coordinator: String,
    pub port: u16,
    pub count: u32,
    pub id: u32,
}

/// Where a training runs, as a launch property (A1)
pub struct Placement {
    pub accelerator: String,
    pub devices: u32,
    pub nodes: u32,
}

/// What an adapter makes of a placement: arguments for the training, and a file (name, text) to write into the run
/// directory first
#[derive(Debug, PartialEq)]
pub struct HardwareOverlay {
    pub args: Vec<String>,
    pub file: Option<(String, String)>,
}

/// The lightning-cli adapter's overlay file (a second `--config`), so that the experiment's own config stays portable
const LIGHTNING_OVERLAY: &str = "launch-overrides.yaml";

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

impl Adapter {
    pub fn defaults(kind: Kind) -> Self {
        match kind {
            Kind::LightningCli => Self {
                kind,
                train: strings(&["{python}", "-P", "-m", "expmgr.launch", "fit", "--config", "{config}"]),
                resolve: Some(strings(&["{python}", "-P", "-m", "{module}", "fit", "{configs}", "--print_config"])),
                validate: Some(strings(&["{python}", "-P", "-m", "{module}", "fit", "--config", "{config}", "--print_config"])),
                config_arg: strings(&["--config", "{file}"]),
                output_keys: strings(&["default_root_dir", "save_dir"]),
                path_keys: vec![],
                checkpoints: Checkpoints {
                    pattern: "*.ckpt".into(),
                    directory: false,
                    complete: None,
                    step_after: Some("step=".into()),
                    newest: Newest::Mtime,
                    prefer: Some("last.ckpt".into()),
                    rolling: None,
                },
                resume_args: vec![],
                resume_env: BTreeMap::from([("EXPMGR_RESUME".into(), "{ckpt}".into())]),
                stop_signal: StopSignal::INT,
                members: MemberEnv {
                    coordinator: Some("MASTER_ADDR".into()),
                    port: Some("MASTER_PORT".into()),
                    count: None, // num_nodes comes with the hardware overlay
                    id: Some("NODE_RANK".into()),
                },
                hardware_args: strings(&["--config", "{overlay}"]),
                events: "events.out.tfevents.*".into(),
                stream: None,
            },
            Kind::Argv => Self {
                kind,
                train: vec![],
                resolve: None,
                validate: None,
                config_arg: strings(&["{file}"]),
                output_keys: vec![],
                path_keys: vec![],
                checkpoints: Checkpoints {
                    pattern: String::new(),
                    directory: false,
                    complete: None,
                    step_after: None,
                    newest: Newest::Mtime,
                    prefer: None,
                    rolling: None,
                },
                resume_args: vec![],
                resume_env: BTreeMap::new(),
                stop_signal: StopSignal::INT,
                members: MemberEnv::default(),
                hardware_args: vec![],
                events: String::new(),
                stream: None,
            },
        }
    }

    /// The copy an experiment stored at its start
    pub fn from_stored(text: &str) -> Result<Self> {
        Ok(over_defaults(serde_json::from_str(text)?)?)
    }

    pub fn validate(&self, module: &str) -> Result<()> {
        ensure!(!self.train.is_empty(), "adapter.train is empty: name the command that runs a training");
        ensure!(self.kind != Kind::LightningCli || !module.is_empty(), "train.module is empty (the lightning-cli adapter runs it)");
        let known = |what: &str, args: &[String], names: &[&str]| -> Result<()> {
            for a in args {
                crate::manifest::pieces(a).with_context(|| format!("adapter.{what}"))?;
                for name in placeholders(a) {
                    ensure!(names.contains(&name), "adapter.{what}: unknown placeholder {{{name}}} (known: {names:?})");
                }
            }
            Ok(())
        };
        let common = ["python", "module", "worktree"];
        known("train", &self.train, &[&common[..], &["config", "run_dir"]].concat())?;
        known("resolve", self.resolve.as_deref().unwrap_or_default(), &[&common[..], &["configs"]].concat())?;
        known("validate", self.validate.as_deref().unwrap_or_default(), &[&common[..], &["config"]].concat())?;
        known("config_arg", &self.config_arg, &["file"])?;
        known("resume_args", &self.resume_args, &["ckpt", "step"])?;
        known("resume_env", &self.resume_env.values().cloned().collect::<Vec<_>>(), &["ckpt", "step"])?;
        known("hardware_args", &self.hardware_args, &["accelerator", "devices", "nodes", "overlay"])?;
        if let Some(resolve) = &self.resolve {
            ensure!(resolve.iter().any(|a| a == "{configs}"), "adapter.resolve: no {{configs}} argument for the files");
        }
        if let Some(validate) = &self.validate {
            ensure!(validate.iter().any(|a| placeholders(a).contains(&"config")), "adapter.validate: no argument names the {{config}} to check");
        }
        let c = &self.checkpoints;
        ensure!(c.complete.is_none() || c.directory, "adapter.checkpoints.complete: a marker needs directory entries");
        ensure!(!c.pattern.contains('/'), "adapter.checkpoints.pattern: a name, not a path ({:?})", c.pattern);
        Ok(())
    }

    /// The resolve command for config files (relative to the worktree or absolute), in order; None without a resolver
    pub fn resolve_argv(&self, vars: &HashMap<String, String>, files: &[&str]) -> Result<Option<Vec<String>>> {
        let Some(resolve) = &self.resolve else { return Ok(None) };
        let mut argv = vec![];
        for a in resolve {
            if a != "{configs}" {
                argv.push(crate::jobs::expand(a, vars)?);
                continue;
            }
            for file in files {
                let file_vars = HashMap::from([("file".to_string(), file.to_string())]);
                for f in &self.config_arg {
                    argv.push(crate::jobs::expand(f, &file_vars)?);
                }
            }
        }
        Ok(Some(argv))
    }

    /// The training's argv and its extra variables; a resume passes a checkpoint (absolute path, step)
    pub fn train_argv(&self, vars: &HashMap<String, String>, resume: Option<(&Path, Option<u64>)>) -> Result<(Vec<String>, Vec<(String, String)>)> {
        let mut argv: Vec<String> = self.train.iter().map(|a| crate::jobs::expand(a, vars)).collect::<Result<_>>()?;
        let mut env = vec![];
        if let Some((ckpt, step)) = resume {
            let mut v = HashMap::from([("ckpt".to_string(), ckpt.display().to_string())]);
            if let Some(step) = step {
                v.insert("step".into(), step.to_string());
            }
            for a in &self.resume_args {
                argv.push(crate::jobs::expand(a, &v).context("adapter.resume_args")?);
            }
            for (k, t) in &self.resume_env {
                env.push((k.clone(), crate::jobs::expand(t, &v).context("adapter.resume_env")?));
            }
        }
        Ok((argv, env))
    }

    /// Whether a resume needs the checkpoint's step
    pub fn resume_needs_step(&self) -> bool {
        self.resume_args.iter().chain(self.resume_env.values()).any(|a| placeholders(a).contains(&"step"))
    }

    /// The variables of a member of a multi-process launch
    pub fn member_env(&self, m: &Member) -> Vec<(String, String)> {
        let e = &self.members;
        [(&e.coordinator, m.coordinator.clone()), (&e.port, m.port.to_string()), (&e.count, m.count.to_string()), (&e.id, m.id.to_string())]
            .into_iter()
            .filter_map(|(name, value)| Some((name.clone()?, value)))
            .collect()
    }

    /// A placement as the framework takes it (the lightning-cli adapter: a `trainer` overlay passed as a second config)
    pub fn hardware(&self, p: &Placement, run_dir: &Path) -> Result<HardwareOverlay> {
        let file = (self.kind == Kind::LightningCli).then(|| {
            let strategy = if p.devices * p.nodes > 1 { "\n  strategy: ddp" } else { "" };
            let text = format!("trainer:\n  accelerator: {}\n  devices: {}\n  num_nodes: {}{strategy}\n", p.accelerator, p.devices, p.nodes);
            (LIGHTNING_OVERLAY.to_string(), text)
        });
        let vars = HashMap::from([
            ("accelerator".to_string(), p.accelerator.clone()),
            ("devices".into(), p.devices.to_string()),
            ("nodes".into(), p.nodes.to_string()),
            ("overlay".into(), run_dir.join(LIGHTNING_OVERLAY).display().to_string()),
        ]);
        let args = self.hardware_args.iter().map(|a| crate::jobs::expand(a, &vars)).collect::<Result<_>>()?;
        Ok(HardwareOverlay { args, file })
    }

    /// The config with its output directories pointed at the run directory and relative `path_keys` resolved against
    /// `repo`
    pub fn rewrite_paths(&self, config: &str, run_dir: &Path, repo: &Path) -> String {
        let run = run_dir.display().to_string();
        let mut out: Vec<String> = config
            .lines()
            .map(|line| {
                let trimmed = line.trim_start();
                let indent = &line[..line.len() - trimmed.len()];
                for key in &self.output_keys {
                    if let Some(rest) = yaml_key_rest(trimmed, key) {
                        let value = rest.trim();
                        if !value.is_empty() && value != "null" {
                            return format!("{indent}{key}: {run}");
                        }
                    }
                }
                for key in &self.path_keys {
                    if let Some(rest) = yaml_key_rest(trimmed, key) {
                        if let Some(resolved) = resolve_relative_yaml_path(rest, repo) {
                            return format!("{indent}{key}: {resolved}");
                        }
                    }
                }
                line.to_string()
            })
            .collect();
        if config.ends_with('\n') {
            out.push(String::new());
        }
        out.join("\n")
    }
}

/// The config with the `key: value` lines of each key in `values` set to its value (every line of that key, at any
/// depth); the other lines stay as they are
pub fn set_keys(config: &str, values: &[(&str, &str)]) -> String {
    let mut out: Vec<String> = config
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            let indent = &line[..line.len() - trimmed.len()];
            match values.iter().find(|(key, _)| yaml_key_rest(trimmed, key).is_some()) {
                Some((key, value)) => format!("{indent}{key}: {value}"),
                None => line.to_string(),
            }
        })
        .collect();
    if config.ends_with('\n') {
        out.push(String::new());
    }
    out.join("\n")
}

/// The first value of `key` in the config (unquoted, without a comment); None if it has none or it is null
pub fn key_value(config: &str, key: &str) -> Option<String> {
    let rest = config.lines().find_map(|l| yaml_key_rest(l.trim_start(), key))?;
    let v = rest.split(" #").next().unwrap_or(rest).trim().trim_matches(['"', '\'']);
    (!v.is_empty() && !matches!(v, "null" | "~")).then(|| v.to_string())
}

/// The value portion of a `key: ...` YAML mapping line
fn yaml_key_rest<'a>(trimmed: &'a str, key: &str) -> Option<&'a str> {
    let rest = trimmed.strip_prefix(key)?.strip_prefix(':')?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then_some(rest)
}

/// Resolve a relative local path from a YAML scalar against `base`; absolute paths, URIs and nulls stay as given
fn resolve_relative_yaml_path(raw: &str, base: &Path) -> Option<String> {
    let v = raw.trim();
    let unquoted = match (v.as_bytes().first(), v.as_bytes().last()) {
        (Some(b'\''), Some(b'\'')) if v.len() >= 2 => &v[1..v.len() - 1],
        (Some(b'"'), Some(b'"')) if v.len() >= 2 => &v[1..v.len() - 1],
        _ => v.split(" #").next().unwrap_or(v).trim(),
    };
    if unquoted.is_empty() || matches!(unquoted, "null" | "~") || unquoted.contains("://") {
        return None;
    }
    let p = Path::new(unquoted);
    // Rooted without a drive (`/data` on Windows) is the user's absolute path too, not one below the repository
    if p.is_absolute() || p.has_root() {
        return None;
    }
    let joined = if let Some(rest) = unquoted.strip_prefix("~/") {
        crate::files::home_dir()?.join(rest)
    } else {
        base.join(p)
    };
    if !joined.is_absolute() {
        return None;
    }
    let resolved = crate::locks::canonical(&joined).display().to_string();
    Some(if resolved.contains([' ', ':', '#']) { format!("{resolved:?}") } else { resolved })
}

/// `[adapter]` of a manifest: the defaults of its `kind` with the given keys over them; an unknown key is refused
pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Adapter, D::Error> {
    use serde::de::Error;
    let given = Map::deserialize(d)?;
    let adapter = over_defaults(given.clone()).map_err(D::Error::custom)?;
    match unknown_key(&given, &serde_json::to_value(&adapter).map_err(D::Error::custom)?) {
        Some(key) => Err(D::Error::custom(format!("adapter.{key}: no such key (README, The framework adapter, lists them)"))),
        None => Ok(adapter),
    }
}

/// The defaults of the given `kind` with the given keys over them (tables merged key by key); unknown keys are ignored
fn over_defaults(given: Map<String, Value>) -> serde_json::Result<Adapter> {
    let kind = given.get("kind").map_or(Ok(Kind::default()), Kind::deserialize)?;
    let mut merged = serde_json::to_value(Adapter::defaults(kind))?;
    merge(&mut merged, Value::Object(given));
    serde_json::from_value(merged)
}

fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(base), Value::Object(over)) => {
            for (k, v) in over {
                match base.get_mut(&k) {
                    Some(b) if k != "resume_env" => merge(b, v),
                    _ => drop(base.insert(k, v)),
                }
            }
        }
        (base, over) => *base = over,
    }
}

/// The first key of `given` that the adapter read from it does not have
fn unknown_key(given: &Map<String, Value>, read: &Value) -> Option<String> {
    given.iter().find_map(|(k, v)| match (read.get(k), v) {
        (None, _) => Some(k.clone()),
        (Some(read), Value::Object(v)) => unknown_key(v, read).map(|key| format!("{k}.{key}")),
        _ => None,
    })
}

impl Checkpoints {
    fn matches(&self, path: &Path) -> bool {
        path.file_name().is_some_and(|n| glob_match(&self.pattern, &n.to_string_lossy()))
    }

    /// The step in an entry's name
    pub fn step(&self, rel: &str) -> Option<u64> {
        let after = self.step_after.as_deref()?;
        let name = Path::new(rel).file_name()?.to_string_lossy().to_string();
        let start = if after.is_empty() { 0 } else { name.rfind(after)? + after.len() };
        name[start..].chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok()
    }

    /// The entries below a run directory, sorted by path (one walk; a directory entry sums the files in it)
    pub fn list(&self, run_dir: &Path) -> Vec<Ckpt> {
        if self.pattern.is_empty() {
            return vec![];
        }
        // Not the part of a file whose pull dropped
        let whole = |p: &Path| !p.components().any(|c| c.as_os_str() == crate::ssh::PARTIAL_DIR);
        let files = crate::files::walk([run_dir.to_path_buf()], |p| whole(p) && (self.directory || self.matches(p)))
            .into_iter()
            .map(|(path, meta)| (crate::files::rel_slash(&path, run_dir), meta.len(), crate::files::mtime(&meta)));
        self.entries(files, |entry, marker| run_dir.join(entry).join(marker).exists())
    }

    /// The entries made of a run's files (`rel` with '/', bytes, mtime), sorted by path; `has` tells whether an entry
    /// holds its completion marker
    pub fn entries(&self, files: impl IntoIterator<Item = (String, u64, f64)>, has: impl Fn(&str, &str) -> bool) -> Vec<Ckpt> {
        let mut entries: BTreeMap<String, (u64, f64)> = BTreeMap::new();
        for (rel, bytes, mtime) in files {
            let entry = if self.directory {
                // The nearest matching directory above the file, below the run directory
                Path::new(&rel).ancestors().skip(1).filter(|a| !a.as_os_str().is_empty()).find(|a| self.matches(a))
            } else {
                Some(Path::new(&rel)).filter(|p| self.matches(p))
            };
            let Some(entry) = entry else { continue };
            let e = entries.entry(entry.to_string_lossy().replace('\\', "/")).or_insert((0, 0.0));
            e.0 += bytes;
            e.1 = e.1.max(mtime);
        }
        entries
            .into_iter()
            .map(|(rel, (bytes, mtime))| {
                let complete = self.complete.as_ref().is_none_or(|marker| has(&rel, marker));
                Ckpt { step: self.step(&rel), rel, bytes, mtime, complete }
            })
            .collect()
    }

    /// The newest complete one of a run's entries
    pub fn newest(&self, entries: Vec<Ckpt>) -> Option<Ckpt> {
        let preferred = |c: &Ckpt| self.prefer.as_deref().is_some_and(|p| Path::new(&c.rel).file_name().is_some_and(|n| n == p));
        let mut best: Option<Ckpt> = None;
        for c in entries.into_iter().filter(|c| c.complete) {
            let better = best.as_ref().is_none_or(|b| match self.newest {
                Newest::Step => (c.step, c.mtime) > (b.step, b.mtime),
                Newest::Mtime => c.mtime > b.mtime + 1.0 || ((c.mtime - b.mtime).abs() <= 1.0 && preferred(&c) && !preferred(b)),
            });
            if better {
                best = Some(c);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Adapter> {
        let m = crate::manifest::Manifest::parse(&format!("[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n{text}"))?;
        Ok(m.adapter)
    }

    #[test]
    fn lightning_cli_is_the_default_and_keys_override_it() {
        assert_eq!(parse("").unwrap(), Adapter::defaults(Kind::LightningCli));
        let a = parse("[adapter]\nstop_signal = \"TERM\"\n[adapter.checkpoints]\nprefer = \"best.ckpt\"\n").unwrap();
        assert_eq!((a.stop_signal, a.checkpoints.prefer.as_deref(), a.checkpoints.pattern.as_str()), (StopSignal::TERM, Some("best.ckpt"), "*.ckpt"));
        let vars = HashMap::from([("python".to_string(), "py".to_string()), ("module".into(), "m".into())]);
        let argv = a.resolve_argv(&vars, &["base.yaml", "/o.yaml"]).unwrap().unwrap();
        assert_eq!(argv.join(" "), "py -P -m m fit --config base.yaml --config /o.yaml --print_config");
        assert_eq!(a.validate.unwrap().join(" "), "{python} -P -m {module} fit --config {config} --print_config");
        let err = |t: &str| format!("{:#}", parse(t).unwrap_err());
        assert!(err("[adapter]\nkind = \"argv\"\n").contains("adapter.train is empty"));
        assert!(err("[adapter]\nstop_signal = \"USR1\"\n").contains("USR1"));
        assert!(err("[adapter]\ntrain = [\"{nope}\"]\n").contains("unknown placeholder {nope}"));
        for (text, key) in [("[adapter]\nlogs = 1\n", "adapter.logs"), ("[adapter.checkpoints]\nsize = 1\n", "adapter.checkpoints.size")] {
            assert!(err(text).contains(&format!("{key}: no such key")), "unknown keys are refused: {}", err(text));
        }
        assert!(err("[adapter]\nvalidate = [\"{python}\", \"check.py\"]\n").contains("adapter.validate: no argument names the {config}"));
        assert!(err("[adapter]\nvalidate = [\"{config}\", \"{run_dir}\"]\n").contains("unknown placeholder {run_dir}"));
        assert_eq!(parse("[adapter]\nkind = \"argv\"\ntrain = [\"t\"]\n").unwrap().validate, None);
    }

    /// A stored adapter is read by older and newer binaries: a key it lacks takes the default of its kind, one that is
    /// not known here is ignored at every depth, and a value that is not known is an error
    #[test]
    fn stored_adapters_of_other_versions_are_read() {
        let a = parse("[adapter]\nkind = \"argv\"\ntrain = [\"t\"]\nresume_env = { CKPT = \"{ckpt}\" }\n[adapter.stream]\nroot = \"r\"\ncache_dir = \"d\"\ncache_size = \"s\"\n").unwrap();
        let mut stored = serde_json::to_value(&a).unwrap();
        assert_eq!(Adapter::from_stored(&stored.to_string()).unwrap(), a);
        stored["later"] = serde_json::json!({"x": 1});
        stored["checkpoints"]["later"] = serde_json::json!(true);
        stored["stream"]["later"] = serde_json::json!(true);
        stored.as_object_mut().unwrap().remove("validate");
        stored["checkpoints"].as_object_mut().unwrap().remove("newest");
        assert_eq!(Adapter::from_stored(&stored.to_string()).unwrap(), a);
        let lightning = Adapter::from_stored(r#"{"checkpoints": {"prefer": null}}"#).unwrap();
        assert_eq!((lightning.validate, lightning.checkpoints.prefer), (Adapter::defaults(Kind::LightningCli).validate, None));
        stored["stop_signal"] = serde_json::json!("USR1");
        assert!(Adapter::from_stored(&stored.to_string()).unwrap_err().to_string().contains("USR1"));
    }

    #[cfg(windows)]
    #[test]
    fn relative_paths_become_quoted_windows_paths() {
        let dir = tempfile::tempdir().unwrap();
        let repo = crate::files::canonicalize(dir.path()).unwrap();
        let config = "data:\n  init_args:\n    streaming_data_root: litdata/./foo/../stream\n    abs_root: /abs/stream\n";
        let a = parse("[adapter]\npath_keys = [\"streaming_data_root\", \"abs_root\"]\n").unwrap();
        let out = a.rewrite_paths(config, Path::new("C:/new/run"), &repo);
        let root: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        let args = &root["data"]["init_args"];
        assert_eq!(args["streaming_data_root"].as_str(), Some(repo.join("litdata").join("stream").to_str().unwrap()), "{out}");
        assert_eq!(args["abs_root"].as_str(), Some("/abs/stream"), "rooted: left as it is");
    }

    /// Unix paths: `/abs/stream` is no absolute path on Windows (see the Windows test above)
    #[cfg(unix)]
    #[test]
    fn output_and_relative_paths_are_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let repo = crate::files::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(repo.join("litdata/real")).unwrap();
        std::os::unix::fs::symlink(repo.join("litdata/real"), repo.join("litdata/link")).unwrap();

        let config = concat!(
            "trainer:\n",
            "  default_root_dir: /old\n",
            "  logger:\n",
            "  - class_path: X\n",
            "    init_args:\n",
            "      save_dir: /old/x\n",
            "      sub_dir: null\n",
            "  monitor: Metric/NDS/val\n",
            "data:\n",
            "  init_args:\n",
            "    streaming_data_root: litdata/./foo/../nuscenes-trainval-lidar\n",
            "    symlink_root: litdata/link/part-1\n",
            "    remote_root: s3://bucket/prefix\n",
            "    abs_root: /abs/stream\n",
            "    data_root: null\n",
            "    quoted_root: 'litdata/quoted' \n",
            "    commented_root: litdata/commented  # trailing note\n",
            "    empty_root: ''\n",
        );
        let a = parse(
            "[adapter]\npath_keys = [\"streaming_data_root\", \"symlink_root\", \"remote_root\", \
             \"abs_root\", \"data_root\", \"quoted_root\", \"commented_root\", \"empty_root\"]\n",
        )
        .unwrap();
        let out = a.rewrite_paths(config, Path::new("/new/run"), dir.path());
        assert_eq!(
            out,
            format!(
                concat!(
                    "trainer:\n",
                    "  default_root_dir: /new/run\n",
                    "  logger:\n",
                    "  - class_path: X\n",
                    "    init_args:\n",
                    "      save_dir: /new/run\n",
                    "      sub_dir: null\n",
                    "  monitor: Metric/NDS/val\n",
                    "data:\n",
                    "  init_args:\n",
                    "    streaming_data_root: {r}/litdata/nuscenes-trainval-lidar\n",
                    "    symlink_root: {r}/litdata/real/part-1\n",
                    "    remote_root: s3://bucket/prefix\n",
                    "    abs_root: /abs/stream\n",
                    "    data_root: null\n",
                    "    quoted_root: {r}/litdata/quoted\n",
                    "    commented_root: {r}/litdata/commented\n",
                    "    empty_root: ''\n",
                ),
                r = repo.display()
            )
        );
        assert_eq!(Adapter::defaults(Kind::Argv).rewrite_paths(config, Path::new("/new/run"), &repo), config);
    }

    #[test]
    fn keys_are_set_at_any_depth() {
        let config = "data:\n  init_args:\n    streaming_cache_dir: null  # a note\n    streaming_cache_size: 16GB\n    other_cache_dir: x\n";
        let set = set_keys(config, &[("streaming_cache_dir", "/c/cache"), ("streaming_cache_size", "100TB")]);
        assert_eq!(set, "data:\n  init_args:\n    streaming_cache_dir: /c/cache\n    streaming_cache_size: 100TB\n    other_cache_dir: x\n");
        let a = parse("[adapter.stream]\nroot = \"r\"\ncache_dir = \"d\"\ncache_size = \"s\"\n").unwrap();
        assert_eq!(a.stream, Some(StreamKeys { root: "r".into(), cache_dir: "d".into(), cache_size: "s".into() }));
        let config = "data:\n  streaming_data_root: 's3://b/nuscenes/v1'  # bucket\n  streaming_cache_dir: null\n";
        assert_eq!(key_value(config, "streaming_data_root").as_deref(), Some("s3://b/nuscenes/v1"));
        assert_eq!(key_value(config, "streaming_cache_dir"), None);
    }

    #[test]
    fn checkpoint_entries_are_files_or_complete_directories() {
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path();
        let write = |rel: &str| {
            std::fs::create_dir_all(run.join(rel).parent().unwrap()).unwrap();
            std::fs::write(run.join(rel), "abc").unwrap();
        };
        write("lightning_logs/version_0/checkpoints/epoch=0-step=8.ckpt");
        write("lightning_logs/version_0/checkpoints/last.ckpt");
        let lightning = Adapter::defaults(Kind::LightningCli).checkpoints;
        let found = lightning.list(run);
        assert_eq!(found.iter().map(|c| c.step).collect::<Vec<_>>(), [Some(8), None]);
        assert!(lightning.newest(lightning.list(run)).unwrap().rel.ends_with("last.ckpt"), "same time: last.ckpt");

        write("ckpt/step_10/state.npy");
        write("ckpt/step_10/COMMITTED");
        write("ckpt/step_20/state.npy"); // still being written
        let dirs = Checkpoints {
            pattern: "step_*".into(),
            directory: true,
            complete: Some("COMMITTED".into()),
            step_after: Some("step_".into()),
            newest: Newest::Step,
            prefer: None,
            rolling: None,
        };
        let found = dirs.list(run);
        assert_eq!(found.iter().map(|c| (c.rel.as_str(), c.bytes, c.complete)).collect::<Vec<_>>(), [("ckpt/step_10", 6, true), ("ckpt/step_20", 3, false)]);
        assert_eq!(dirs.newest(dirs.list(run)).unwrap().step, Some(10));
    }

    #[test]
    fn placements_and_members_map_onto_the_framework() {
        let lightning = Adapter::defaults(Kind::LightningCli);
        let o = lightning.hardware(&Placement { accelerator: "gpu".into(), devices: 4, nodes: 1 }, Path::new("/run")).unwrap();
        assert_eq!(o.args, ["--config".to_string(), Path::new("/run").join("launch-overrides.yaml").display().to_string()]);
        assert!(o.file.unwrap().1.contains("devices: 4\n  num_nodes: 1\n  strategy: ddp"));
        let member = Member { coordinator: "10.0.0.1".into(), port: 29500, count: 2, id: 1 };
        let env = lightning.member_env(&member);
        assert_eq!(env, [("MASTER_ADDR".to_string(), "10.0.0.1".to_string()), ("MASTER_PORT".into(), "29500".into()), ("NODE_RANK".into(), "1".into())]);
        // A JAX loop: no overlay (it sees its local devices), jax.distributed.initialize from its own variables
        let jax = parse("[adapter]\nkind = \"argv\"\ntrain = [\"{python}\", \"train.py\"]\n[adapter.members]\ncoordinator = \"COORD\"\ncount = \"NPROC\"\nid = \"PID\"\n").unwrap();
        assert_eq!(jax.hardware(&Placement { accelerator: "tpu".into(), devices: 8, nodes: 2 }, Path::new("/run")).unwrap(), HardwareOverlay { args: vec![], file: None });
        assert_eq!(jax.member_env(&member).len(), 3);
    }
}
