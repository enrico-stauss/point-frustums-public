//! `expmgr init <template>`: the files of a project that expmgr can train at once (templates/, which are the examples of
//! the README too), and what to do next. Needs no server and no repository yet.

use std::io::Write;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;

use crate::manifest::{FILE, VENV_PYTHON};

/// What a project is written in
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum Template {
    /// A loop in plain Python: the start for every framework without a template
    Plain,
    /// A PyTorch loop, as one process or under torchrun
    Torch,
    /// A Hugging Face Trainer
    Huggingface,
    /// A JAX loop with Flax and Optax
    Jax,
    /// A PyTorch Lightning project with its LightningCLI
    Lightning,
}

/// Runs and state, the environment and Python's caches: nothing of them belongs into a commit, and every start commits
const IGNORED: [&str; 3] = ["training_logs/", ".venv/", "__pycache__/"];

macro_rules! template {
    ($name:literal, $config:literal) => {
        [
            (FILE, include_str!(concat!("../../templates/", $name, "/expmgr.toml"))),
            ("train.py", include_str!(concat!("../../templates/", $name, "/train.py"))),
            ($config, include_str!(concat!("../../templates/", $name, "/", $config))),
        ]
    };
}

impl Template {
    /// The files by name; the first is the manifest
    pub fn files(self) -> [(&'static str, String); 3] {
        let files = match self {
            Self::Plain => template!("plain", "config.toml"),
            Self::Torch => template!("torch", "config.toml"),
            Self::Huggingface => template!("huggingface", "config.yaml"),
            Self::Jax => template!("jax", "config.toml"),
            Self::Lightning => template!("lightning", "config.yaml"),
        };
        // Git may have checked them out with the line ends of Windows
        files.map(|(name, text)| (name, text.replace("\r\n", "\n")))
    }

    fn packages(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Torch => "torch",
            Self::Huggingface => "torch transformers accelerate",
            Self::Jax => "jax flax optax",
            Self::Lightning => "torch pytorch-lightning \"jsonargparse[signatures]\"",
        }
    }
}

/// Write the template into `dir`, the root of a repository or of what will be one; a file that has the template's content
/// already stays, so an interrupted init is finished by the next one. Returns the next commands
pub fn init(template: Template, dir: &Path, expmgr: &str) -> Result<String> {
    let dir = crate::files::canonicalize(dir).with_context(|| format!("no such directory {}", dir.display()))?;
    let root = crate::settings::main_checkout(&dir).ok();
    if let Some(root) = &root {
        let root = crate::files::canonicalize(root)?;
        ensure!(root == dir, "{FILE} belongs into the root of the repository: run `expmgr init` in {}", root.display());
    }
    let files = template.files();
    let there = |name: &str| std::fs::symlink_metadata(dir.join(name)).is_ok();
    let same = |name: &str, text: &str| std::fs::read_to_string(dir.join(name)).is_ok_and(|t| t.replace("\r\n", "\n") == text);
    let taken: Vec<&str> = files.iter().filter(|(name, text)| there(name) && !same(name, text)).map(|(name, _)| *name).collect();
    if !taken.is_empty() {
        bail!(
            "nothing was written, as {} has its own {}. Run `expmgr init` in an empty directory to see the template; a script \
             you have needs only an {FILE} (tools/expmgr/README.md, A plain training loop)",
            dir.display(),
            taken.join(", ")
        );
    }
    let mut written = ignore(&dir)?;
    for (name, text) in files.iter().filter(|(name, _)| !there(name)) {
        // Also fails if the file came meanwhile
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(name)).with_context(|| format!("write {name}"))?;
        file.write_all(text.as_bytes())?;
        written.push(name);
    }
    let wrote = if written.is_empty() { "everything was there already".into() } else { format!("wrote {}", written.join(", ")) };
    Ok(format!("{}: {wrote}\n\nNext, in this directory:\n{}", dir.display(), next(template, &dir, root.is_some(), expmgr)))
}

/// Append the lines that .gitignore lacks
fn ignore(dir: &Path) -> Result<Vec<&'static str>> {
    let path = dir.join(".gitignore");
    let text = if path.exists() { std::fs::read_to_string(&path).context("read .gitignore")? } else { String::new() };
    let has = |line: &str| text.lines().any(|l| l.trim().trim_matches('/') == line.trim_matches('/'));
    let missing: String = IGNORED.iter().filter(|line| !has(line)).map(|line| format!("{line}\n")).collect();
    if missing.is_empty() {
        return Ok(vec![]);
    }
    let gap = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
    std::fs::OpenOptions::new().create(true).append(true).open(&path)?.write_all(format!("{gap}{missing}").as_bytes())?;
    Ok(vec![".gitignore"])
}

fn next(template: Template, dir: &Path, repository: bool, expmgr: &str) -> String {
    let mut steps: Vec<(String, &str)> = vec![];
    if !repository {
        steps.push(("git init -b main".into(), "Every experiment is a branch"));
    }
    if !dir.join(VENV_PYTHON).exists() {
        let python = if cfg!(windows) { "python" } else { "python3" };
        steps.push((format!("{python} -m venv .venv"), "Python 3.11 or newer; an environment elsewhere: name its interpreter in expmgr.toml"));
    }
    if !template.packages().is_empty() {
        // cmd.exe takes a slash in a program's path for an option
        let python = if cfg!(windows) { VENV_PYTHON.replace('/', "\\") } else { VENV_PYTHON.into() };
        steps.push((format!("{python} -m pip install {}", template.packages()), "Unless they are installed"));
    }
    let files = template.files().map(|(name, _)| name).join(" ");
    steps.push((format!("git add .gitignore {files}"), "An experiment starts from a commit"));
    steps.push(("git commit -m \"Train with expmgr\"".into(), ""));
    steps.push((format!("{expmgr} serve"), "Keeps running: the next commands in another terminal"));
    // Experiments start from `main` unless told otherwise
    let branch = Command::new("git").args(["symbolic-ref", "--short", "HEAD"]).current_dir(dir).output().ok();
    let branch = branch.filter(|out| repository && out.status.success()).map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string());
    let base = branch.filter(|b| b != "main").map(|b| format!(" --base {b}")).unwrap_or_default();
    steps.push((format!("{expmgr} new first/run --wait{base}"), "A worktree, a branch and a config of its own"));
    steps.push((format!("{expmgr} start first/run"), ""));
    steps.push((format!("{expmgr} open"), "The live charts in the browser"));
    steps.iter().map(|(command, why)| if why.is_empty() { format!("  {command}\n") } else { format!("  # {why}\n  {command}\n") }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configformat::Format;
    use crate::manifest::Manifest;

    fn listing(dir: &Path) -> Vec<(String, String)> {
        let entry = |e: std::fs::DirEntry| (e.file_name().to_string_lossy().into(), std::fs::read_to_string(e.path()).unwrap_or_default());
        let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| entry(e.unwrap())).collect();
        all.sort();
        all
    }

    /// The server takes the manifest, whose config is there and readable, and whose checkpoints can be resumed
    #[test]
    fn every_template_is_a_project() {
        for template in Template::value_variants() {
            let dir = tempfile::tempdir().unwrap();
            init(*template, dir.path(), "expmgr").unwrap();
            let m = Manifest::load(dir.path()).unwrap_or_else(|e| panic!("{template:?}: {e:#}"));
            let config = std::fs::read_to_string(dir.path().join(&m.train.base_config)).unwrap();
            assert!(Format::of(&m.train.base_config).parse(&config).unwrap().is_mapping(), "{template:?}");
            assert!(!m.adapter.checkpoints.pattern.is_empty() && m.adapter.resume_env.contains_key("EXPMGR_RESUME"), "{template:?}");
            assert_eq!((m.summary.len(), m.project), (1, Default::default()), "{template:?}");
        }
    }

    #[test]
    fn nothing_is_written_beside_a_file_of_the_user() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("train.py"), "mine\n").unwrap();
        let before = listing(dir.path());
        let err = init(Template::Torch, dir.path(), "expmgr").unwrap_err().to_string();
        assert!(err.contains("train.py") && !err.contains("config.toml"), "{err}");
        assert_eq!(listing(dir.path()), before);
    }

    /// Also one that ended after any of its files; and it adds to .gitignore only what it lacks
    #[test]
    fn an_interrupted_init_is_finished_by_the_next() {
        let whole = tempfile::tempdir().unwrap();
        std::fs::write(whole.path().join(".gitignore"), "*.log\n/training_logs").unwrap();
        init(Template::Plain, whole.path(), "expmgr").unwrap();
        let want = listing(whole.path());
        assert_eq!(want[0], (".gitignore".into(), "*.log\n/training_logs\n.venv/\n__pycache__/\n".into()));
        assert_eq!(want.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), [".gitignore", "config.toml", "expmgr.toml", "train.py"]);
        for (missing, _) in &want {
            std::fs::remove_file(whole.path().join(missing)).unwrap();
            std::fs::write(whole.path().join(".gitignore"), &want[0].1).unwrap();
            let said = init(Template::Plain, whole.path(), "expmgr").unwrap();
            assert!(said.contains(&format!("wrote {missing}\n")) || missing == ".gitignore", "{said}");
            assert_eq!(listing(whole.path()), want);
        }
        assert!(init(Template::Plain, whole.path(), "expmgr").unwrap().contains("there already"));
    }

    #[test]
    fn the_next_commands_fit_the_repository() {
        let dir = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| assert!(Command::new("git").args(args).current_dir(dir.path()).status().unwrap().success());
        let said = init(Template::Jax, dir.path(), "my/expmgr").unwrap();
        for command in ["git init -b main\n", "pip install jax flax optax\n", "my/expmgr new first/run --wait\n"] {
            assert!(said.contains(command), "{command} is not in\n{said}");
        }
        git(&["init", "-q", "-b", "trunk"]);
        let said = init(Template::Jax, dir.path(), "my/expmgr").unwrap();
        assert!(!said.contains("git init") && said.contains("new first/run --wait --base trunk\n"), "{said}");
        // Not somewhere inside: the server reads the manifest of the root
        let inside = dir.path().join("src");
        std::fs::create_dir(&inside).unwrap();
        assert!(init(Template::Jax, &inside, "expmgr").unwrap_err().to_string().contains("root of the repository"));
        assert!(listing(&inside).is_empty());
    }
}
