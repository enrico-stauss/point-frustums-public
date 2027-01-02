//! Prepare a training on a host: its code at the commit, the environment, the extension, the links and the run
//! directory. Each step finds what an earlier, failed prepare left and goes on from there, so a re-prepare continues.
//! A launch names the server's paths (`LaunchSpec`); `Mapper` turns them into the host's.

use std::io::Write;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, ensure};

use super::SshHost;
use super::machine::Machine;
use crate::executor::{LaunchSpec, step_argv};

/// The usual places of uv and nvcc, which a non-interactive ssh shell's PATH often lacks
const PATH_PRELUDE: &str = r#"PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin"; export PATH; set -e"#;
/// How long one step may take (a cold `uv sync` with CUDA wheels, a CUDA build)
const STEP_TIMEOUT: Duration = Duration::from_secs(2 * 3600);

/// The run directory (`$1`) of a launch, empty for a new run (`$2` = 1): an earlier run's is kept next to it as
/// `run.<time>`, or `run.<time>.<n>` when one of that second exists (`mv` would move it into that one)
const RUN_DIR: &str = r#"if [ "$2" = 1 ] && [ -e "$1/.expmgr-launch.json" ]; then
  old="$1.$(date +%s)"; n=0; base="$old"
  while [ -e "$old" ]; do n=$((n + 1)); old="$base.$n"; done
  mv "$1" "$old"; echo "kept the earlier run as $old"
fi
mkdir -p "$1""#;

/// The size limit of a host's stream cache: above any stream, so that no chunk is evicted and a later run reads all of
/// them from the cache
const WHOLE_STREAM: &str = "100TB";

/// Where an experiment's training lives on the host
pub(super) struct Layout {
    pub code: String,
    pub run: String,
    /// The lock file of the experiment's steps: the next preparation waits until a step of a stopped one is gone
    pub lock: String,
    /// The interpreter of the run: the venv of the commit's `uv.lock`, else the host's `python3`
    pub python: String,
    /// The environment of the commit's `uv.lock`, if it has one
    pub venv: Option<Venv>,
}

/// A uv environment on the host: `venvs/<key>`, one per lock, Python version and dependency groups
pub(super) struct Venv {
    pub dir: String,
    /// The Python version (major.minor) uv installs, None: uv's choice
    pub python: Option<String>,
    pub groups: Vec<String>,
    /// What the extension's ABI depends on: the lock (its torch) and the Python version
    pub abi: String,
}

impl Venv {
    fn new(workdir: &str, lock: &str, python: Option<&str>, groups: &[String]) -> Self {
        let py = python.map_or("pyuv".to_string(), |v| format!("py{v}"));
        let mut key = format!("{lock}-{py}");
        if !groups.is_empty() {
            key = format!("{key}-{}", groups.join("+"));
        }
        let abi = format!("{}-{py}", &lock[..12.min(lock.len())]);
        Venv { dir: format!("{workdir}/venvs/{key}"), python: python.map(str::to_string), groups: groups.to_vec(), abi }
    }
}

/// Where the host caches the extension: per source key, GPU architecture, environment (lock and Python) and, when the
/// host has one, its build env (`FORCE_CUDA=1` builds another extension than none)
fn ext_cache(workdir: &str, key: &str, cuda_arch: Option<&str>, env: &str, build_env: &std::collections::BTreeMap<String, String>) -> String {
    use sha2::Digest;
    let arch = cuda_arch.map_or("cpu".to_string(), |a| format!("sm{}", a.replace(';', "_")));
    let mut dir = format!("{workdir}/ext/{key}-{arch}-{env}");
    if !build_env.is_empty() {
        let mut hash = sha2::Sha256::new();
        for (k, v) in build_env {
            hash.update(format!("{k}={v}\0").as_bytes());
        }
        let short: String = hash.finalize().iter().take(4).map(|b| format!("{b:02x}")).collect();
        dir = format!("{dir}-env{short}");
    }
    dir
}

/// `major.minor` of an interpreter (`python -c ...`), None if it does not run or prints something else
pub(super) async fn python_version(python: &Path) -> Option<String> {
    let code = "import sys; print('%d.%d' % sys.version_info[:2])";
    let out = crate::procs::run(&python.to_string_lossy(), &["-c", code], &std::env::temp_dir(), &[]).await.ok()?;
    let v = out.stdout.trim().to_string();
    let plain = out.ok && v.split('.').count() == 2 && v.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
    plain.then_some(v)
}

/// Replaces the server's paths in a string by the host's: the longest that matches at a path boundary first (the
/// worktree and the run directory lie below the repository)
pub(super) struct Mapper(Vec<(String, String)>);

/// A byte that continues a path name: a match ending or starting next to one is part of a longer name
fn continues_name(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric() || "._-".contains(c))
}

impl Mapper {
    fn new(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut pairs: Vec<(String, String)> = pairs.into_iter().filter(|(from, _)| !from.is_empty()).collect();
        // A path of Windows as JSON's quotes have it, in a config
        let escaped: Vec<_> = pairs.iter().filter(|(from, _)| from.contains('\\')).map(|(from, to)| (from.replace('\\', r"\\"), to.clone())).collect();
        pairs.extend(escaped);
        pairs.sort_by_key(|(from, _)| std::cmp::Reverse(from.len()));
        Self(pairs)
    }

    pub fn apply(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < text.len() {
            let before = text[..i].chars().next_back();
            let hit = (!continues_name(before) && before != Some('/'))
                .then(|| self.0.iter().find(|(from, _)| text[i..].starts_with(from.as_str()) && !continues_name(text[i + from.len()..].chars().next())))
                .flatten();
            match hit {
                Some((from, to)) => {
                    out.push_str(to);
                    i += from.len();
                }
                None => {
                    let c = text[i..].chars().next().unwrap_or_default();
                    out.push(c);
                    i += c.len_utf8();
                }
            }
        }
        out
    }
}

/// The local `build.log`: each step's command output under a heading
struct BuildLog(std::fs::File);

impl BuildLog {
    fn note(&mut self, text: &str) {
        let _ = writeln!(self.0, "{text}");
    }
}

impl SshHost {
    /// Where the trainings cache the stream: the host's setting, else what its machine suggests (a colab runtime: its own disk)
    fn stream_cache(&self) -> Option<String> {
        self.data.stream_cache.clone().or_else(|| self.machine.as_ref()?.default_cache(&self.workdir))
    }

    pub(super) async fn layout(&self, s: &LaunchSpec) -> Result<Layout> {
        let exp = format!("{}/experiments/{}", self.workdir, s.experiment);
        let lock = crate::git::git(&s.proc.cwd, &["rev-parse", "--verify", "-q", &format!("{}:uv.lock", s.commit)]).await?;
        let lock = lock.ok.then(|| lock.stdout.trim().to_string()).filter(|l| !l.is_empty());
        let venv = match &lock {
            Some(lock) => {
                let version = self.python_version.get_or_init(|| python_version(&self.local.python)).await;
                Some(Venv::new(&self.workdir, lock, version.as_deref(), &s.uv_groups))
            }
            None => None,
        };
        let python = venv.as_ref().map_or("python3".to_string(), |v| format!("{}/bin/python", v.dir));
        Ok(Layout { code: format!("{exp}/code"), run: format!("{exp}/run"), lock: format!("{exp}/.expmgr-step.lock"), python, venv })
    }

    /// The server's paths in a launch → the host's: the run directory, the worktree, the interpreter, the Python
    /// package, the repository (whose relative data paths resolve in the worktree through its links)
    pub(super) fn mapper(&self, l: &Layout, s: &LaunchSpec) -> Mapper {
        let local = |p: &Path| p.display().to_string();
        Mapper::new([
            (local(&s.run_dir), l.run.clone()),
            (local(&s.proc.cwd), l.code.clone()),
            (local(&self.local.python), l.python.clone()),
            (local(&self.local.pylib), self.pylib_dir()),
            (local(&self.local.repo), l.code.clone()),
        ])
    }

    /// A shell script on the host (`sh -c script sh args...`: arguments by position, never in the text), its output
    /// into the log under `title`. It holds the lock files `locks`, and it ends when this future is dropped
    async fn step(&self, log: &mut BuildLog, title: &str, locks: &[&str], script: &str, args: &[&str]) -> Result<String> {
        self.step_writing(log, title, locks, &[], script, args).await
    }

    /// `step`, where a step that is cut short leaves none of its `outputs` (directory, name pattern)
    async fn step_writing(
        &self,
        log: &mut BuildLog,
        title: &str,
        locks: &[&str],
        outputs: &[(String, String)],
        script: &str,
        args: &[&str],
    ) -> Result<String> {
        log.note(&format!("== {title}"));
        self.ensure_agent().await?;
        let mut command: Vec<String> = vec!["sh".into(), "-c".into(), format!("{PATH_PRELUDE}\n{script}"), "sh".into()];
        command.extend(args.iter().map(|a| a.to_string()));
        let argv = step_argv("python3", &self.agent_path(), locks, outputs, command);
        let out = self.host().await?.run_held(&argv, STEP_TIMEOUT).await?;
        log.note(out.log().trim_end());
        Ok(out.check(&format!("{title} on {} (see run/build.log)", self.alias))?.stdout)
    }

    pub(super) async fn prepare_run(&self, s: &LaunchSpec, log_path: &Path) -> Result<()> {
        let mut log = BuildLog(std::fs::File::create(log_path).with_context(|| format!("{}", log_path.display()))?);
        if cfg!(windows) {
            anyhow::bail!(super::WINDOWS_SERVER);
        }
        log.note(&format!("preparing {} on host {} (workdir {})", s.experiment, self.alias, self.workdir));
        self.prepare_steps(s, &mut log).await
    }

    /// The idle watchdog as the host's row says (turned off without `idle_shutdown_min`), at every prepare. A colab
    /// runtime cannot end its own billing: the server stops it with the Colab CLI (`App::ask_machines`)
    async fn install_watchdog(&self, log: &mut BuildLog) -> Result<()> {
        let c = &self.costs;
        let mut args = vec!["watchdog-install".to_string(), "--workdir".into(), self.workdir.clone()];
        if let Some(min) = c.idle_shutdown_min.filter(|_| self.machine.as_ref().is_none_or(Machine::ends_its_own_billing)) {
            args.extend(["--idle-min".into(), min.to_string(), "--poll-hours".into(), c.idle_poll_hours.unwrap_or(2.0).to_string()]);
            let command = c.shutdown_cmd.clone().unwrap_or_else(|| ["sudo", "shutdown", "-h", "now"].map(String::from).to_vec());
            args.extend(["--command-json".into(), serde_json::to_string(&command)?]);
        }
        let installed = self.agent(&args).await?;
        if let Some(how) = installed["installed"].as_str() {
            log.note(&format!("== idle watchdog ({how}): shuts the host down after {} min without a training", c.idle_shutdown_min.unwrap_or(0)));
        }
        Ok(())
    }

    async fn prepare_steps(&self, s: &LaunchSpec, log: &mut BuildLog) -> Result<()> {
        let l = self.layout(s).await?;
        let wd = self.workdir.as_str();
        log.note("== the server's Python package");
        self.ensure_agent().await?;
        self.install_watchdog(log).await?;

        // The code: the snapshot commit pushed into the host's repository, checked out in the experiment's worktree
        let repo = format!("{wd}/repo.git");
        self.step(log, "repository", &[&l.lock], r#"[ -d "$1" ] || git init -q --bare "$1""#, &[&repo]).await?;
        log.note("== push");
        let (url, env) = self.host().await?.git_remote(&repo).await?;
        let refspec = format!("{}:refs/heads/exp/{}", s.commit, s.experiment);
        let env: Vec<(&str, String)> = env.into_iter().collect();
        let pushed = crate::procs::run("git", &["push", "-q", "--force", &url, &refspec], &s.proc.cwd, &env).await?;
        log.note(pushed.log().trim_end());
        pushed.check("git push to the host (see run/build.log)")?;
        let worktree = r#"if [ -e "$2/.git" ]; then git -C "$2" checkout -q --force --detach "$3"
else mkdir -p "$(dirname "$2")"; git -C "$1" worktree prune; git -C "$1" worktree add -q --force --detach "$2" "$3"; fi"#;
        self.step(log, "worktree", &[&l.lock], worktree, &[&repo, &l.code, &s.commit]).await?;

        let links = r#"code="$1"; shared="$2"; shift 2; mkdir -p "$shared"
for name; do mkdir -p "$(dirname "$code/$name")"; ln -sfn "$shared/$name" "$code/$name"
  [ -e "$shared/$name" ] || echo "note: $shared/$name does not exist: put the host's $name there"; done"#;
        let shared = format!("{wd}/shared");
        let mut args = vec![l.code.as_str(), shared.as_str()];
        args.extend(s.links.iter().map(String::as_str));
        self.step(log, "links", &[&l.lock], links, &args).await?;

        match &l.venv {
            Some(venv) => {
                // The arguments of uv sync after the code and the environment: the Python version, the groups
                let mut args = vec![l.code.clone(), venv.dir.clone()];
                match &venv.python {
                    Some(v) => args.extend(["--python".to_string(), v.clone()]),
                    None => log.note(&format!(
                        "note: the Python version of {} could not be read: uv chooses the host's",
                        self.local.python.display()
                    )),
                }
                args.extend(venv.groups.iter().flat_map(|g| ["--group".to_string(), g.clone()]));
                let sync = r#"if [ -f "$2/.expmgr-complete" ]; then echo "the environment $2 exists"; exit 0; fi
command -v uv >/dev/null || { echo "uv is not installed on the host: install it (https://docs.astral.sh/uv/), then start again" >&2; exit 1; }
cd "$1"; env="$2"; shift 2; UV_PROJECT_ENVIRONMENT="$env" uv sync --frozen --no-install-project "$@"; touch "$env/.expmgr-complete""#;
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                let _only = self.watch.exclusive(&venv.dir).await;
                self.step(log, "environment (uv sync --frozen)", &[&l.lock, &format!("{}.lock", venv.dir)], sync, &args).await?;
            }
            None => log.note("note: the commit has no uv.lock: the training runs with the host's python3"),
        }
        let map = self.mapper(&l, s);
        if let Some(build) = &s.build {
            self.build_extension(log, &l, build, &map).await?;
        }

        // The config names the server's paths: the host's in its copy, and the host's stream cache
        let cache = self.stream_cache().zip(s.stream.as_ref());
        if let Some((dir, keys)) = &cache {
            log.note(&format!("stream cache: {dir} ({} and {} of the config), keeping every chunk", keys.cache_dir, keys.cache_size));
        }
        for config in &s.configs {
            let rel = config.strip_prefix(&s.proc.cwd).context("the config is not in the worktree")?;
            let text = map.apply(&std::fs::read_to_string(config).with_context(|| format!("{}", config.display()))?);
            let text = match &cache {
                Some((dir, keys)) => {
                    let set = [(keys.cache_dir.as_str(), dir.as_str()), (&keys.cache_size, WHOLE_STREAM)];
                    crate::adapter::set_keys(crate::configformat::Format::of(config), &text, &set)
                }
                None => text,
            };
            let target = format!("{}/{}", l.code, crate::files::rel_slash(rel, Path::new("")));
            self.write_file(log, &target, &text).await?;
        }
        // A new run starts in an empty run directory: an earlier one's is kept next to it
        self.step(log, "run directory", &[&l.lock], RUN_DIR, &[&l.run, if s.fresh { "1" } else { "0" }]).await?;
        self.upload_resume(log, s, &l.run).await?;
        if let Some(note) = self.provide_credentials(s, &l.run).await? {
            log.note(&note);
        }
        for (name, text) in &s.files {
            self.write_file(log, &format!("{}/{name}", l.run), &map.apply(text)).await?;
        }
        match self.gpus {
            Some(n) => log.note(&format!("hardware: {n} GPU(s) of the host (the launch overlay)")),
            None => log.note(&format!(
                "note: host {} has no GPU count: the config's own trainer settings apply (`expmgr host set {} --gpus N`)",
                self.alias, self.alias
            )),
        }
        log.note("prepared");
        Ok(())
    }

    /// A resume on a host that lacks its checkpoint (a new runtime after a recovery): the one pulled to the server is
    /// uploaded; and the run's store, so that the resumed run continues its records. A recovery always uploads: a machine
    /// that went away while it wrote may have left half a file of that name (rsync sends nothing if it is the same)
    async fn upload_resume(&self, log: &mut BuildLog, s: &LaunchSpec, run: &str) -> Result<()> {
        let Some(ckpt) = s.resume.as_ref() else { return Ok(()) };
        let rel = ckpt.strip_prefix(&s.run_dir).context("the checkpoint is not in the run directory")?;
        let rel = crate::files::rel_slash(rel, Path::new(""));
        let has = |path: String| async move { Ok::<_, anyhow::Error>(self.host().await?.run(&["test".into(), "-e".into(), path], STEP_TIMEOUT).await?.ok) };
        let store = s.run_dir.join("metrics.db");
        if !has(format!("{run}/metrics.db")).await? && store.is_file() {
            log.note("== upload the run's store (the host has none)");
            self.host().await?.push_file(&store, &format!("{run}/metrics.db")).await?;
        }
        // By hand: the host's file is the one chosen, and may be newer than the copy here
        if !s.recovers && has(format!("{run}/{rel}")).await? {
            return Ok(());
        }
        log.note(&format!("== upload the checkpoint {rel}"));
        self.upload_checkpoint(ckpt, run, &rel).await
    }

    /// Upload a checkpoint (a file or a directory) to `rel` of the host's run directory, there whole or not at all: a
    /// directory goes to a place of its own first and is then renamed, so that a dropped transfer never passes for it
    pub(super) async fn upload_checkpoint(&self, ckpt: &Path, run: &str, rel: &str) -> Result<()> {
        ensure!(ckpt.exists(), "the checkpoint {rel} to resume from is neither on {} nor here", self.alias);
        let (host, target) = (self.host().await?, format!("{run}/{rel}"));
        if !ckpt.is_dir() {
            return host.push_file(ckpt, &target).await;
        }
        let part = format!("{run}/.expmgr-upload");
        host.push_dir(ckpt, &part, &[]).await?;
        let script = r#"mkdir -p "$(dirname "$2")" && rm -rf "$2" && mv "$1" "$2""#;
        let argv: Vec<String> = ["sh", "-c", script, "sh", &part, &target].map(String::from).to_vec();
        host.run(&argv, STEP_TIMEOUT).await?.check("moving the uploaded checkpoint into place")?;
        Ok(())
    }

    /// The extension from the host's cache of its sources, GPU architecture and environment (a new uv.lock may bring
    /// another torch, whose ABI the build depends on), else built in the worktree and cached
    async fn build_extension(&self, log: &mut BuildLog, l: &Layout, b: &crate::executor::BuildSpec, map: &Mapper) -> Result<()> {
        let env = l.venv.as_ref().map_or("python3", |v| v.abi.as_str());
        let cache = ext_cache(&self.workdir, &b.key, self.cuda_arch.as_deref(), env, &self.build_env);
        // Another training of the host may build the same extension now: it finds it cached once that one is done
        let _only = self.watch.exclusive(&cache).await;
        let cache_lock = format!("{cache}.lock");
        let locks = [l.lock.as_str(), cache_lock.as_str()];
        let cached = self.host().await?.run(&["test".into(), "-f".into(), format!("{cache}/.expmgr-complete")], STEP_TIMEOUT).await?.ok;
        // `$3` unquoted: the artifact's file name pattern
        let copy = r#"found=0; for f in "$1"/$3; do [ -e "$f" ] || continue; mkdir -p "$2"; cp "$f" "$2/"; found=1; done
[ "$found" = 1 ] || { echo "no $3 in $1" >&2; exit 1; }"#;
        if cached {
            for (dir, pattern) in &b.artifacts {
                self.step(log, "extension from the cache", &locks, copy, &[&cache, &format!("{}/{dir}", l.code), pattern]).await?;
            }
            return Ok(());
        }
        let mut env: Vec<String> = self.build_env.iter().map(|(k, v)| format!("{k}={v}")).collect();
        if let Some(arch) = self.cuda_arch.as_deref().filter(|_| !self.build_env.contains_key("TORCH_CUDA_ARCH_LIST")) {
            env.push(format!("TORCH_CUDA_ARCH_LIST={arch}"));
        }
        let mut args = vec![l.code.clone(), "env".into()];
        args.extend(env);
        args.extend(b.argv.iter().map(|a| map.apply(a)));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        // Half an artifact would pass for a finished one in the next build, and go into the cache
        let output = |(dir, pattern): &(String, String)| (format!("{}/{dir}", l.code), pattern.clone());
        let outputs: Vec<(String, String)> = b.artifacts.iter().map(output).collect();
        let run = r#"cd "$1"; shift; exec "$@""#;
        self.step_writing(log, "build the extension", &[&l.lock], &outputs, run, &args).await?;
        let tmp = format!("{cache}.tmp");
        self.step(log, "cache", &locks, r#"rm -rf "$1""#, &[&tmp]).await?;
        for (dir, pattern) in &b.artifacts {
            self.step(log, "cache", &locks, copy, &[&format!("{}/{dir}", l.code), &tmp, pattern]).await?;
        }
        self.step(log, "cache", &locks, r#"rm -rf "$2"; mv "$1" "$2"; touch "$2/.expmgr-complete""#, &[&tmp, &cache]).await?;
        Ok(())
    }

    /// A file on the host with `text`, through stdin (a config can pass the 128 KiB of one argument), whole or not at
    /// all: stdin also ends when the write is given up
    async fn write_file(&self, log: &mut BuildLog, path: &str, text: &str) -> Result<()> {
        let title = format!("write {path}");
        log.note(&format!("== {title}"));
        let script = format!("{PATH_PRELUDE}\nmkdir -p \"$(dirname \"$1\")\"; cat > \"$1.tmp\"\n[ \"$(wc -c < \"$1.tmp\")\" -eq \"$2\" ] && mv \"$1.tmp\" \"$1\"");
        let argv: Vec<String> = vec!["sh".into(), "-c".into(), script, "sh".into(), path.into(), text.len().to_string()];
        let (out, _) = self.host().await?.run_input(&argv, Some(text.as_bytes()), STEP_TIMEOUT).await?;
        log.note(out.log().trim_end());
        out.check(&format!("{title} on {} (see run/build.log)", self.alias))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change of the lock, the Python version or the groups makes another environment; the extension's key follows
    /// the lock and Python only
    #[test]
    fn an_environment_per_lock_python_and_groups() {
        let lock = "0123456789abcdef";
        let v = Venv::new("/w", lock, Some("3.14"), &["ndk".to_string()]);
        assert_eq!((v.dir.as_str(), v.abi.as_str()), ("/w/venvs/0123456789abcdef-py3.14-ndk", "0123456789ab-py3.14"));
        let dirs = [
            Venv::new("/w", lock, Some("3.15"), &["ndk".to_string()]).dir,
            Venv::new("/w", lock, Some("3.14"), &[]).dir,
            Venv::new("/w", lock, None, &["ndk".to_string(), "dev".to_string()]).dir,
            Venv::new("/w", "fedcba", Some("3.14"), &["ndk".to_string()]).dir,
        ];
        assert!(dirs.iter().all(|d| *d != v.dir), "{dirs:?}");
        assert_eq!(Venv::new("/w", lock, Some("3.14"), &[]).abi, v.abi);
    }

    /// A file larger than one argument may be (128 KiB on Linux) and than all of them together (macOS: 1 MiB) arrives
    /// whole
    #[tokio::test]
    async fn a_large_file_is_written_on_the_host() {
        let dir = tempfile::tempdir().unwrap();
        let host = crate::hosts::Host::bare("h", "/w");
        let p = dir.path().to_path_buf();
        let local = super::super::LocalPaths { repo: p.clone(), python: p.clone(), pylib: p.clone(), experiments: p.clone() };
        let x = SshHost::new(&host, crate::ssh::Transport::Local { root: p }, local, Default::default());
        let mut log = BuildLog(std::fs::File::create(dir.path().join("build.log")).unwrap());
        let text: String = (0..300_000).map(|i| format!("key_{i}: 'a value'\n")).collect();
        // `Local` runs in its root: the file by its path there
        x.write_file(&mut log, "configs/big.yaml", &text).await.unwrap();
        assert_eq!(std::fs::read_to_string(dir.path().join("configs/big.yaml")).unwrap(), text);
    }

    /// Two trainings prepared at once on one host (two slots) build a missing extension once: the second waits and
    /// takes it from the cache, never building into the same cache next to the first. Unix only: the steps run under
    /// the agent with the host's `python3`, and a Windows server prepares no host
    #[cfg(unix)]
    #[tokio::test]
    async fn one_build_of_an_extension_at_a_time_per_host() {
        let dir = tempfile::tempdir().unwrap();
        let wd = crate::files::canonicalize(dir.path()).unwrap().display().to_string().replace('\\', "/");
        let host = crate::hosts::Host::bare("h", &wd);
        let p = dir.path().to_path_buf();
        let pylib = Path::new(env!("CARGO_MANIFEST_DIR")).join("python");
        let local = super::super::LocalPaths { repo: p.clone(), python: p.clone(), pylib, experiments: p.clone() };
        let x = SshHost::new(&host, crate::ssh::Transport::Local { root: p }, local, Default::default());
        // A build that fails if another one runs at the same time
        let script = format!("mkdir {wd}/building || exit 3; sleep 1; echo built > ext.so; rmdir {wd}/building");
        let build = crate::executor::BuildSpec { argv: vec!["sh".into(), "-c".into(), script], key: "k".into(), artifacts: vec![(".".into(), "ext.so".into())] };
        let prepare = async |name: &str| {
            let code = format!("{wd}/experiments/g/{name}/code");
            std::fs::create_dir_all(&code).unwrap();
            let l = Layout { code: code.clone(), run: format!("{wd}/run-{name}"), lock: format!("{wd}/{name}.lock"), python: "python3".into(), venv: None };
            let mut log = BuildLog(std::fs::File::create(dir.path().join(format!("{name}.log"))).unwrap());
            let built = x.build_extension(&mut log, &l, &build, &Mapper::new([])).await;
            (built.map(|_| std::fs::read_to_string(format!("{code}/ext.so")).unwrap()), std::fs::read_to_string(dir.path().join(format!("{name}.log"))).unwrap())
        };
        let ((a, log_a), (b, log_b)) = tokio::join!(prepare("a"), prepare("b"));
        assert_eq!((a.unwrap(), b.unwrap()), ("built\n".to_string(), "built\n".to_string()), "{log_a}\n{log_b}");
        let from_cache = [&log_a, &log_b].iter().filter(|l| l.contains("extension from the cache")).count();
        assert_eq!(from_cache, 1, "{log_a}\n{log_b}");
    }

    /// Fresh runs in the same second each keep the earlier one beside the run directory, never inside another
    #[test]
    fn earlier_runs_of_one_second_are_kept_side_by_side() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        // A `date` of a fixed second, first in PATH (Git for Windows' sh runs a script by its #! line)
        std::fs::write(bin.join("date"), "#!/bin/sh\necho 1000\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(bin.join("date"), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let run = dir.path().join("run");
        let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap();
        for launch in 0..3 {
            std::fs::create_dir_all(&run).unwrap();
            std::fs::write(run.join(".expmgr-launch.json"), launch.to_string()).unwrap();
            let out = std::process::Command::new("sh").args(["-c", RUN_DIR, "sh"]).arg(&run).arg("1").env("PATH", &path).output().unwrap();
            assert!(out.status.success(), "{out:?}");
        }
        let kept = |name: &str| std::fs::read_to_string(dir.path().join(name).join(".expmgr-launch.json")).unwrap();
        assert_eq!((kept("run.1000"), kept("run.1000.1"), kept("run.1000.2")), ("0".into(), "1".into(), "2".into()));
        assert!(std::fs::read_dir(&run).unwrap().next().is_none(), "the new run starts empty");
    }

    /// Another build env (added, changed or removed) is another cached extension; without one the name stays as before
    #[test]
    fn the_extension_cache_follows_the_build_env() {
        let env = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let none = ext_cache("/w", "k1", Some("7.5"), "lock-py3.14", &env(&[]));
        assert_eq!(none, "/w/ext/k1-sm7.5-lock-py3.14");
        let forced = ext_cache("/w", "k1", Some("7.5"), "lock-py3.14", &env(&[("FORCE_CUDA", "1")]));
        let other = ext_cache("/w", "k1", Some("7.5"), "lock-py3.14", &env(&[("FORCE_CUDA", "0")]));
        assert!(forced.starts_with(&none) && forced != none && forced != other, "{forced} {other}");
        assert_eq!(ext_cache("/w", "k1", Some("7.5"), "lock-py3.14", &env(&[("FORCE_CUDA", "1")])), forced, "stable");
    }

    #[tokio::test]
    async fn the_python_version_of_an_interpreter() {
        let python = std::env::var("EXPMGR_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
        let v = python_version(Path::new(&python)).await.expect("python3 runs here");
        assert!(v.starts_with("3."), "{v}");
        assert_eq!(python_version(Path::new("/nonexistent/python")).await, None);
    }

    #[test]
    fn paths_map_at_boundaries_longest_first() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        let m = Mapper::new([pair("/r", "/h/code"), pair("/r/x/code", "/h/code"), pair("/r/x/run", "/h/run"), pair("", "/x")]);
        assert_eq!(m.apply("/r/x/run/metrics.db"), "/h/run/metrics.db");
        assert_eq!(m.apply("PYTHONPATH=/r/x/code:/r/lib"), "PYTHONPATH=/h/code:/h/code/lib");
        assert_eq!(m.apply("root: \"/r/litdata\"\nother: /rr/x"), "root: \"/h/code/litdata\"\nother: /rr/x", "not a longer name");
        assert_eq!(m.apply("/a/r/b"), "/a/r/b", "not inside another path");
        assert_eq!(m.apply("--config=/r/x/run/o.yaml ä"), "--config=/h/run/o.yaml ä");
    }

    /// Whatever the format does to its backslashes, the host gets its own path
    #[test]
    fn a_windows_path_maps_in_every_config_format() {
        use crate::configformat::Format;
        let m = Mapper::new([(r"C:\r".into(), "/h/code".into()), (r"C:\r\run".into(), "/h/run".into())]);
        for (format, text) in [(Format::Yaml, "dir: x\n"), (Format::Json, "{\"dir\": \"x\"}\n"), (Format::Toml, "dir = \"x\"\n")] {
            let config = m.apply(&crate::adapter::set_keys(format, text, &[("dir", r"C:\r\run")]));
            assert_eq!(format.value(&config, "dir").as_deref(), Some("/h/run"), "{config}");
        }
    }
}
