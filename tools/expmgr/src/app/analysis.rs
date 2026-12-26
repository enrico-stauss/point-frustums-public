//! Analysis on checkpoints: the render and ledger routes start the project's jobs (`[[jobs]]` of the manifest) that
//! produce point cloud frames and object ledgers; their parameters (split, samples, frame count) are the job's. They
//! run in the experiment's own code unless another worktree is chosen for the job, e.g. because the own code predates
//! the project's analysis

use super::*;
use crate::jobs::{JobRequest, JobSpec};
use crate::manifest::JobDef;
use super::extcache::artifacts_in;

/// The data type of the jobs that write point cloud frames of a checkpoint into the run's metrics store
pub const FRAMES: &str = "frames/v1";
/// The data type of the jobs that write object ledgers (`<run dir>/ledgers/*.db`, see ledger.rs)
pub const LEDGER: &str = "ledger/v1";

impl App {
    /// The worktrees of the repository, the main checkout first (git's order)
    pub async fn worktrees(&self) -> Vec<PathBuf> {
        let out = procs::run("git", &["worktree", "list", "--porcelain"], &self.settings.repo, &[]).await;
        out.map(|o| o.stdout.lines().filter_map(|l| l.strip_prefix("worktree ")).map(PathBuf::from).collect()).unwrap_or_default()
    }

    /// The kind of the manifest's job that produces a data type
    fn producer(&self, data_type: &str) -> Result<String> {
        let m = self.manifest();
        let job = m.producer(data_type);
        let job = job.with_context(|| format!("no [[jobs]] entry of {} produces {data_type}: declare one (see the README, Jobs)", crate::manifest::FILE));
        Ok(job?.kind.clone())
    }

    /// Render frames from a checkpoint with the job that produces `frames/v1`. `samples`: what its `indices` parameter
    /// takes (point-frustums: dataset indices or sample tokens; empty: a random sample). `code`: the worktree to run
    /// with; an imported run remembers it for its next render, a managed experiment keeps its own
    pub async fn render_job(self: &Arc<Self>, name: &str, ckpt: &str, samples: &str, split: &str, code: Option<&str>) -> Result<i64> {
        let kind = self.producer(FRAMES)?;
        let code = self.analysis_code(name, ckpt, code).await?;
        let params = json!({"indices": samples.trim(), "split": split});
        let id = self.run_job(&JobRequest { kind, experiment: Some(name.into()), ckpt: Some(ckpt.into()), params, code: code.clone() }).await?;
        if let (Some(c), "imported") = (code, self.get(name)?.kind.as_str()) {
            self.db().update(name, &[("worktree", s(c))])?;
        }
        Ok(id)
    }

    /// Build the object ledger of a checkpoint with the job that produces `ledger/v1` (parameters not given take the
    /// job's defaults)
    pub async fn ledger_job(self: &Arc<Self>, name: &str, ckpt: &str, params: Value, code: Option<&str>) -> Result<i64> {
        let kind = self.producer(LEDGER)?;
        let code = self.analysis_code(name, ckpt, code).await?;
        self.run_job(&JobRequest { kind, experiment: Some(name.into()), ckpt: Some(ckpt.into()), params, code }).await
    }

    /// The code choice of a render or ledger (None: the default); an imported run needs its config next to the
    /// checkpoint and a known worktree
    async fn analysis_code(&self, name: &str, ckpt: &str, code: Option<&str>) -> Result<Option<String>> {
        let code = code.filter(|c| !c.is_empty());
        if self.get(name)?.kind != "managed" {
            let t = self.job_target(Some(name), Some(ckpt), code).await?;
            t.config.as_ref().context("no config.yaml next to the checkpoint")?;
            if t.worktree.is_none() {
                bail!("unknown code of this run: choose its worktree");
            }
        }
        Ok(code.map(String::from))
    }

    /// What the views need to offer a code choice: the default worktree of an experiment and, per data type of the
    /// analysis jobs, what that code lacks to run the job (null: nothing) and the other worktrees that can run it; and
    /// where the jobs read the data of a run that trained from a bucket
    pub async fn analysis_info(self: &Arc<Self>, name: &str) -> Result<Value> {
        let e = self.get(name)?;
        let own = if e.kind == "managed" { e.worktree.as_deref().map(PathBuf::from) } else { self.legacy_code_dir(&e) };
        let data = match e.kind == "managed" {
            true => self.stream_info(&e, &self.config_path(&e)?).await?,
            false => Value::Null,
        };
        let (manifest, worktrees) = (self.manifest(), self.worktrees().await);
        let info = move || {
            let mut jobs = serde_json::Map::new();
            for data_type in [FRAMES, LEDGER] {
                let Some(def) = manifest.producer(data_type) else { continue };
                let others: Vec<&PathBuf> = worktrees.iter().filter(|w| Some(*w) != own.as_ref() && w.is_dir() && lacks(&manifest, def, w).is_none()).collect();
                let lacks = own.as_ref().and_then(|w| lacks(&manifest, def, w));
                jobs.insert(data_type.into(), json!({"lacks": lacks, "worktrees": others}));
            }
            json!({"code": own, "main": worktrees.first(), "jobs": jobs, "data": data})
        };
        Ok(tokio::task::spawn_blocking(info).await?)
    }

    /// Refuse a job whose code cannot run it, naming a worktree that can (never taken silently)
    pub(crate) async fn refuse_code(&self, def: &JobDef, e: &Experiment, worktree: &Path) -> Result<()> {
        let manifest = self.manifest();
        let Some(missing) = lacks(&manifest, def, worktree) else { return Ok(()) };
        let (candidates, job) = (self.worktrees().await, def.clone());
        let can_run = move |w: &PathBuf| w.is_dir() && lacks(&manifest, &job, w).is_none();
        let next = match tokio::task::spawn_blocking(move || candidates.into_iter().find(can_run)).await? {
            Some(w) => format!("choose other code for this job, e.g. {} (--code)", w.display()),
            None => "no worktree of the repository can run it".into(),
        };
        bail!("{} cannot run {}: the code in {} has no {missing}; {next}", e.name, def.kind, worktree.display())
    }

    /// Name the code in the meta of a ledger that a job built
    pub(crate) async fn record_ledger_code(&self, spec: &JobSpec) -> Result<()> {
        let is_ledger = self.manifest().job(&spec.kind).is_some_and(|d| d.produces.as_deref() == Some(LEDGER));
        let (true, Some(out), Some(code)) = (is_ledger, spec.out.clone(), json!(spec.code).as_object().cloned()) else { return Ok(()) };
        tokio::task::spawn_blocking(move || crate::ledger::set_code(&out, &Value::Object(code))).await?.context("name the ledger's code")
    }
}

/// The Python module a job's command runs (`{python} ... -m <module>`), if it runs one
fn module_of(argv: &[String]) -> Option<&str> {
    let mut args = argv.iter().skip_while(|a| *a != "{python}").skip(1).skip_while(|a| a.starts_with('-') && *a != "-m");
    (args.next()? == "-m").then(|| args.next()).flatten().map(String::as_str)
}

/// What the code in a worktree lacks to run a job: the module of its command, or the built extension of the project.
/// None if nothing is known to be missing (a command without a module, or a package that is not the worktree's)
fn lacks(manifest: &Manifest, def: &JobDef, worktree: &Path) -> Option<String> {
    let module = module_of(&def.argv)?;
    let file = |parts: &str| worktree.join(parts.replace('.', "/"));
    let package = file(module.split('.').next()?);
    if !package.is_dir() && !package.with_extension("py").is_file() {
        return None;
    }
    if !file(module).with_extension("py").is_file() && !file(module).join("__main__.py").is_file() {
        return Some(format!("module {module}"));
    }
    let built = manifest.build.key_paths.is_empty() || !artifacts_in(manifest, worktree).is_empty();
    (!built).then(|| format!("built {}", manifest.build.artifacts.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_names_the_module_it_runs() {
        let of = |argv: &str| module_of(&argv.split(' ').map(String::from).collect::<Vec<_>>()).map(String::from);
        assert_eq!(of("{python} -P -m a.b.c --config x").as_deref(), Some("a.b.c"));
        assert_eq!(of("nice -n 10 {python} -m a").as_deref(), Some("a"));
        for other in ["{python} run.py -m a", "/bin/sh -c x", "{python} -P", "{python} -m"] {
            assert_eq!(of(other), None, "{other}");
        }
    }

    #[test]
    fn code_lacks_the_module_or_the_built_extension() {
        let parse = |build: &str| {
            Manifest::parse(&format!(
                "[train]\nmodule = \"pkg\"\nbase_config = \"c.yaml\"\n{build}\n[[jobs]]\nkind = \"l\"\nscope = \"checkpoint\"\nargv = [\"{{python}}\", \"-m\", \"pkg.tools.ledger\"]\n"
            ))
            .unwrap()
        };
        let m = parse("[build]\ncommand = [\"make\"]\nkey_paths = [\"src\"]\nartifacts = [\"pkg/_C*.so\"]");
        let dir = tempfile::tempdir().unwrap();
        let check = |m: &Manifest| lacks(m, &m.jobs[0], dir.path());
        assert_eq!(check(&m), None, "the package is not the worktree's: it may be installed");
        std::fs::create_dir_all(dir.path().join("pkg")).unwrap();
        assert_eq!(check(&m).as_deref(), Some("module pkg.tools.ledger"));
        std::fs::create_dir_all(dir.path().join("pkg/tools/ledger")).unwrap();
        assert_eq!(check(&m).as_deref(), Some("module pkg.tools.ledger"), "a package without __main__ does not run");
        std::fs::write(dir.path().join("pkg/tools/ledger/__main__.py"), "").unwrap();
        assert_eq!(check(&m).as_deref(), Some("built pkg/_C*.so"));
        std::fs::write(dir.path().join("pkg/_C.so"), "").unwrap();
        assert_eq!(check(&m), None);
    }
}
