//! Analysis jobs on checkpoints: renders and ledgers

use super::*;

fn split_static(split: &str) -> &'static str {
    if split == "train" { "train" } else { "val" }
}

impl App {
    /// The worktrees of the repository (candidates for the code of a render)
    pub async fn worktrees(&self) -> Vec<PathBuf> {
        let out = procs::run("git", &["worktree", "list", "--porcelain"], &self.settings.repo, &[]).await;
        out.map(|o| o.stdout.lines().filter_map(|l| l.strip_prefix("worktree ")).map(PathBuf::from).collect()).unwrap_or_default()
    }

    /// Render frames from a checkpoint (CPU). `samples`: dataset indices or sample tokens separated by commas or
    /// whitespace; empty or `random`: a random sample. `code`: the worktree to run with (imported runs; default: the
    /// one the queue scripts name)
    pub async fn render_job(self: &Arc<Self>, name: &str, ckpt: &str, samples: &str, split: &str, code: Option<&str>) -> Result<i64> {
        // Dataset indices, nuScenes sample tokens (32 hex digits) or `random`
        let valid = |i: &str| {
            i == "random" || i.parse::<u32>().is_ok() || (i.len() == 32 && i.chars().all(|c| c.is_ascii_hexdigit()))
        };
        let mut items: Vec<&str> = samples.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|i| !i.is_empty()).collect();
        if items.is_empty() {
            items.push("random");
        }
        if items.len() > 20 || !items.iter().all(|i| valid(i)) {
            bail!("samples: up to 20 dataset indices, sample tokens or `random`, separated by spaces or commas");
        }
        if !matches!(split, "val" | "train") {
            bail!("split must be val or train");
        }
        let t = self.analysis_target(name, ckpt, code, true).await?;
        let db_path = t.experiment.as_ref().and_then(|e| e.metrics_db.clone()).context("no metrics store")?;
        let (config, ckpt) = (t.config.context("no config.yaml next to the checkpoint")?, t.ckpt.context("no checkpoint")?);
        let args = [
            "-m", "expmgr.render", "--config", &config.display().to_string(), "--ckpt", &ckpt.display().to_string(), "--db", &db_path,
            "--indices", &items.join(","), "--split", split,
        ]
        .map(String::from);
        self.submit_analysis("render", name, t.worktree.context("unknown code of this run: choose its worktree")?, &args, None, None)
    }

    /// The target of a render or ledger (see job_target); an imported run remembers the code chosen for a render
    async fn analysis_target(&self, name: &str, ckpt: &str, code: Option<&str>, remember: bool) -> Result<crate::jobs::Target> {
        let imported = self.get(name)?.kind != "managed";
        // A ledger of a managed experiment ignores a code choice (a render refuses it, see job_target)
        let code = if imported || remember { code } else { None };
        let t = self.job_target(Some(name), Some(ckpt), code).await?;
        if imported {
            let c = code.filter(|c| !c.is_empty());
            if let (Some(c), true) = (c, remember) {
                self.db().update(name, &[("worktree", s(c.to_string()))])?;
            }
            t.config.as_ref().context("no config.yaml next to the checkpoint")?;
            if c.is_none() && t.worktree.is_none() {
                bail!("unknown code of this run: choose its worktree");
            }
        }
        Ok(t)
    }

    /// Queue `python -P <args>` in the worktree as a detached job
    fn submit_analysis(&self, kind: &str, name: &str, worktree: PathBuf, args: &[String], slot: Option<&str>, out: Option<PathBuf>) -> Result<i64> {
        let run_dir = self.get(name)?.run_dir.map(PathBuf::from);
        let mut argv = vec![self.settings.python.display().to_string(), "-P".into()];
        argv.extend(args.iter().cloned());
        let env = self.python_env(&worktree, run_dir.as_deref()).into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        self.submit_job(crate::jobs::JobSpec {
            kind: kind.into(),
            experiment: Some(name.into()),
            slot: slot.map(String::from),
            argv,
            cwd: worktree,
            env,
            out,
            kill_after_s: 5,
            ..Default::default()
        })
    }

    /// Build the object ledger of a checkpoint (`python -m expmgr.ledger`) into `<run dir>/ledgers/`, one at a time
    /// (slot `analysis`: each uses a few CPU threads next to a training; later requests wait in line)
    pub async fn ledger_job(self: &Arc<Self>, name: &str, ckpt: &str, split: &str, frames: u32, probes: bool, code: Option<&str>) -> Result<i64> {
        if !matches!(split, "val" | "train") {
            bail!("split must be val or train");
        }
        if !(10..=6100).contains(&frames) {
            bail!("frames: 10 to 6100");
        }
        let t = self.analysis_target(name, ckpt, code, false).await?;
        let ckpt_path = t.ckpt.clone().context("no checkpoint")?;
        let run_dir = t.run_dir.clone().context("this run has no run directory: fork it to run it")?;
        let stem = crate::jobs::ckpt_stem(&ckpt_path);
        let mtime = std::fs::metadata(&ckpt_path)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let dir = crate::ledger::dir(&run_dir);
        std::fs::create_dir_all(&dir)?;
        let out = dir.join(format!("{stem}-{split}-{frames}-{mtime}.db"));
        let split = split_static(split);
        let mut args = vec![
            "-m".to_string(), "expmgr.ledger".into(), "--config".into(), t.config.clone().context("no config")?.display().to_string(),
            "--ckpt".into(), ckpt_path.display().to_string(), "--out".into(), out.display().to_string(), "--split".into(), split.into(),
            "--frames".into(), frames.to_string(), "--experiment".into(), name.into(),
        ];
        if !probes {
            args.push("--no-probes".into());
        }
        // A cancelled ledger leaves no partial file behind (the runner removes out and out.partial)
        let job = self.submit_analysis("ledger", name, t.worktree.context("unknown code of this run: choose its worktree")?, &args, Some("analysis"), Some(out))?;
        // Its size is known before the model loads
        if let Some(spec) = self.db().job(job)?.as_ref().and_then(App::job_spec) {
            let _ = std::fs::write(&spec.progress, json!({"done": 0, "total": frames, "unit": "frames"}).to_string());
        }
        Ok(job)
    }
}
