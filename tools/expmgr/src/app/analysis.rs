//! Analysis on checkpoints: the render and ledger routes start the project's jobs (`[[jobs]]` of the manifest) that
//! produce point cloud frames and object ledgers; their parameters (split, samples, frame count) are the job's

use super::*;
use crate::jobs::JobRequest;

/// The data type of the jobs that write point cloud frames of a checkpoint into the run's metrics store
pub const FRAMES: &str = "frames/v1";
/// The data type of the jobs that write object ledgers (`<run dir>/ledgers/*.db`, see ledger.rs)
pub const LEDGER: &str = "ledger/v1";

impl App {
    /// The worktrees of the repository (candidates for the code of a render)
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
    /// an imported run with, remembered for its next render
    pub async fn render_job(self: &Arc<Self>, name: &str, ckpt: &str, samples: &str, split: &str, code: Option<&str>) -> Result<i64> {
        let kind = self.producer(FRAMES)?;
        let code = self.analysis_code(name, ckpt, code, true).await?;
        let params = json!({"indices": samples.trim(), "split": split});
        self.run_job(&JobRequest { kind, experiment: Some(name.into()), ckpt: Some(ckpt.into()), params, code }).await
    }

    /// Build the object ledger of a checkpoint with the job that produces `ledger/v1` (parameters not given take the
    /// job's defaults)
    pub async fn ledger_job(self: &Arc<Self>, name: &str, ckpt: &str, params: Value, code: Option<&str>) -> Result<i64> {
        let kind = self.producer(LEDGER)?;
        let code = self.analysis_code(name, ckpt, code, false).await?;
        self.run_job(&JobRequest { kind, experiment: Some(name.into()), ckpt: Some(ckpt.into()), params, code }).await
    }

    /// The code choice of a render or ledger: none for a managed experiment (it runs with its own worktree); an
    /// imported run needs its config next to the checkpoint and a known worktree, and remembers the one chosen
    /// for a render
    async fn analysis_code(&self, name: &str, ckpt: &str, code: Option<&str>, remember: bool) -> Result<Option<String>> {
        if self.get(name)?.kind == "managed" {
            return Ok(None);
        }
        let code = code.filter(|c| !c.is_empty());
        let t = self.job_target(Some(name), Some(ckpt), code).await?;
        t.config.as_ref().context("no config.yaml next to the checkpoint")?;
        if t.worktree.is_none() {
            bail!("unknown code of this run: choose its worktree");
        }
        if let (Some(c), true) = (code, remember) {
            self.db().update(name, &[("worktree", s(c.to_string()))])?;
        }
        Ok(code.map(String::from))
    }
}
