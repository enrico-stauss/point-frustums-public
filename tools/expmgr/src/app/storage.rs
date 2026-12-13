//! Disk use per experiment, and deleting experiments

use super::*;

pub fn tree_size(dir: &Path, filter: &dyn Fn(&Path) -> bool) -> (u64, u64) {
    let (mut bytes, mut files) = (0, 0);
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for entry in entries.flatten() {
            let Ok(t) = entry.file_type() else { continue };
            if t.is_dir() {
                stack.push(entry.path());
            } else if t.is_file() && filter(&entry.path()) {
                bytes += entry.metadata().map_or(0, |m| m.len());
                files += 1;
            }
        }
    }
    (bytes, files)
}

/// A directory tree without files (only empty directories)
pub(super) fn only_empty_dirs(dir: &Path) -> bool {
    std::fs::read_dir(dir).map_or(false, |entries| {
        entries.flatten().all(|e| e.file_type().is_ok_and(|t| t.is_dir()) && only_empty_dirs(&e.path()))
    })
}

impl App {
    /// Disk use per experiment (archived ones included), largest first
    pub fn storage(&self) -> Result<Value> {
        let mut rows = vec![];
        for e in self.db().list(true)? {
            let run = e.run_dir.as_deref().map(PathBuf::from);
            let size = |f: &dyn Fn(&Path) -> bool| run.as_ref().map_or((0, 0), |r| tree_size(r, f));
            let (run_bytes, _) = size(&|_| true);
            let (ckpt_bytes, ckpts) = size(&|p| p.extension().is_some_and(|x| x == "ckpt"));
            let (ledger_bytes, ledgers) = size(&|p| p.extension().is_some_and(|x| x == "db") && p.parent().is_some_and(|d| d.ends_with("ledgers")));
            // The metrics store (imported runs: in the state directory; managed: inside the run directory)
            let store_bytes = match e.kind.as_str() {
                "imported" => e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map_or(0, |d| tree_size(d, &|_| true).0),
                _ => 0,
            };
            // Only an experiment's own worktree (imported runs name a shared legacy code directory)
            let worktree_bytes = e.worktree.as_deref().filter(|_| e.kind == "managed").map_or(0, |w| tree_size(Path::new(w), &|p| !p.components().any(|c| c.as_os_str() == ".git")).0);
            rows.push(json!({
                "name": e.name, "group": e.group, "kind": e.kind, "status": e.status.as_str(), "archived": e.archived,
                "total": run_bytes + store_bytes + worktree_bytes, "run": run_bytes, "checkpoints": ckpt_bytes, "n_checkpoints": ckpts,
                "ledgers": ledger_bytes, "n_ledgers": ledgers, "store": store_bytes, "worktree": worktree_bytes,
                "deletable_files": e.kind == "managed" || self.legacy_run_dir(&e).is_some(),
                // Where it lives on disk
                "run_dir": e.run_dir, "worktree_dir": e.worktree,
                "store_dir": if e.kind == "imported" { e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map(|d| d.display().to_string()) } else { None },
            }));
        }
        rows.sort_by(|a, b| b["total"].as_u64().cmp(&a["total"].as_u64()));
        Ok(json!({"experiments": rows, "ignored_runs": self.ignored_runs(), "disk_free": procs::disk_free_bytes(&self.settings.experiments)}))
    }

    pub async fn delete(&self, name: &str, delete_run: bool) -> Result<()> {
        let e = self.get(name)?;
        if e.kind == "imported" {
            return self.delete_imported(&e, delete_run).await;
        }
        if e.status.active() || e.status == Status::Creating || self.is_busy(name) {
            bail!("{name} is {}; stop it first", e.status.as_str());
        }
        if e.kind == "managed" {
            if let Some(wt) = &e.worktree {
                git::remove_worktree(&self.settings.repo, Path::new(wt)).await?;
            }
            let dir = self.settings.experiment_dir(name);
            // The run directory goes with `delete_run`, or when nothing was written to it (a draft that never ran)
            if dir.starts_with(&self.settings.experiments) && dir.exists() && (delete_run || only_empty_dirs(&dir)) {
                std::fs::remove_dir_all(&dir)?;
                // The group's directory, once empty
                if let Some(group_dir) = dir.parent().filter(|p| *p != self.settings.experiments) {
                    let _ = std::fs::remove_dir(group_dir);
                }
            }
            // The branch stays when it holds snapshots (the code the experiment ran); without commits of its own
            // (a draft) it goes, so that the name can be used again
            if let Some(branch) = &e.branch {
                match git::delete_redundant_branch(&self.settings.repo, branch).await {
                    Ok(true) => tracing::info!("{name}: deleted branch {branch} (no commits of its own)"),
                    Ok(false) => {}
                    Err(err) => tracing::warn!("{name}: branch {branch}: {err:#}"),
                }
            }
        }
        self.db().delete(name)?;
        Ok(())
    }
}
