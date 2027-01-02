//! Disk use per experiment, and deleting experiments

use super::*;

pub fn tree_size(dir: &Path, filter: &dyn Fn(&Path) -> bool) -> (u64, u64) {
    let files = crate::files::walk([dir.to_path_buf()], |p| filter(p));
    (files.iter().map(|(_, m)| m.len()).sum(), files.len() as u64)
}

/// A directory tree without files (only empty directories)
pub(super) fn only_empty_dirs(dir: &Path) -> bool {
    std::fs::read_dir(dir).map_or(false, |entries| {
        entries.flatten().all(|e| e.file_type().is_ok_and(|t| t.is_dir()) && only_empty_dirs(&e.path()))
    })
}

/// Remove a directory tree off the async threads (a run can hold hundreds of GB)
pub(super) async fn remove_dir(dir: &Path) -> Result<()> {
    let path = dir.to_path_buf();
    let removed = tokio::task::spawn_blocking(move || std::fs::remove_dir_all(path)).await?;
    removed.with_context(|| format!("delete {}", dir.display()))
}

impl App {
    /// Disk use per experiment (archived ones included), largest first
    pub fn storage(&self) -> Result<Value> {
        let experiments = self.db().list(true)?;
        let mut rows: Vec<Value> = experiments.iter().map(|e| self.disk_use(e)).collect();
        rows.sort_by(|a, b| b["total"].as_u64().cmp(&a["total"].as_u64()));
        Ok(json!({"experiments": rows, "ignored_runs": self.ignored_runs(), "disk_free": procs::disk_free_bytes(&self.settings.experiments)}))
    }

    /// The checkpoint entries in a run directory of the experiment. None with a warning if its adapter cannot be read:
    /// they still count as files of the run
    pub(super) fn entries_in(&self, e: &Experiment, dir: &Path) -> Vec<crate::executor::Ckpt> {
        self.adapter_of(e).map(|a| a.checkpoints.list(dir)).unwrap_or_else(|err| {
            tracing::warn!("its checkpoints are not told apart: {err:#}");
            vec![]
        })
    }

    /// The disk use of one experiment on this machine
    pub(super) fn disk_use(&self, e: &Experiment) -> Value {
        let run = e.run_dir.as_deref().map(PathBuf::from);
        let size = |f: &dyn Fn(&Path) -> bool| run.as_ref().map_or((0, 0), |r| tree_size(r, f));
        let (run_bytes, _) = size(&|_| true);
        // Disk use of this machine: the local run directory, also the mirror of a run elsewhere (not its executor)
        let entries = run.as_ref().map(|r| self.entries_in(e, r)).unwrap_or_default();
        let (ckpt_bytes, ckpts) = (entries.iter().map(|c| c.bytes).sum::<u64>(), entries.len());
        let (ledger_bytes, ledgers) = size(&|p| p.extension().is_some_and(|x| x == "db") && p.parent().is_some_and(|d| d.ends_with("ledgers")));
        // The metrics store (imported runs: in the state directory; managed: inside the run directory)
        let store_bytes = match e.kind.as_str() {
            "imported" => e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map_or(0, |d| tree_size(d, &|_| true).0),
            _ => 0,
        };
        // Only an experiment's own worktree (imported runs name a shared legacy code directory)
        let worktree_bytes = e.worktree.as_deref().filter(|_| e.kind == "managed").map_or(0, |w| tree_size(Path::new(w), &|p| !p.components().any(|c| c.as_os_str() == ".git")).0);
        json!({
            "name": e.name, "group": e.group, "kind": e.kind, "status": e.status.as_str(), "archived": e.archived,
            "total": run_bytes + store_bytes + worktree_bytes, "run": run_bytes, "checkpoints": ckpt_bytes, "n_checkpoints": ckpts,
            "ledgers": ledger_bytes, "n_ledgers": ledgers, "store": store_bytes, "worktree": worktree_bytes,
            "deletable_files": self.files_deletable(e),
            // Where it lives on disk
            "run_dir": e.run_dir, "worktree_dir": e.worktree,
            "store_dir": if e.kind == "imported" { e.metrics_db.as_deref().and_then(|m| Path::new(m).parent()).map(|d| d.display().to_string()) } else { None },
        })
    }

    /// Whether its run directory is expmgr's to delete
    pub(super) fn files_deletable(&self, e: &Experiment) -> bool {
        e.kind == "managed" || self.legacy_run_dir(e).is_some()
    }

    /// Why the experiment cannot be deleted now, and what to do about it. The caller looks at its busy mark
    pub(super) fn deletion_refusal(&self, e: &Experiment) -> Result<Option<String>> {
        let name = &e.name;
        if e.status.active() || e.status == Status::Queued {
            // An active one says what it is at, e.g. "finishing: pulling last.ckpt"
            let at = e.error.as_deref().filter(|_| e.status.active()).map(|at| format!(" ({at})")).unwrap_or_default();
            return Ok(Some(format!("{name} is {}{at}; stop it first (expmgr stop {name})", e.status.as_str())));
        }
        if e.status == Status::Creating {
            return Ok(Some(format!("{name} is being created; wait until it is a draft")));
        }
        if e.kind == "imported" && self.alive(e, &self.running_legacy_runs()) == Some(true) {
            return Ok(Some(format!("{name} is still training outside of expmgr; wait for its end or stop it there")));
        }
        if self.is_pulling(name) {
            return Ok(Some(format!("{name}: its checkpoints are being pulled from its host; wait for the end of the pull")));
        }
        let canonical = |dir: &Option<String>| dir.as_deref().map(|d| crate::locks::canonical(Path::new(d)));
        let dir = canonical(&e.run_dir);
        // Its worktree goes too (not the code directory that imported runs share); a job of another one may run its code
        let worktree = canonical(&e.worktree).filter(|_| e.kind == "managed");
        let uses = |spec: &crate::jobs::JobSpec| {
            let locations = spec.reads.iter().chain(&spec.writes).filter_map(|l| crate::locks::Location::parse(l));
            let mut code = spec.code.iter().map(|c| &c.worktree).chain([&spec.cwd]);
            dir.as_ref().is_some_and(|d| locations.into_iter().any(|l| matches!(l, crate::locks::Location::Local(p) if p.starts_with(d))))
                || worktree.as_ref().is_some_and(|w| code.any(|c| crate::locks::canonical(c).starts_with(w)))
        };
        let jobs = self.db().detached_jobs()?;
        let job = jobs.iter().find(|j| j.experiment.as_ref() == Some(name) || Self::job_spec(j).is_some_and(|s| uses(&s)));
        Ok(job.map(|j| format!("{name}: job {} ({}) uses its files; wait for it or cancel it (expmgr job-cancel {})", j.id, j.kind, j.id)))
    }

    pub async fn delete(&self, name: &str, delete_run: bool, by: &Actor) -> Result<()> {
        let _busy = self.mark_busy(name)?;
        let e = self.get(name)?;
        by.may("delete it", [&e])?;
        self.delete_marked(&e, delete_run).await
    }

    /// Delete an experiment (the caller holds its busy mark). Cut short, it can be repeated: its row goes last
    pub(super) async fn delete_marked(&self, e: &Experiment, delete_run: bool) -> Result<()> {
        let name = &e.name;
        if let Some(refusal) = self.deletion_refusal(e)? {
            bail!(refusal);
        }
        self.forget_checkpoints(name);
        if e.kind == "imported" {
            return self.delete_imported(e, delete_run).await;
        }
        if e.kind == "managed" {
            if let Some(wt) = &e.worktree {
                git::remove_worktree(&self.settings.repo, Path::new(wt), &self.settings.experiments).await?;
            }
            let dir = self.settings.experiment_dir(name);
            // The run directory goes with `delete_run`, or when nothing was written to it (a draft that never ran)
            if dir.starts_with(&self.settings.experiments) && dir.exists() && (delete_run || only_empty_dirs(&dir)) {
                remove_dir(&dir).await?;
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
            // The submitted or fetched code
            let code = git::code_ref(name);
            if git::git(&self.settings.repo, &["show-ref", "--verify", "--quiet", &code]).await?.ok {
                git::git_ok(&self.settings.repo, &["update-ref", "-d", &code]).await?;
            }
        }
        self.db().delete(name)?;
        Ok(())
    }
}
