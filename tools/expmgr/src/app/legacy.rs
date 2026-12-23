//! Legacy runs (TensorBoard logs from before expmgr): import, ignore, restore

use super::*;

/// The scheduler state key of the legacy runs removed from expmgr (JSON list of run names)
pub const IGNORED_RUNS: &str = "ignored_runs";

fn ignored_runs(db: &Db) -> Vec<String> {
    let runs = db.state(IGNORED_RUNS).ok().flatten();
    runs.and_then(|v| v.as_array().map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())).unwrap_or_default()
}

/// Delete a legacy run directory, `lightning_logs` last: a deletion cut short leaves a directory that is still known as
/// a run's (`legacy_run_dir`). A link to a directory goes alone
fn remove_run_files(dir: &Path) -> std::io::Result<()> {
    if !dir.is_symlink() {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_file() {
                std::fs::remove_file(entry.path())?;
            } else if kind.is_dir() && entry.file_name() != "lightning_logs" {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
    }
    std::fs::remove_dir_all(dir)
}

impl App {
    /// Import legacy TensorBoard runs (all, or the given ones) and register them
    pub async fn import(&self, runs: Option<Vec<String>>, if_changed: bool) -> Result<Value> {
        let _guard = self.import_lock.lock().await;
        let job = self.db().job_start(None, "import")?;
        let out_dir = self.settings.imported_dir();
        let logs = self.settings.legacy_logs.display().to_string();
        let out = out_dir.display().to_string();
        let mut args = vec!["-m", "expmgr.importer", "--logs", logs.as_str(), "--out", out.as_str()];
        if if_changed {
            args.push("--if-changed");
        }
        let runs = runs.unwrap_or_default();
        for r in &runs {
            args.extend(["--run", r.as_str()]);
        }
        let ignored = self.ignored_runs();
        for r in &ignored {
            args.extend(["--skip", r.as_str()]);
        }
        // The key metrics are logged once per validation: the first a run has marks its validation ends
        let manifest = self.manifest();
        for m in &manifest.summary {
            args.extend(["--val-tag", m.tag.as_str()]);
        }
        let repo = self.settings.repo.clone();
        let result = self.python(&repo, &args).await;
        let (ok, log, value) = match result {
            Ok(o) if o.ok => {
                let value: Value = serde_json::from_str(o.stdout.lines().last().unwrap_or("[]")).unwrap_or(json!([]));
                (true, o.log(), value)
            }
            Ok(o) => (false, o.log(), Value::Null),
            Err(e) => (false, format!("{e:#}"), Value::Null),
        };
        if let Some(items) = value.as_array() {
            let db = self.db();
            // Read again: a run removed while the importer ran does not come back, and its new store goes
            let ignored = ignored_runs(&db);
            for item in items {
                if item.get("error").is_some() {
                    continue;
                }
                if let Some(run) = item.get("run").and_then(Value::as_str) {
                    if ignored.iter().any(|r| r == run) {
                        let _ = std::fs::remove_dir_all(out_dir.join(run));
                        continue;
                    }
                    let db_path = out_dir.join(run).join("metrics.db");
                    if db_path.exists() {
                        let source = self.settings.legacy_logs.join(run);
                        db.upsert_imported(run, &source.to_string_lossy(), &db_path.to_string_lossy())?;
                    }
                }
            }
        }
        self.db().job_end(job, ok, &procs::tail(&log, 4000), Some(&value))?;
        if !ok {
            bail!("import failed: {}", procs::tail(&log, 2000));
        }
        Ok(value)
    }

    /// Legacy runs removed from expmgr (their files kept): not imported again
    pub fn ignored_runs(&self) -> Vec<String> {
        ignored_runs(&self.db())
    }

    fn set_ignored_runs(&self, runs: &[String]) -> Result<()> {
        let value = json!(runs);
        self.db().set_state(IGNORED_RUNS, if runs.is_empty() { None } else { Some(&value) })
    }

    /// Import a removed legacy run again
    pub async fn restore_run(&self, run: &str) -> Result<Value> {
        let mut runs = self.ignored_runs();
        if !runs.iter().any(|r| r == run) {
            bail!("{run} was not removed");
        }
        runs.retain(|r| r != run);
        self.set_ignored_runs(&runs)?;
        self.import(Some(vec![run.to_string()]), false).await
    }

    /// The legacy run directory of an imported experiment, if it is one that may be deleted: directly under the
    /// legacy logs, a TensorBoard run (lightning_logs inside), not a code/config/state directory
    pub(super) fn legacy_run_dir(&self, e: &Experiment) -> Option<PathBuf> {
        let dir = PathBuf::from(e.run_dir.as_deref()?);
        let name = dir.file_name()?.to_string_lossy().to_string();
        let ok = dir.parent() == Some(self.settings.legacy_logs.as_path())
            && !["code-", "configs-", "expmgr", "experiments", "dashboard"].iter().any(|p| name.starts_with(p))
            && dir.join("lightning_logs").is_dir();
        ok.then_some(dir)
    }

    /// The code an imported (legacy) run ran with: the queue scripts (`training_logs/configs-*/run_*.sh`) name it as
    /// `<run>:code-<x>` or, in a script that mentions the run, as the only `training_logs/code-<x>` worktree
    pub fn legacy_code_dir(&self, e: &Experiment) -> Option<PathBuf> {
        // The worktree chosen for an earlier render of this run
        if let Some(w) = e.worktree.as_deref().map(PathBuf::from).filter(|w| w.is_dir()) {
            return Some(w);
        }
        let run = Path::new(e.run_dir.as_deref()?).file_name()?.to_string_lossy().to_string();
        let logs = &self.settings.legacy_logs;
        let mut scripts: Vec<PathBuf> = std::fs::read_dir(logs)
            .ok()?
            .flatten()
            .map(|d| d.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("configs-")))
            .flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()))
            .filter(|f| f.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("run_") && n.ends_with(".sh") }))
            .collect();
        scripts.sort();
        let word = |text: &str, at: usize, len: usize| {
            let ok = |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '-' || c == '_'));
            ok(text[..at].chars().next_back()) && ok(text[at + len..].chars().next())
        };
        let code_name = |s: &str| s.chars().take_while(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.')).collect::<String>();
        let mut fallback = None;
        for script in scripts {
            let Ok(text) = std::fs::read_to_string(&script) else { continue };
            // Without comments (they mention other runs)
            let text: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).map(|l| format!("{l}\n")).collect();
            let mentions: Vec<usize> = text.match_indices(&run).map(|(i, _)| i).filter(|&i| word(&text, i, run.len())).collect();
            for &i in &mentions {
                if let Some(rest) = text[i + run.len()..].strip_prefix(":code-") {
                    let dir = logs.join(format!("code-{}", code_name(rest)));
                    if dir.is_dir() {
                        return Some(dir);
                    }
                }
            }
            if !mentions.is_empty() && fallback.is_none() {
                let mut dirs: Vec<String> = text.match_indices("training_logs/code-").map(|(i, m)| code_name(&text[i + m.len()..])).collect();
                dirs.sort();
                dirs.dedup();
                if let [only] = dirs.as_slice() {
                    let dir = logs.join(format!("code-{only}"));
                    if dir.is_dir() {
                        fallback = Some(dir);
                    }
                }
            }
        }
        fallback
    }

    /// Legacy runs (directory names under the legacy logs) with a live training process, imported or not yet
    pub fn running_legacy_runs(&self) -> HashSet<String> {
        let trainings = procs::training_processes(&self.manifest());
        procs::legacy_run_names(&trainings)
            .into_iter()
            .filter(|name| self.settings.legacy_logs.join(name).join("lightning_logs").is_dir())
            .collect()
    }

    /// Remove an imported run: its import (metrics store) and its entry; it is not imported again. With
    /// `delete_files` its legacy run directory (TensorBoard logs, checkpoints, ledgers) is deleted as well.
    pub(super) async fn delete_imported(&self, e: &Experiment, delete_files: bool) -> Result<()> {
        let run = e.run_dir.as_deref().and_then(|d| Path::new(d).file_name()).map(|n| n.to_string_lossy().to_string());
        let run = run.context("imported run without a run directory")?;
        let files = match delete_files {
            true => Some(self.legacy_run_dir(e).with_context(|| format!("{}: not a legacy run directory that can be deleted", e.name))?),
            false => None,
        };
        let store = self.settings.imported_dir().join(&run);
        if store.starts_with(self.settings.imported_dir()) && store.is_dir() {
            super::storage::remove_dir(&store).await?;
        }
        if let Some(dir) = files {
            let path = dir.clone();
            let removed = tokio::task::spawn_blocking(move || remove_run_files(&path)).await?;
            removed.with_context(|| format!("delete {}", dir.display()))?;
            tracing::info!("{}: deleted {}", e.name, dir.display());
        }
        let mut runs = self.ignored_runs();
        if !runs.contains(&run) {
            runs.push(run);
            self.set_ignored_runs(&runs)?;
        }
        self.db().delete(&e.name)?;
        Ok(())
    }
}
