//! Rebasing an experiment's branch onto a newer base, with a report of the config changes

use super::*;

/// The state key of a rebase in progress (the DB's `state` table)
fn rebase_intent(name: &str) -> String {
    format!("rebase:{name}")
}

/// A rebase report as plain text (the job log)
fn rebase_log(r: &Value) -> String {
    let mut out = format!(
        "{}: {} ({} -> {} {})\n",
        r["name"].as_str().unwrap_or(""),
        r["result"].as_str().or(r["error"].as_str()).unwrap_or(""),
        r["old_base"].as_str().unwrap_or("").get(..10).unwrap_or(""),
        r["onto"].as_str().unwrap_or(""),
        r["new_base"].as_str().unwrap_or("").get(..10).unwrap_or(""),
    );
    if let Some(files) = r["conflicts"].as_array() {
        out += "conflicting files:\n";
        files.iter().for_each(|f| out += &format!("  {}\n", f.as_str().unwrap_or("")));
    }
    if let Some(ext) = r["extension"].as_str() {
        out += &format!("extension: {ext}\n");
    }
    match &r["default_changes"] {
        Value::Array(changes) => {
            out += &format!("{} default config values changed between the bases\n", changes.len());
            for c in changes {
                out += &format!("  {} {}: {} -> {}\n", c["status"].as_str().unwrap_or(""), c["path"].as_str().unwrap_or(""), c["old"], c["new"]);
            }
        }
        Value::Object(o) => out += &format!("default config diff unavailable: {}\n", o.get("error").and_then(Value::as_str).unwrap_or("")),
        _ => {}
    }
    if r["validation"]["valid"] == false {
        out += &format!("the config is invalid on the new base (status now {}):\n{}\n", r["status"].as_str().unwrap_or(""), r["validation"]["log"].as_str().unwrap_or(""));
    } else if r["validation"]["valid"] == true {
        out += "the config is valid on the new base\n";
    } else if let Some(log) = r["validation"]["log"].as_str() {
        out += &format!("the config on the new base: {log}\n");
    }
    out
}

impl App {
    /// Only experiments that have not run can move to another base: a resume must run the code it ran with
    fn check_rebase(&self, e: &Experiment) -> Result<()> {
        if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Queued) {
            bail!("{} cannot be rebased in status {} (only drafts and queued experiments)", e.name, e.status.as_str());
        }
        if e.snapshot_commit.is_some() || e.options.get("resume_from").is_some() {
            bail!("{} has run already (a resume keeps its code)", e.name);
        }
        if e.base_commit.is_none() || !e.worktree.as_deref().is_some_and(|w| Path::new(w).exists()) {
            bail!("{} has no worktree or base commit", e.name);
        }
        Ok(())
    }

    /// How far the base of a draft or queued experiment is behind its base ref (if that is a branch), else main
    pub fn base_behind(&self, e: &Experiment) -> Option<Value> {
        if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Queued) || e.snapshot_commit.is_some() {
            return None;
        }
        let base = e.base_commit.as_deref()?;
        // Counted again only when a branch ref moved (two git processes per experiment; the list is polled every few
        // seconds). A rebase changes the base, hence the key
        let key = (base.to_string(), e.base_ref.clone().unwrap_or_default());
        let stamp = self.refs_stamp(&key.1);
        if let (Some(stamp), Some((at, v))) = (&stamp, self.behind_cache.lock().unwrap().get(&key)) {
            if stamp == at {
                return v.clone();
            }
        }
        let v = self.count_behind(base, e.base_ref.as_deref());
        if let Some(stamp) = stamp {
            self.behind_cache.lock().unwrap().insert(key, (stamp, v.clone()));
        }
        v
    }

    /// Modification times that change when a branch is created or moves: `refs/heads` (git renames a ref's lock file
    /// into place), the directory of a nested ref, `packed-refs`. None when the repository's git dir is not a directory
    fn refs_stamp(&self, base_ref: &str) -> Option<Vec<f64>> {
        let git = self.settings.repo.join(".git");
        let heads = git.join("refs/heads");
        let nested = Path::new(base_ref).parent().filter(|p| !p.as_os_str().is_empty()).map(|p| heads.join(p));
        let stamp = |p: &Path| std::fs::metadata(p).map_or(0.0, |m| crate::files::mtime(&m));
        git.is_dir().then(|| [Some(heads.clone()), nested, Some(git.join("packed-refs"))].iter().flatten().map(|p| stamp(p)).collect())
    }

    fn count_behind(&self, base: &str, base_ref: Option<&str>) -> Option<Value> {
        let repo = &self.settings.repo;
        // A fork's base ref is its parent's id, a pinned commit is no branch either: those compare with main
        let is_branch = |r: &str| git::count_commits(repo, &format!("refs/heads/{r}"), &format!("refs/heads/{r}")).is_some();
        let reference = base_ref.filter(|r| is_branch(r)).unwrap_or("main");
        let behind = git::count_commits(repo, base, &format!("refs/heads/{reference}"))?;
        Some(json!({"ref": reference, "commits": behind}))
    }

    /// Rebase an experiment onto `onto` (default main) in the background; returns the job id (its result: the report)
    pub fn rebase_job(self: &Arc<Self>, name: &str, onto: Option<&str>, by: &Actor) -> Result<i64> {
        self.check_rebase(&self.get(name)?)?;
        let onto = onto.filter(|o| !o.is_empty()).unwrap_or("main").to_string();
        // Busy from now on: the scheduler does not launch a queued experiment while it is rebased
        let busy = self.mark_busy_for_task(name)?;
        by.may("rebase it", [&self.get(name)?])?;
        let job = self.db().job_start(Some(name), "rebase")?;
        let (app, name) = (self.clone(), name.to_string());
        tokio::spawn(async move {
            let result = app.rebase(&name, &onto).await;
            drop(busy);
            let _ = match result {
                Ok(report) => app.db().job_end(job, report["ok"] == true, &rebase_log(&report), Some(&report)),
                Err(e) => app.db().job_end(job, false, &format!("{e:#}"), None),
            };
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// Rebase every draft and queued experiment of a group, one after the other; returns the job id (its result: a
    /// report per experiment)
    pub fn rebase_group_job(self: &Arc<Self>, group: &str, onto: Option<&str>, by: &Actor) -> Result<i64> {
        let names: Vec<String> = self
            .db()
            .list(false)?
            .into_iter()
            .filter(|e| e.group == group && e.kind == "managed" && matches!(e.status, Status::Draft | Status::Queued))
            .map(|e| e.name)
            .collect();
        if names.is_empty() {
            bail!("{group} has no draft or queued experiments");
        }
        let onto = onto.filter(|o| !o.is_empty()).unwrap_or("main").to_string();
        // All busy until their turn: none is launched with the old base meanwhile, and TaskBusy guards release on panic
        let targets: Vec<(String, Option<TaskBusy>)> =
            names.into_iter().map(|n| {
                let guard = self.mark_busy_for_task(&n).ok();
                (n, guard)
            }).collect();
        let job = {
            let db = self.db();
            let marked: Vec<Experiment> = db.list(false)?.into_iter().filter(|e| targets.iter().any(|(n, _)| *n == e.name)).collect();
            by.may("rebase them", &marked)?;
            db.job_start(None, "rebase")?
        };
        let (app, group) = (self.clone(), group.to_string());
        tokio::spawn(async move {
            let (mut reports, mut log, mut ok) = (vec![], String::new(), true);
            for (name, guard) in targets {
                let report = if let Some(_busy) = guard {
                    let r = app.rebase(&name, &onto).await;
                    r.unwrap_or_else(|e| json!({"name": name, "ok": false, "error": format!("{e:#}")}))
                } else {
                    json!({"name": name, "ok": false, "error": format!("{name} is busy")})
                };
                ok &= report["ok"] == true;
                log += &format!("### {name}\n{}\n", rebase_log(&report));
                reports.push(report);
            }
            let _ = app.db().job_end(job, ok, &log, Some(&json!({"group": group, "experiments": reports})));
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// The rebase itself (the caller holds the busy mark): git, then the database, the extension, the defaults that
    /// changed between the bases, and the validation of the (unchanged) config
    pub(super) async fn rebase(&self, name: &str, onto: &str) -> Result<Value> {
        let e = self.get(name)?;
        self.check_rebase(&e)?;
        let worktree = e.worktree_dir()?;
        let old = e.base_commit.clone().context("no base commit")?;
        let repo = &self.settings.repo;
        let new = git::resolve_commit(repo, onto).await.with_context(|| format!("resolve {onto}"))?;
        let mut report = json!({"name": name, "onto": onto, "old_base": old, "new_base": new, "ok": true});
        if new == old {
            report["result"] = json!("unchanged: the base is already at that commit");
            return Ok(report);
        }
        report["new_commits"] = json!(git::count_commits(repo, &old, &new));
        let config_path = self.config_path(&e)?;
        let config = std::fs::read(&config_path).with_context(|| format!("read {config_path:?}"))?;
        // The defaults as this experiment's code resolves them, before and after (its own changes are in both)
        let defaults_before = self.resolve_defaults(&worktree).await;

        // The intent first: a server restart in the middle of the git steps is finished or undone by recover_rebases
        let intent = rebase_intent(name);
        self.db().set_state(&intent, Some(&json!({"old": old, "new": new, "onto": onto})))?;
        let conflicts = git::rebase_worktree(&worktree, &old, &new).await;
        let conflicts = match conflicts {
            Ok(c) => c,
            Err(err) => {
                self.db().set_state(&intent, None)?;
                return Err(err);
            }
        };
        if !conflicts.is_empty() {
            self.db().set_state(&intent, None)?;
        }
        if !conflicts.is_empty() {
            report["ok"] = json!(false);
            report["result"] = json!("conflict: rebase aborted, nothing changed");
            report["conflicts"] = json!(conflicts);
            return Ok(report);
        }
        // Untracked, so the rebase cannot touch it; made sure of anyway
        if std::fs::read(&config_path).ok().as_deref() != Some(config.as_slice()) {
            std::fs::write(&config_path, &config)?;
        }
        self.db().update(name, &[("base_ref", s(onto)), ("base_commit", s(new.clone()))])?;
        self.db().set_state(&intent, None)?;
        report["result"] = json!("rebased");

        // The extension, like at creation: from the cache if its sources changed, else built at start
        report["extension"] = json!(if self.ext_key(&worktree, &old).await == self.ext_key(&worktree, &new).await {
            "sources unchanged".to_string()
        } else {
            match self.ext_from_cache(&worktree, &new).await? {
                Some(file) => format!("{file} from the cache"),
                None => "not cached for the new sources: it is built at start".to_string(),
            }
        });

        let defaults_after = self.resolve_defaults(&worktree).await;
        report["default_changes"] = match (defaults_before, defaults_after) {
            (Ok(a), Ok(b)) => {
                let format = self.base_format();
                let (a, b) = (format.parse(&a)?, format.parse(&b)?);
                let tree = crate::configtree::tree(&b, Some(&a));
                let changes: Vec<Value> = crate::configtree::differences(&tree)
                    .into_iter()
                    .map(|(path, status, old, new)| json!({"path": path, "status": status, "old": old, "new": new}))
                    .collect();
                json!(changes)
            }
            (Err(e), _) | (_, Err(e)) => json!({"error": format!("{e:#}")}),
        };

        let (valid, log) = self.validate(name).await?;
        if valid == Some(false) && self.get(name)?.status == Status::Queued {
            self.db().update(name, &[("status", s("draft")), ("queue_pos", null()), ("error", s(log.clone()))])?;
        }
        report["validation"] = if valid == Some(true) { json!({"valid": true}) } else { json!({"valid": valid, "log": log}) };
        report["status"] = json!(self.get(name)?.status.as_str());
        Ok(report)
    }

    /// Rebases a previous server process left unfinished (their intent is still recorded): undo a rebase in progress
    /// and the temporary commit of the uncommitted changes, then record the base the branch really has now (the new
    /// one if the rebase went through, else the old one)
    pub(super) async fn recover_rebases(&self) -> Result<()> {
        let experiments = self.db().list(true)?;
        for e in experiments {
            let intent = rebase_intent(&e.name);
            let Some(v) = self.db().state(&intent)? else { continue };
            let Some(worktree) = e.worktree.as_deref().map(PathBuf::from) else {
                self.db().set_state(&intent, None)?;
                continue;
            };
            let undone = git::undo_interrupted_rebase(&worktree).await?;
            let field = |k: &str| v[k].as_str().unwrap_or_default().to_string();
            let (old, new, onto) = (field("old"), field("new"), field("onto"));
            // On the new base: it is in the branch's history, and the old one is not (unless the new base contains it,
            // as when moving forward); a move back to an older base would otherwise look done before it ran
            let rebased = !new.is_empty()
                && git::is_ancestor(&worktree, &new, "HEAD").await?
                && (git::is_ancestor(&worktree, &old, &new).await? || !git::is_ancestor(&worktree, &old, "HEAD").await?);
            if rebased {
                self.db().update(&e.name, &[("base_ref", s(onto)), ("base_commit", s(new.clone()))])?;
            }
            self.db().set_state(&intent, None)?;
            tracing::warn!(
                "{}: a rebase was interrupted by a server restart{}; the branch is {}",
                e.name,
                if undone { " (undone what git had left)" } else { "" },
                if rebased { "on the new base" } else { "on its old base" }
            );
        }
        Ok(())
    }

    /// The base config resolved by the code in `worktree` (as at creation)
    async fn resolve_defaults(&self, worktree: &Path) -> Result<String> {
        Ok(self.resolve_config(worktree, &[]).await?.check("resolving the base config")?.stdout)
    }
}
