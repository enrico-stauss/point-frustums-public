//! Creating an experiment (worktree, branch, config), its config files, validation and enqueueing

use super::storage::only_empty_dirs;
use super::*;
use crate::configformat::Format;

/// Options expmgr sets itself (a pending resume, the launcher's paths): clients can neither set nor remove them
pub const SERVER_OPTIONS: [&str; 9] =
    ["resume_from", "recover", "recoveries", "placement", "EXPMGR_RESUME", "EXPMGR_REPO", "EXPMGR_RUN_DIR", "EXPMGR_DB", "EXPMGR_EXECUTOR"];

/// What a validation says when the adapter has no command for it
const NOT_CHECKED: &str = "not checked: this project names no command that checks a config; set [adapter].validate in expmgr.toml, and \
    every config is checked before it is queued";

/// Refuse options a client may not touch (see SERVER_OPTIONS)
pub fn check_client_options(options: &Value) -> Result<()> {
    for key in options.as_object().into_iter().flat_map(|o| o.keys()) {
        let how = match key.as_str() {
            "placement" => "to choose where it runs use `expmgr place <experiment> <host|local|any-remote>`",
            _ => "to continue from a checkpoint use `expmgr resume <experiment>`",
        };
        ensure!(!SERVER_OPTIONS.contains(&key.as_str()), "the option {key} is set by expmgr itself; {how}");
    }
    check_policies(options)
}

/// The restart and pull policies of the options, and that they go together: a recovery resumes from a checkpoint pulled
/// here, so `restart-from-checkpoint` needs `ckpt_pull: new`
pub fn check_policies(options: &Value) -> Result<()> {
    let restart = super::RestartPolicy::of(options)?;
    let pull = super::PullPolicy::of(options)?;
    ensure!(
        restart != super::RestartPolicy::RestartFromCheckpoint || pull == super::PullPolicy::New,
        "restart_policy restart-from-checkpoint resumes from the newest checkpoint pulled here while it trains: it needs ckpt_pull \"new\""
    );
    Ok(())
}

/// Resolve a config file path against `repo` and verify it is a regular file inside the repository
/// (canonicalizing both ends so `..` segments and symlinks cannot escape).
pub(crate) fn repo_config_file(repo: &Path, file: &str) -> Result<PathBuf> {
    let root = crate::files::canonicalize(repo).with_context(|| format!("repository {}", repo.display()))?;
    let path = crate::files::canonicalize(&root.join(file))
        .with_context(|| format!("no such config file {file}: pass a file inside the repository {}", root.display()))?;
    ensure!(
        path.starts_with(&root),
        "{file} is outside the repository {}: configs are read from the repository only; pass a path inside the repository",
        root.display()
    );
    ensure!(
        path.is_file(),
        "{file} is not a regular file: pass a config file inside the repository {}",
        root.display()
    );
    Ok(path)
}

/// Only files of the repository: the paths reach the config resolver / trainer command line
fn repo_config_files(repo: &Path, files: &[String]) -> Result<Vec<String>> {
    files.iter().map(|f| repo_config_file(repo, f).map(|p| p.display().to_string())).collect()
}

#[derive(Deserialize, Debug, Default)]
pub struct CreateRequest {
    /// The name within the group
    pub name: String,
    /// The group (default: the parent's, else `default`)
    pub group: Option<String>,
    #[serde(default)]
    pub description: String,
    /// Fork: base the branch on this experiment (its snapshot, or its branch and uncommitted changes) and copy its
    /// config; for an imported run only the config is taken
    pub parent: Option<String>,
    /// The commit/branch to create the experiment branch from (default: the parent's, else main)
    pub base_ref: Option<String>,
    /// Fetch `base_ref` from the repository's git remote first: a branch, a tag or a full commit id there
    #[serde(default)]
    pub fetch: bool,
    /// `base_ref` is a commit that was submitted or fetched for this experiment (see submit.rs; no request sets it)
    #[serde(skip)]
    pub brought: bool,
    /// The user of the session that asks (no request sets it)
    #[serde(skip)]
    pub owner: Option<String>,
    /// Resolve the config from the base config and these overlay files (paths relative to the repository, those of a
    /// submitted or fetched commit to its files)
    #[serde(default)]
    pub config_files: Vec<String>,
    /// Use this complete config text
    pub config_text: Option<String>,
    /// Launcher environment overrides (EXPMGR_VAL_SAMPLES, EXPMGR_TRAIN_PC_EVERY, ...)
    #[serde(default)]
    pub options: Value,
}

impl CreateRequest {
    /// The id of the experiment; refused if the name is not valid
    fn id(&self) -> Result<String> {
        validate_name(&self.name)?;
        let group = match (&self.group, &self.parent) {
            (Some(g), _) if !g.is_empty() => g.clone(),
            (_, Some(p)) => split_id(p)?.0.to_string(),
            _ => "default".into(),
        };
        validate_name(&group)?;
        Ok(format!("{group}/{}", self.name))
    }
}

fn ensure_free(db: &Db, id: &str) -> Result<()> {
    ensure!(db.get(id)?.is_none(), "an experiment {id} exists already");
    Ok(())
}

impl App {
    /// Refuse a request whose name is not valid or taken, before the work of getting its code. `create` looks again
    pub(super) fn check_new(&self, req: &CreateRequest) -> Result<()> {
        ensure_free(&self.db(), &req.id()?)
    }

    /// Register the experiment and prepare it in the background; returns the job id
    pub fn create(self: &Arc<Self>, req: CreateRequest) -> Result<i64> {
        let id = req.id()?;
        let config_files = if req.brought { vec![] } else { repo_config_files(&self.settings.repo, &req.config_files)? };
        // Everything an experiment writes into its branch lives under its own path: branches of different
        // experiments merge without conflicts
        let branch = format!("exp/{id}");
        let dir = self.settings.experiment_dir(&id);
        let (worktree, run_dir) = (dir.join("code"), dir.join("run"));
        let busy = self.mark_busy_for_task(&id)?;
        let config_rel;
        {
            let db = self.db();
            ensure_free(&db, &id)?; // under the lock that also inserts it: two requests may name the same one
            // Empty directories (left by a deleted draft) do not count; files do (the run of a deleted experiment)
            if dir.exists() && !only_empty_dirs(&dir) {
                bail!("{dir:?} exists already and holds files (the run of a deleted experiment?): choose another name, or delete it");
            }
            if dir.exists() {
                std::fs::remove_dir_all(&dir)?;
            }
            let parent = req.parent.as_deref().map(|p| db.must_get(p)).transpose()?;
            // A fork has its parent's format; a text comes without a name and is in the project's
            let format = match &parent {
                Some(p) if req.config_text.is_none() => self.config_format(p),
                _ => self.base_format(),
            };
            config_rel = format!("experiments/{id}/config.{}", format.extension());
            // Code from elsewhere is measured against main: what it adds is the experiment's change
            let named = req.base_ref.as_ref().or(req.parent.as_ref()).filter(|_| !req.brought);
            let base = named.cloned().unwrap_or_else(|| "main".into());
            check_client_options(&req.options)?;
            let options = if req.options.is_object() { req.options.clone() } else { json!({}) };
            let tx = db.conn.unchecked_transaction()?;
            db.insert_managed(
                &id,
                &config_rel,
                &req.description,
                req.parent.as_deref(),
                &base,
                &branch,
                &worktree.to_string_lossy(),
                &run_dir.to_string_lossy(),
                &options,
            )?;
            db.update(&id, &[("owner", req.owner.clone().into())])?;
            tx.commit()?;
        }
        let job = self.db().job_start(Some(&id), "create")?;
        let app = self.clone();
        tokio::spawn(async move {
            let result = app.create_inner(&req, &id, &worktree, &run_dir, &config_rel, &config_files).await;
            let db = app.db();
            drop(busy); // under the lock: who sees the end of the job finds the experiment free
            match result {
                Ok(log) => {
                    let _ = db.update(&id, &[("status", s("draft")), ("error", null())]);
                    let _ = db.job_end(job, true, &log, None);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    let _ = db.update(&id, &[("status", s("error")), ("error", s(msg.clone()))]);
                    let _ = db.job_end(job, false, &msg, None);
                }
            }
        });
        Ok(job)
    }

    async fn create_inner(
        &self,
        req: &CreateRequest,
        id: &str,
        worktree: &Path,
        run_dir: &Path,
        config_rel: &str,
        config_files: &[String],
    ) -> Result<String> {
        let repo = &self.settings.repo;
        let mut log = String::new();
        let parent = match &req.parent {
            Some(p) => Some(self.get(p)?),
            None => None,
        };
        // An imported parent ran with the code of a legacy worktree (training_logs/code-*): its config only validates
        // against that code, so the fork starts from it (main may lack options the run used)
        let legacy_code = parent.as_ref().filter(|p| p.kind == "imported").and_then(|p| self.legacy_code_dir(p));
        let explicit = req.base_ref.as_deref().is_some_and(|r| !r.is_empty());
        // The commit to branch from: an explicit ref, else the parent's code (managed: its snapshot or branch;
        // imported: the HEAD of the worktree it ran in), else main
        let base_ref = match (&req.base_ref, &parent, &legacy_code) {
            (Some(r), _, _) if !r.is_empty() => r.clone(),
            (_, Some(p), _) if p.kind == "managed" => {
                p.snapshot_commit.clone().or_else(|| p.branch.clone()).context("parent has no branch")?
            }
            (_, Some(_), Some(dir)) => git::resolve_commit(dir, "HEAD").await.with_context(|| format!("HEAD of {}", dir.display()))?,
            _ => "main".into(),
        };
        let commit = git::resolve_commit(repo, &base_ref).await.with_context(|| format!("resolve {base_ref}"))?;
        if let (false, Some(dir)) = (explicit, &legacy_code) {
            log += &format!("code of the imported parent: {} ({commit})\n", dir.display());
        }
        let mut base_commit = commit.clone();
        if req.brought {
            // The experiment is in the database since `create` and leaves it after its ref: no ref without an experiment
            git::git_ok(repo, &["update-ref", &git::code_ref(id), &commit]).await?;
            // Where it left main: the diff shows, and a rebase keeps, what came with it
            base_commit = git::git_ok(repo, &["merge-base", "refs/heads/main", &commit]).await.unwrap_or(base_commit);
        }
        self.db().update(id, &[("base_commit", s(base_commit))])?;
        std::fs::create_dir_all(run_dir)?;
        let added = git::add_worktree(repo, worktree, &format!("exp/{id}"), &commit, !req.brought).await;
        if added.is_err() && req.brought {
            // A branch of that name from before is not this code: with the ref, a deletion would take it for that
            git::git_ok(repo, &["update-ref", "-d", &git::code_ref(id)]).await?;
        }
        added?;
        log += &format!("worktree {} on exp/{id} at {base_ref} ({commit})\n", worktree.display());

        // ... with the uncommitted changes of that legacy worktree
        if let (false, Some(dir)) = (explicit, &legacy_code) {
            let patch = git::uncommitted_patch(dir).await?;
            if !patch.trim().is_empty() {
                git::apply_patch(worktree, &patch).await?;
                log += &format!("applied the uncommitted changes of {}\n", dir.display());
            }
        }

        // Uncommitted code changes of a parent that has not run yet are carried over
        if let Some(p) = parent.as_ref().filter(|p| p.kind == "managed" && p.snapshot_commit.is_none()) {
            if req.base_ref.as_deref().is_none_or(str::is_empty) {
                if let Some(pw) = &p.worktree {
                    let patch = git::uncommitted_patch(Path::new(pw)).await?;
                    if !patch.trim().is_empty() {
                        git::apply_patch(worktree, &patch).await?;
                        log += "applied the uncommitted changes of the parent\n";
                    }
                }
            }
        }

        // Links to machine specific files of the main checkout that git ignores (e.g. the data root)
        let manifest = self.manifest();
        for rel in &manifest.worktree.link {
            let source = repo.join(rel);
            if source.exists() {
                let target = worktree.join(rel);
                let _ = std::fs::remove_file(&target);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                if crate::files::link(&source, &target)? {
                    log += &format!("copied {rel} (this system allows no symbolic links): later changes of it do not reach the experiment\n");
                }
            }
        }
        // The compiled extension, if cached for this version of the sources
        match self.ext_from_cache(worktree, &commit).await? {
            Some(file) => log += &format!("extension {file} from the cache\n"),
            None => log += "extension: not cached for these sources, it is built at start\n",
        }

        // The config
        let config = if let Some(text) = &req.config_text {
            text.clone()
        } else if let Some(p) = &parent {
            if p.kind == "managed" {
                let path = self.config_path(p)?;
                std::fs::read_to_string(&path).with_context(|| format!("read {path:?}"))?
            } else {
                run_record(p)
                    .get("config")
                    .and_then(Value::as_str)
                    .context("the imported run has no saved config")?
                    .to_string()
            }
        } else {
            let own = if req.brought { repo_config_files(worktree, &req.config_files)? } else { config_files.to_vec() };
            let files: Vec<&str> = own.iter().map(String::as_str).collect();
            self.resolve_config(worktree, &files).await?.check("resolving the config")?.stdout
        };
        let config = self.manifest().adapter.rewrite_paths(Format::of(config_rel), &config, run_dir, repo);
        let path = worktree.join(config_rel);
        std::fs::create_dir_all(path.parent().context("config path")?)?;
        std::fs::write(&path, config)?;
        log += &format!("config written to {}\n", path.display());
        Ok(log)
    }

    pub fn config_path(&self, e: &Experiment) -> Result<PathBuf> {
        Ok(Path::new(e.worktree.as_deref().context("no worktree (imported run)")?).join(&e.config_rel))
    }

    pub fn read_config(&self, name: &str) -> Result<String> {
        let e = self.get(name)?;
        if e.kind == "imported" {
            return Ok(run_record(&e).get("config").and_then(Value::as_str).unwrap_or("").to_string());
        }
        Ok(std::fs::read_to_string(self.config_path(&e)?)?)
    }

    /// Save the config; a changed config of a queued experiment sends it back to draft (it was validated with the
    /// old one, and would otherwise fail only when its turn comes). Returns the status afterwards
    pub fn write_config(&self, name: &str, text: &str, by: &Actor) -> Result<Status> {
        // Busy while saving: the scheduler does not launch it meanwhile (status read after the mark)
        let _busy = self.mark_busy(name)?;
        let e = self.get(name)?;
        if e.kind != "managed" || !e.status.editable() {
            bail!("the config of {name} cannot be edited in status {}", e.status.as_str());
        }
        let path = self.config_path(&e)?;
        if std::fs::read_to_string(&path).ok().as_deref() == Some(text) {
            return Ok(e.status);
        }
        by.may("change its config", [&e])?;
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &path)?;
        if e.status == Status::Queued {
            self.db().update(name, &[("status", s("draft")), ("queue_pos", null())])?;
            return Ok(Status::Draft);
        }
        Ok(e.status)
    }

    /// A config to start from for `target` (shown in its editor, saved only by the user): the config of another
    /// experiment, or overlay files resolved onto the base config with the target's code; output paths point at the
    /// target's run directory
    pub async fn config_from(&self, target: &str, source: Option<&str>, file: Option<&str>) -> Result<String> {
        let e = self.get(target)?;
        let run_dir = e.run_path()?;
        let ours = self.config_format(&e);
        let text = match (source, file) {
            (Some(source), _) => {
                let theirs = self.config_format(&self.get(source)?);
                ensure!(
                    theirs == ours,
                    "the config of {source} is a .{} and that of {target} a .{}: fork {source} to start from it",
                    theirs.extension(),
                    ours.extension()
                );
                self.read_config(source)?
            }
            (None, Some(file)) => {
                // Overlays are resolved onto the base config, which may have changed its format since this experiment
                let theirs = self.base_format();
                ensure!(
                    theirs == ours,
                    "the project's base config is a .{} and the config of {target} a .{}: create a new experiment to start from {file}",
                    theirs.extension(),
                    ours.extension()
                );
                let worktree = e.worktree_dir()?;
                // Only files of the repository (its worktrees included): the path ends up in the trainer's command line
                let path = repo_config_file(&self.settings.repo, file)?.display().to_string();
                self.resolve_config(&worktree, &[&path]).await?.check("resolving the config")?.stdout
            }
            _ => bail!("give a source experiment or a file"),
        };
        if text.trim().is_empty() {
            bail!("the source has no config");
        }
        Ok(self.manifest().adapter.rewrite_paths(ours, &text, &run_dir, &self.settings.repo))
    }

    /// Parameter descriptions of an experiment's config, derived from its own code (python/expmgr/configdocs.py),
    /// cached per config and commit. Imported runs use the code of the main checkout.
    pub async fn config_docs(&self, id: &str) -> Result<Value> {
        let e = self.get(id)?;
        let text = self.read_config(id)?;
        let (cwd, head) = match e.worktree.as_deref().filter(|w| Path::new(w).exists()) {
            Some(w) => (PathBuf::from(w), git::git_ok(Path::new(w), &["rev-parse", "HEAD"]).await.unwrap_or_default()),
            None => (self.settings.repo.clone(), "main".into()),
        };
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (text.as_str(), head.as_str(), cwd.as_path()).hash(&mut h);
        let cache = self.settings.state.join("docs").join(format!("{:016x}.json", h.finish()));
        if let Ok(cached) = std::fs::read_to_string(&cache) {
            if let Ok(v) = serde_json::from_str(&cached) {
                return Ok(v);
            }
        }
        std::fs::create_dir_all(cache.parent().unwrap())?;
        // The descriptions are read from YAML, which JSON is too
        let config = cache.with_extension("yaml");
        std::fs::write(&config, match self.config_format(&e) {
            Format::Yaml => text,
            format => serde_json::to_string(&format.parse(&text)?)?,
        })?;
        let out = self.python(&cwd, &["-m", "expmgr.configdocs", "--config", &config.display().to_string()]).await;
        let _ = std::fs::remove_file(&config);
        let out = out?.check("deriving the parameter descriptions")?;
        let value: Value = serde_json::from_str(out.stdout.trim()).context("configdocs output")?;
        std::fs::write(&cache, value.to_string())?;
        Ok(value)
    }

    /// Whether the config is valid by the adapter's `validate` command (lightning-cli: it parses and type-checks
    /// all of it), and the reason if not. None: the adapter names no command, so nothing checked it
    pub async fn validate(&self, name: &str) -> Result<(Option<bool>, String)> {
        let e = self.get(name)?;
        let worktree = e.worktree_dir()?;
        let config = self.config_path(&e)?;
        let manifest = self.manifest();
        let Some(command) = &manifest.adapter.validate else {
            std::fs::read_to_string(&config).with_context(|| format!("read the config {}", config.display()))?;
            return Ok((None, NOT_CHECKED.into()));
        };
        let mut vars = self.adapter_vars(&worktree);
        vars.insert("config".into(), config.display().to_string());
        let out = self.run_in(&worktree, &crate::jobs::expand_all(command, &vars)?).await?;
        Ok((Some(out.ok), if out.ok { "valid".into() } else { procs::tail(&out.stderr, 6000) }))
    }

    /// Why `name` cannot be started now, by validation first (`validate`) or directly: checked before a start writes
    /// anything (`start --on` places it first), and again by the start itself
    pub fn start_refused(&self, name: &str, validate: bool) -> Result<()> {
        self.start_refusal(&self.get(name)?, validate)?;
        if self.busy.lock().unwrap_or_else(|e| e.into_inner()).contains(name) {
            bail!(busy_message(name));
        }
        Ok(())
    }

    /// The status checks of a start (validated or direct)
    fn start_refusal(&self, e: &Experiment, validate: bool) -> Result<()> {
        let name = &e.name;
        if validate {
            if e.kind != "managed" || !e.status.editable() {
                bail!("{name} cannot be validated/started in status {}", e.status.as_str());
            }
            if e.status == Status::Queued {
                bail!("{name} is queued already");
            }
        } else {
            if e.kind != "managed" || !matches!(e.status, Status::Draft | Status::Error) {
                bail!("{name} cannot be started in status {}", e.status.as_str());
            }
            if e.status == Status::Error && !self.config_path(e).is_ok_and(|p| p.exists()) {
                bail!("{name} failed during creation; delete and recreate it");
            }
        }
        Ok(())
    }

    pub fn validate_job(self: &Arc<Self>, name: &str, then_enqueue: bool) -> Result<i64> {
        let e = self.get(name)?;
        if then_enqueue {
            self.start_refusal(&e, true)?;
        } else if e.kind != "managed" || !e.status.editable() {
            bail!("{name} cannot be validated/started in status {}", e.status.as_str());
        }
        let busy = self.mark_busy_for_task(name)?;
        let job = self.db().job_start(Some(name), if then_enqueue { "start" } else { "validate" })?;
        let app = self.clone();
        let name = name.to_string();
        tokio::spawn(async move {
            let result = app.validate(&name).await;
            {
                let db = app.db();
                drop(busy); // under the lock, as in `create`
                match result {
                    Ok((valid, log)) => {
                        // A config that nothing checked (null) is queued too: only an invalid one is refused
                        let refused = valid == Some(false);
                        let _ = db.job_end(job, !refused, &log, Some(&json!({"valid": valid})));
                        if then_enqueue && !refused {
                            if let Ok(e) = db.must_get(&name) {
                                if e.status.editable() && e.status != Status::Queued {
                                    let _ = db.enqueue(&name);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = db.job_end(job, false, &format!("{e:#}"), None);
                    }
                }
            }
            app.wake.notify_one();
        });
        Ok(job)
    }

    /// Queue without validation (API option; the validation costs ~15 s)
    pub fn enqueue_now(&self, name: &str) -> Result<()> {
        let _busy = self.mark_busy(name)?;
        self.start_refusal(&self.get(name)?, false)?;
        self.db().enqueue(name)?;
        self.wake.notify_one();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_config_file_enforces_repository_containment() {
        let base = tempfile::tempdir().unwrap();
        let repo = base.path().join("repo");
        let sibling = base.path().join("repo-evil");
        std::fs::create_dir_all(repo.join("configs")).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();

        let inside = repo.join("configs/base.yaml");
        let secret = sibling.join("secret.yaml");
        std::fs::write(&inside, "a: 1\n").unwrap();
        std::fs::write(&secret, "a: 2\n").unwrap();

        // Symlinks: one staying inside the repo, one escaping to a sibling directory, and a symlinked repo path
        let link_ok = repo.join("ok-link.yaml");
        let link_escape = repo.join("escape-link.yaml");
        let repo_alias = base.path().join("repo-alias");
        crate::files::link(&inside, &link_ok).unwrap();
        crate::files::link(&secret, &link_escape).unwrap();
        crate::files::link(&repo, &repo_alias).unwrap();

        let inside_canon = crate::files::canonicalize(&inside).unwrap();
        assert_eq!(repo_config_file(&repo, "configs/base.yaml").unwrap(), inside_canon);
        assert_eq!(repo_config_file(&repo, "configs/../configs/base.yaml").unwrap(), inside_canon);
        assert_eq!(repo_config_file(&repo, &inside.display().to_string()).unwrap(), inside_canon);
        assert_eq!(repo_config_file(&repo, "ok-link.yaml").unwrap(), inside_canon);
        // Uncanonicalized repo path and absolute path via alias still resolve cleanly
        assert_eq!(repo_config_file(&repo_alias, &repo_alias.join("configs/base.yaml").display().to_string()).unwrap(), inside_canon);

        // Escapes: sibling prefix, relative traversal, absolute path outside, symlink escape
        for bad in [
            secret.display().to_string(),
            "../repo-evil/secret.yaml".to_string(),
            "escape-link.yaml".to_string(),
            if cfg!(windows) { r"C:\Windows\win.ini" } else { "/etc/hosts" }.to_string(),
        ] {
            let err = repo_config_file(&repo, &bad).unwrap_err().to_string();
            assert!(err.contains("outside the repository"), "{bad}: {err}");
        }

        // Directories and missing files are refused
        for dir in ["configs", ".", ""] {
            let err = repo_config_file(&repo, dir).unwrap_err().to_string();
            assert!(err.contains("not a regular file"), "{dir:?}: {err}");
        }
        let err = repo_config_file(&repo, "configs/missing.yaml").unwrap_err().to_string();
        assert!(err.contains("no such config file"), "{err}");
    }
}
