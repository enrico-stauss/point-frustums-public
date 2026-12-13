//! The server and the project: system state, manifest reload, refs, config files and tree, storage, datasets, legacy import

use super::*;

pub(super) async fn storage(State(app): S) -> ApiResult<Json<Value>> {
    let app2 = app.clone();
    Ok(Json(blocking(move || app2.storage()).await?))
}

/// The dataset descriptors (summaries; changed files are read again)
pub(super) async fn datasets(State(app): S) -> ApiResult<Json<Value>> {
    Ok(Json(blocking(move || app.datasets_list()).await?))
}

/// One dataset: its newest descriptor, the history of its snapshots
pub(super) async fn dataset(State(app): S, UrlPath((family, version)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let id = format!("{family}/{version}");
    blocking(move || app.dataset(&id)).await?.map(Json).ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such dataset".into()))
}

#[derive(Deserialize)]
pub(super) struct RefreshQuery {
    full: Option<u8>,
}

/// Run `[datasets].describe` (job `datasets.describe`) → {job}
pub(super) async fn datasets_refresh(State(app): S, Query(q): Query<RefreshQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({"job": app.refresh_datasets(q.full.unwrap_or(0) != 0)?})))
}

pub(super) async fn restore_run(State(app): S, UrlPath(run): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.restore_run(&run).await?))
}

#[derive(Deserialize, Default)]
pub(super) struct ImportBody {
    runs: Option<Vec<String>>,
    if_changed: Option<bool>,
}

pub(super) async fn import(State(app): S, body: Option<Json<ImportBody>>) -> ApiResult<Json<Value>> {
    let body = body.map(|b| b.0).unwrap_or_default();
    let app2 = app.clone();
    tokio::spawn(async move {
        if let Err(e) = app2.import(body.runs, body.if_changed.unwrap_or(false)).await {
            tracing::error!("import: {e:#}");
        }
    });
    Ok(Json(json!({"started": true})))
}

pub(super) async fn system(State(app): S) -> ApiResult<Json<Value>> {
    let external = app.external_processes();
    let queue: Vec<String> = app.db().with_status(Status::Queued)?.into_iter().map(|e| e.name).collect();
    let active: Vec<String> = app.db().list(true)?.into_iter().filter(|e| e.status.active()).map(|e| e.name).collect();
    Ok(Json(json!({
        "external_processes": external,
        "legacy_running": app.running_legacy_runs(),
        "blocked_by_external": app.settings.block_on_external && !external.is_empty() && active.is_empty(),
        "block_on_external": app.settings.block_on_external,
        "queue": queue,
        "active": active,
        "queue_hold": app.queue_hold()?,
        // The queue head waits for a job that writes what it reads (locks)
        "queue_waiting": app.queue_waiting().map(|(name, reason)| json!({"experiment": name, "reason": reason})),
        // Interrupted trainings (resumable) with their newest checkpoint
        "interrupted": app.db().with_status(Status::Interrupted)?.into_iter().filter(|e| !e.archived).map(|e| {
            let ckpt = e.run_dir.as_deref().and_then(|d| crate::app::newest_checkpoint(Path::new(d)));
            json!({"name": e.name, "ended": e.ended, "checkpoint": ckpt.as_ref().map(|c| c.0.display().to_string()), "checkpoint_time": ckpt.map(|c| c.1)})
        }).collect::<Vec<_>>(),
        "disk_free": procs::disk_free_bytes(&app.settings.experiments),
        "repo": app.settings.repo,
        "version": env!("CARGO_PKG_VERSION"),
        "project": project(&app),
    })))
}

/// What the UI and clients need to know about the project (from the manifest, so that they hard-code none of it)
fn project(app: &App) -> Value {
    let m = app.manifest();
    let repo = &app.settings.repo;
    let rel = |p: &Path| p.strip_prefix(repo).unwrap_or(p).display().to_string();
    let name = m.project.name.clone().unwrap_or_else(|| repo.file_name().map(|n| n.to_string_lossy().into()).unwrap_or_default());
    json!({
        "name": name,
        "manifest": repo.join(crate::manifest::FILE).exists().then_some(crate::manifest::FILE),
        "python": rel(&app.settings.python),
        "state": rel(&app.settings.state),
        "experiments": rel(&app.settings.experiments),
        "train": m.train,
        "worktree": m.worktree,
        "build": m.build,
        "external": m.external,
        "env": m.env,
        "summary": m.summary,
        "jobs": m.jobs,
        "slots": m.slots(),
        "datasets": m.datasets,
    })
}

/// Read expmgr.toml again (an invalid one is refused and the current one stays)
pub(super) async fn reload(State(app): S) -> ApiResult<Json<Value>> {
    let mut v = app.reload_manifest().map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    v["project"] = project(&app);
    Ok(Json(v))
}

pub(super) async fn refs(State(app): S) -> ApiResult<Json<Value>> {
    Ok(Json(serde_json::to_value(git::refs(&app.settings.repo, 200).await?).unwrap()))
}

/// YAML files that can serve as overlays for new experiments (in the manifest's `train.overlay_dirs`)
pub(super) async fn config_files(State(app): S) -> ApiResult<Json<Value>> {
    let repo = &app.settings.repo;
    let mut files = vec![];
    let mut dirs = app.manifest().overlay_dirs(repo);
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "yaml" || x == "yml") {
                if let Ok(rel) = p.strip_prefix(repo) {
                    files.push(rel.display().to_string());
                }
            }
        }
    }
    files.sort();
    Ok(Json(json!(files)))
}

#[derive(Deserialize)]
pub(super) struct TreeBody {
    /// The config text (e.g. unsaved edits); default: the config of `id`
    text: Option<String>,
    id: Option<String>,
    /// The id of the experiment to compare with
    against: Option<String>,
}

/// The config as a foldable tree, compared with another experiment's config (see configtree.rs)
pub(super) async fn config_tree(State(app): S, Json(b): Json<TreeBody>) -> ApiResult<Json<Value>> {
    let text = match (&b.text, &b.id) {
        (Some(t), _) => t.clone(),
        (None, Some(id)) => app.read_config(id)?,
        _ => return Err(ApiError(StatusCode::BAD_REQUEST, "give text or id".into())),
    };
    let this = crate::configtree::parse(&text)?;
    let other = match b.against.as_deref().filter(|a| !a.is_empty()) {
        Some(a) => Some(crate::configtree::parse(&app.read_config(a)?).map_err(|e| anyhow::anyhow!("{a}: {e:#}"))?),
        None => None,
    };
    let tree = crate::configtree::tree(&this, other.as_ref());
    Ok(Json(json!({"tree": tree, "against": b.against})))
}
