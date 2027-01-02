//! The server and the project: system state, manifest reload, refs, config files and tree, storage, datasets, legacy import

use std::collections::HashMap;

use super::*;
use crate::configformat::Format;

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
    // Interrupted trainings (resumable) with their newest checkpoint
    // Listed at once, each from the cache if its executor does not answer in time (see `App::listing`)
    let stopped = app.db().with_status(Status::Interrupted)?;
    let mut lists = tokio::task::JoinSet::new();
    for (i, e) in stopped.into_iter().filter(|e| !e.archived).enumerate() {
        let app = app.clone();
        lists.spawn(async move {
            let (ckpt, listing) = app.newest_listed(&e).await;
            let entry = json!({"name": e.name, "ended": e.ended, "checkpoint": ckpt.as_ref().map(|c| c.rel.clone()),
                   "checkpoint_time": ckpt.map(|c| c.mtime), "checkpoints_listed_at": listing.listed_at,
                   "checkpoints_error": listing.error});
            (i, entry)
        });
    }
    let mut listed = vec![];
    while let Some(r) = lists.join_next().await {
        match r {
            Ok(entry) => listed.push(entry),
            Err(err) => tracing::error!("system: a checkpoint listing failed: {err}"),
        }
    }
    listed.sort_by_key(|(i, _)| *i);
    let interrupted: Vec<Value> = listed.into_iter().map(|(_, v)| v).collect();
    let queued = app.db().with_status(Status::Queued)?;
    let owners: HashMap<&String, &String> = queued.iter().filter_map(|e| Some((&e.name, e.owner.as_ref()?))).collect();
    let queue: Vec<&String> = queued.iter().map(|e| &e.name).collect();
    let active: Vec<crate::db::Experiment> = app.db().list(true)?.into_iter().filter(|e| e.status.active()).collect();
    let local_external = !app.external_on("local", &active).is_empty();
    let local_busy = active.iter().any(|e| e.executor == "local");
    let active: Vec<String> = active.into_iter().map(|e| e.name).collect();
    Ok(Json(json!({
        "external_processes": external,
        "legacy_running": app.running_legacy_runs(),
        // A training outside expmgr holds back the trainings placed here (hosts go on)
        "blocked_by_external": app.settings.block_on_external && local_external && !local_busy,
        "block_on_external": app.settings.block_on_external,
        "queue": queue,
        // Whose they are, of those with an owner
        "queue_owners": owners,
        "queue_policy": app.settings.queue_policy,
        "active": active,
        "queue_hold": app.queue_hold()?,
        // The queue head waits for a job that writes what it reads (locks)
        "queue_waiting": app.queue_waiting().map(|(name, reason)| json!({"experiment": name, "reason": reason})),
        "interrupted": interrupted,
        "disk_free": procs::disk_free_bytes(&app.settings.experiments),
        "repo": app.settings.repo,
        "version": env!("CARGO_PKG_VERSION"),
        "read_only": app.settings.read_only,
        "project": project(&app),
    })))
}

/// What the UI and clients need to know about the project (from the manifest, so that they hard-code none of it)
fn project(app: &App) -> Value {
    let m = app.manifest();
    let repo = &app.settings.repo;
    let rel = |p: &Path| crate::files::rel_slash(p, repo);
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
        "charts": m.charts,
        "metric_variant": m.metric_variant,
        "jobs": m.jobs,
        "slots": m.slots(),
        "datasets": m.datasets,
        "adapter": m.adapter,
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

/// The files that can serve as overlays for new experiments (in the manifest's `train.overlay_dirs`): those in the
/// format of the base config
pub(super) async fn config_files(State(app): S) -> ApiResult<Json<Value>> {
    let repo = &app.settings.repo;
    let base = Format::of(&app.manifest().train.base_config);
    let same = |p: &Path| Format::of(p) == base && p.extension().is_some_and(|x| x == "yml" || x == base.extension());
    let mut files: Vec<String> = crate::files::walk(app.manifest().overlay_dirs(repo), same)
        .into_iter()
        .filter(|(p, _)| p.starts_with(repo))
        .map(|(p, _)| crate::files::rel_slash(&p, repo))
        .collect();
    files.sort();
    Ok(Json(json!(files)))
}

#[derive(Deserialize)]
pub(super) struct TreeBody {
    /// Unsaved edits of the config of `id` (without an id: YAML); default: its config
    text: Option<String>,
    id: Option<String>,
    /// The id of the experiment to compare with
    against: Option<String>,
}

/// The config as a foldable tree, compared with another experiment's config (see configtree.rs). `logged`: both are the
/// effective configs that the runs logged, not their files
pub(super) async fn config_tree(State(app): S, Json(b): Json<TreeBody>) -> ApiResult<Json<Value>> {
    let out = blocking(move || {
        let against = b.against.as_deref().filter(|a| !a.is_empty());
        let (mut configs, logged) = match (&b.text, &b.id) {
            (Some(text), id) => {
                let format = id.as_deref().map(|id| app.get(id)).transpose()?.map_or(Format::Yaml, |e| app.config_format(&e));
                let mut configs = vec![("", format.parse(text))];
                configs.extend(against.map(|a| (a, app.config_file(a))));
                (configs, false)
            }
            (None, Some(id)) => app.shown_configs(&std::iter::once(id.as_str()).chain(against).collect::<Vec<_>>()),
            _ => anyhow::bail!("give text or id"),
        };
        let other = against.and_then(|_| configs.pop()).map(|(name, config)| config.map_err(|e| anyhow::anyhow!("{name}: {e:#}"))).transpose()?;
        let this = configs.remove(0).1?;
        Ok(json!({"tree": crate::configtree::tree(&this, other.as_ref()), "against": b.against, "logged": logged}))
    });
    Ok(Json(out.await?))
}

#[derive(Deserialize)]
pub(super) struct TableQuery {
    names: String,
}

/// The keys in which the configs of several experiments differ; a config that cannot be read is left out and named with
/// the reason in `errors`
pub(super) async fn config_table(State(app): S, Query(q): Query<TableQuery>) -> ApiResult<Json<Value>> {
    let out = blocking(move || {
        let (mut configs, mut errors) = (vec![], serde_json::Map::new());
        let names: Vec<&str> = q.names.split(',').filter(|n| !n.is_empty()).collect();
        let (shown, logged) = app.shown_configs(&names);
        for (name, config) in shown {
            match config {
                Ok(config) => configs.push((name.to_string(), config)),
                Err(e) => drop(errors.insert(name.into(), json!(format!("{e:#}")))),
            }
        }
        Ok(json!({"rows": crate::configtree::table(&configs), "errors": errors, "logged": logged}))
    });
    Ok(Json(out.await?))
}
