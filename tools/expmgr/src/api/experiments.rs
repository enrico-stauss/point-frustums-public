//! Experiments: list, create, show, change, delete; config, view settings, validate, start, stop, resume, rebase, diff, log

use super::*;

/// Key metrics of a run (the manifest's `[[summary]]`): the last and the best value of each; null without a store, an
/// error if its store cannot be read
pub(super) fn summary(defs: &[crate::manifest::Summary], e: &Experiment) -> anyhow::Result<Value> {
    let Some(path) = e.metrics_db.as_deref().map(Path::new).filter(|p| p.exists()) else { return Ok(Value::Null) };
    let conn = metrics::open_known(path)?;
    let mut out = serde_json::Map::new();
    for def in defs {
        if let Ok(series) = metrics::scalars(&conn, &def.tag) {
            let values: Vec<f64> = series.iter().filter_map(|p| p.2).collect();
            if let Some(last) = values.last() {
                let best = match def.better {
                    crate::manifest::Better::Min => values.iter().cloned().fold(f64::INFINITY, f64::min),
                    crate::manifest::Better::Max => values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                };
                out.insert(def.key.clone(), json!({"last": last, "best": best, "n": values.len()}));
            }
        }
    }
    Ok(Value::Object(out))
}

fn experiment_json(app: &App, e: &Experiment, legacy_running: &HashSet<String>, with_summary: bool) -> Value {
    let alive = app.alive(e, legacy_running);
    let mut v = serde_json::to_value(e).unwrap_or(Value::Null);
    v["progress"] = app.progress(e, alive).map_or(Value::Null, |p| serde_json::to_value(p).unwrap());
    v["alive"] = json!(alive);
    // Where its next training runs (`executor`: where it runs or ran)
    v["placement"] = json!(crate::app::placement_of(e));
    // A host that does not answer: the training may run on, unseen since then
    v["unreachable_since"] = json!(app.unreachable_since(&e.name));
    // The process as its executor names it (local: `pid 4242`)
    v["process"] = json!(app.run_of(e).ok().flatten().map(|(x, h)| x.describe(&h)));
    v["busy"] = json!(app.is_busy(&e.name));
    v["behind"] = app.base_behind(e).unwrap_or(Value::Null);
    if with_summary {
        let summary = summary(&app.manifest().summary, e);
        // Why its progress and metrics are missing, e.g. a store of a newer expmgr
        v["metrics_error"] = json!(summary.as_ref().err().map(|err| format!("{err:#}")));
        v["summary"] = summary.unwrap_or(Value::Null);
    }
    v
}

#[derive(Deserialize)]
pub(super) struct ListQuery {
    archived: Option<u8>,
}

pub(super) async fn list(State(app): S, Query(q): Query<ListQuery>) -> ApiResult<Json<Value>> {
    let app2 = app.clone();
    let out = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let experiments = app2.db().list(q.archived == Some(1))?;
        let legacy = app2.running_legacy_runs();
        Ok(Value::Array(experiments.iter().map(|e| experiment_json(&app2, e, &legacy, true)).collect()))
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(Json(out))
}

pub(super) async fn create(State(app): S, Json(req): Json<CreateRequest>) -> ApiResult<Json<Value>> {
    let name = req.name.clone();
    let job = app.create(req)?;
    Ok(Json(json!({"name": name, "job": job})))
}

/// One experiment with its jobs and run record; off the async threads (git, `ps`, a directory walk, SQLite). Its
/// checkpoints are the cached listing (never waited on longer than a short timeout: see `App::listing`)
pub(super) async fn show(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let app2 = app.clone();
    let (mut v, e) = blocking(move || show_blocking(&app2, &name)).await?;
    // Resume needs a checkpoint; without one, Restart is the way to run it again
    let (newest, listing) = app.newest_listed(&e).await;
    v["resumable"] = json!(newest.is_some());
    v["checkpoints_listed_at"] = json!(listing.listed_at);
    v["checkpoints_error"] = json!(listing.error);
    Ok(Json(v))
}

fn show_blocking(app: &Arc<App>, name: &str) -> anyhow::Result<(Value, Experiment)> {
    let e = app.get(name)?;
    let legacy = app.running_legacy_runs();
    let mut v = experiment_json(app, &e, &legacy, true);
    let jobs = app.db().jobs(Some(name), 10)?; // the DB lock is released before jobs_json
    v["jobs"] = jobs_json(app, jobs);
    if e.metrics_db.as_deref().is_some_and(|p| Path::new(p).exists()) {
        let mut meta = crate::app::run_record(&e);
        v["datasets"] = app.run_datasets(meta.get("datasets"))?;
        meta.remove("config");
        meta.remove("hparams");
        v["meta"] = serde_json::to_value(meta).unwrap();
    }
    Ok((v, e))
}

#[derive(Deserialize)]
pub(super) struct PatchBody {
    /// Move an imported run to another group (returns the new id)
    group: Option<String>,
    description: Option<String>,
    archived: Option<bool>,
    options: Option<Value>,
}

/// A PATCH of `options` changes only the keys it names (a `null` removes one), so a client that knows only some
/// options (the UI's launcher fields) keeps the others, such as a pending `resume_from`
fn merge_options(current: &Value, patch: &Value) -> Value {
    let mut merged = current.as_object().cloned().unwrap_or_default();
    for (key, value) in patch.as_object().into_iter().flatten() {
        if value.is_null() {
            merged.remove(key);
        } else {
            merged.insert(key.clone(), value.clone());
        }
    }
    Value::Object(merged)
}

pub(super) async fn patch(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(body): Json<PatchBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    let mut set: Vec<(&str, rusqlite::types::Value)> = vec![];
    if let Some(d) = body.description {
        set.push(("description", d.into()));
    }
    if let Some(a) = body.archived {
        set.push(("archived", (a as i64).into()));
    }
    if let Some(o) = body.options {
        if !o.is_object() {
            return Err(ApiError(StatusCode::BAD_REQUEST, "options must be an object".into()));
        }
        if e.status.active() {
            return Err(ApiError(StatusCode::BAD_REQUEST, "options cannot change while running".into()));
        }
        crate::app::check_client_options(&o).map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
        let merged = merge_options(&e.options, &o);
        crate::app::check_policies(&merged).map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
        set.push(("options", merged.to_string().into()));
    }
    app.db().update(&name, &set)?;
    let mut id = name.clone();
    if let Some(group) = body.group {
        id = app.db().regroup_imported(&name, &group)?;
    }
    Ok(Json(json!({"ok": true, "id": id})))
}

#[derive(Deserialize)]
pub(super) struct DeleteQuery {
    run: Option<u8>,
}

pub(super) async fn delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<DeleteQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.delete(&name, q.run == Some(1)).await?;
    Ok(Json(json!({"ok": true})))
}

pub(super) async fn get_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let text = app.read_config(&name)?;
    Ok(([(header::CONTENT_TYPE, "text/yaml; charset=utf-8")], text).into_response())
}

pub(super) async fn put_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, body: String) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let status = app.write_config(&name, &body)?;
    Ok(Json(json!({"ok": true, "status": status.as_str()})))
}

/// The view settings of the web UI for an experiment ({} before any were saved)
pub(super) async fn get_view(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.get(&name)?;
    Ok(Json(app.db().view_settings(&name)?.unwrap_or_else(|| json!({}))))
}

/// Settings are small (a few run names and toggles); the limit keeps a broken client from filling the database
const VIEW_SETTINGS_MAX: usize = 64 * 1024;

pub(super) async fn put_view(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(body): Json<Value>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    if !body.is_object() {
        return Err(ApiError(StatusCode::BAD_REQUEST, "view settings must be an object".into()));
    }
    if body.to_string().len() > VIEW_SETTINGS_MAX {
        return Err(ApiError(StatusCode::PAYLOAD_TOO_LARGE, format!("view settings larger than {VIEW_SETTINGS_MAX} bytes")));
    }
    app.get(&name)?;
    app.db().set_view_settings(&name, &body)?;
    Ok(Json(json!({"ok": true})))
}

pub(super) async fn validate(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"job": app.validate_job(&name, false)?})))
}

#[derive(Deserialize)]
pub(super) struct StartQuery {
    validate: Option<u8>,
    /// Start even while a training outside of expmgr runs (sets the experiment's `ignore_external` option)
    ignore_external: Option<u8>,
    /// Where it runs: a host's alias, `local` or `any-remote` (stored with the experiment; omitted: as placed before)
    on: Option<String>,
}

/// Start = validate the config, then queue (`?validate=0` queues directly)
pub(super) async fn start(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<StartQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    // Placed only when the start would go ahead, and placed back when it is refused after all (a race)
    let placed_from = match &q.on {
        Some(on) => {
            app.start_refused(&name, q.validate != Some(0))?;
            Some(app.place(&name, on)?)
        }
        None => None,
    };
    let started = start_placed(&app, &name, &q);
    if let (Err(_), Some(before)) = (&started, placed_from) {
        app.unplace(&name, before)?;
    }
    started
}

#[derive(Deserialize)]
pub(super) struct PlaceBody {
    on: String,
}

/// Change where a draft or a queued experiment runs (`local`, a host's alias or `any-remote`); a queued one keeps its
/// place in the queue
pub(super) async fn place(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<PlaceBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.place(&name, &b.on)?;
    Ok(Json(json!({"ok": true, "placement": b.on})))
}

fn start_placed(app: &std::sync::Arc<crate::app::App>, name: &str, q: &StartQuery) -> ApiResult<Json<Value>> {
    let name = name.to_string();
    if let Some(flag) = q.ignore_external {
        let e = app.get(&name)?;
        // Checked before the option is written: a refused start changes nothing
        if e.kind != "managed" || !e.status.editable() || e.status == crate::db::Status::Queued {
            return Err(anyhow::anyhow!("{name} cannot be started in status {}", e.status.as_str()).into());
        }
        let mut options = if e.options.is_object() { e.options.clone() } else { json!({}) };
        options["ignore_external"] = json!(flag == 1);
        app.db().update(&name, &[("options", options.to_string().into())])?;
    }
    if q.validate == Some(0) {
        app.enqueue_now(&name)?;
        return Ok(Json(json!({"queued": true})));
    }
    Ok(Json(json!({"job": app.validate_job(&name, true)?})))
}

#[derive(Deserialize)]
pub(super) struct ResumeQuery {
    /// Resume on this executor (`local`) from a pulled checkpoint
    on: Option<String>,
}

pub(super) async fn resume(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<ResumeQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"checkpoint": app.resume(&name, q.on.as_deref()).await?})))
}

pub(super) async fn restart(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"old_run": app.restart(&name)?})))
}

pub(super) async fn stop(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"result": app.stop(&name)?})))
}

#[derive(Deserialize, Default)]
pub(super) struct RebaseBody {
    /// The ref to move the base to (default: main)
    pub(super) onto: Option<String>,
}

pub(super) async fn rebase(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, body: Option<Json<RebaseBody>>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let onto = body.map(|b| b.0).unwrap_or_default().onto;
    Ok(Json(json!({"job": app.rebase_job(&name, onto.as_deref())?})))
}

pub(super) async fn diff(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    if e.kind != "managed" {
        return Ok(Json(json!({"code": null, "config": null})));
    }
    let worktree = PathBuf::from(e.worktree.as_deref().unwrap_or_default());
    let code = match &e.base_commit {
        Some(base) if worktree.exists() => git::diff_against(&worktree, base).await.unwrap_or_else(|e| format!("{e:#}")),
        _ => String::new(),
    };
    let config = app.read_config(&name).unwrap_or_default();
    let parent_config = match &e.parent {
        Some(p) => app.read_config(p).ok(),
        None => None,
    };
    let config_diff = parent_config.map(|pc| {
        similar::TextDiff::from_lines(&pc, &config)
            .unified_diff()
            .context_radius(3)
            .header(&format!("{} (parent)", e.parent.as_deref().unwrap_or("")), &name)
            .to_string()
    });
    Ok(Json(json!({"code": code, "config": config_diff, "base_commit": e.base_commit, "parent": e.parent})))
}

#[derive(Deserialize)]
pub(super) struct LogQuery {
    bytes: Option<u64>,
}

/// The tail of the run's console log, with progress bar redraws (\r) collapsed to their last state
pub(super) async fn log(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<LogQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    use std::io::{Read, Seek, SeekFrom};
    let e = app.get(&name)?;
    let path = crate::app::run_log(Path::new(e.run_dir.as_deref().unwrap_or_default()));
    let want = q.bytes.unwrap_or(60_000).min(2_000_000);
    let Ok(mut file) = std::fs::File::open(&path) else { return Ok(Json(json!({"text": "", "size": 0}))) };
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    file.seek(SeekFrom::Start(size.saturating_sub(want))).map_err(anyhow::Error::from)?;
    let mut buf = vec![];
    file.read_to_end(&mut buf).map_err(anyhow::Error::from)?;
    let text = String::from_utf8_lossy(&buf);
    let text: Vec<&str> = text.split('\n').map(|line| line.rsplit('\r').find(|s| !s.is_empty()).unwrap_or("")).collect();
    Ok(Json(json!({"text": text.join("\n"), "size": size, "path": path})))
}

#[derive(Deserialize)]
pub(super) struct FromQuery {
    source: Option<String>,
    file: Option<String>,
}

pub(super) async fn config_from(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<FromQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let text = app.config_from(&name, q.source.as_deref(), q.file.as_deref()).await?;
    Ok(Json(json!({"text": text})))
}

pub(super) async fn config_docs(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(app.config_docs(&name).await?))
}

#[cfg(test)]
mod tests {
    #[test]
    fn options_patch_keeps_the_other_keys() {
        use super::merge_options;
        use serde_json::json;
        let current = json!({"resume_from": "lightning_logs/version_0/checkpoints/last.ckpt", "EXPMGR_MAX_POINTS": "60000"});
        // The UI sends only its launcher fields; an empty field is null and removes its option
        let patch = json!({"EXPMGR_VAL_SAMPLES": "0,500", "EXPMGR_MAX_POINTS": null, "ignore_external": null});
        assert_eq!(
            merge_options(&current, &patch),
            json!({"resume_from": "lightning_logs/version_0/checkpoints/last.ckpt", "EXPMGR_VAL_SAMPLES": "0,500"})
        );
        assert_eq!(merge_options(&json!({}), &json!({"ignore_external": true})), json!({"ignore_external": true}));
    }
}
