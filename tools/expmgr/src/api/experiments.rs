//! Experiments: list, create, show, change, delete; config, view settings, validate, start, stop, resume, rebase, diff, log

use std::collections::HashMap;

use super::*;
use crate::manifest::Summary;
use crate::summary::KeyMetrics;

/// The baseline of a group as the comparisons of its runs need it (an archived one too): its id and key metrics
struct Baseline {
    id: String,
    metrics: KeyMetrics,
}

fn baseline_of(app: &App, defs: &[Summary], group: &str) -> anyhow::Result<Option<Baseline>> {
    let Some(id) = app.db().group(group)?.and_then(|g| g.baseline) else { return Ok(None) };
    let store = app.db().get(&id)?.and_then(|e| e.metrics_db);
    // A baseline that has not started, or whose store cannot be read (its own `metrics_error` says why), has no values:
    // its runs say so instead of showing a difference
    let metrics = store.and_then(|path| KeyMetrics::read(defs, Path::new(&path)).ok().flatten()).unwrap_or_default();
    Ok(Some(Baseline { id, metrics }))
}

fn experiment_json(app: &App, e: &Experiment, legacy_running: &HashSet<String>, defs: &[Summary], baseline: Option<&Baseline>) -> Value {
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
    let baseline = baseline.filter(|b| b.id != e.name).map(|b| &b.metrics);
    let key_metrics = e.metrics_db.as_deref().map_or(Ok(None), |path| KeyMetrics::read(defs, Path::new(path)));
    // Why its progress and metrics are missing, e.g. a store of a newer expmgr
    v["metrics_error"] = json!(key_metrics.as_ref().err().map(|err| format!("{err:#}")));
    v["summary"] = key_metrics.ok().flatten().map_or(Value::Null, |m| m.json(baseline));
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
        let manifest = app2.manifest();
        let defs = &manifest.summary;
        let mut baselines = HashMap::new();
        for e in &experiments {
            if !baselines.contains_key(&e.group) {
                baselines.insert(&e.group, baseline_of(&app2, defs, &e.group)?);
            }
        }
        let json = |e: &Experiment| experiment_json(&app2, e, &legacy, defs, baselines[&e.group].as_ref());
        Ok(Value::Array(experiments.iter().map(json).collect()))
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(Json(out))
}

pub(super) async fn create(State(app): S, by: Actor, Json(mut req): Json<CreateRequest>) -> ApiResult<Json<Value>> {
    if req.fetch {
        app.fetch_code(&mut req).await?;
    }
    start_creation(&app, req, by)
}

/// Every new experiment comes through here, and belongs to who asks for it
pub(super) fn start_creation(app: &Arc<App>, mut req: CreateRequest, by: Actor) -> ApiResult<Json<Value>> {
    req.owner = by.user;
    // The commit that was fetched or submitted
    let (name, commit) = (req.name.clone(), req.base_ref.clone().filter(|_| req.brought));
    let job = app.create(req)?;
    Ok(Json(json!({"name": name, "job": job, "commit": commit})))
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
    let manifest = app.manifest();
    let baseline = baseline_of(app, &manifest.summary, &e.group)?;
    let mut v = experiment_json(app, &e, &legacy, &manifest.summary, baseline.as_ref());
    let jobs = app.db().jobs(Some(name), 10)?; // the DB lock is released before jobs_json
    v["jobs"] = jobs_json(app, jobs);
    // What its run started with (null: not started, the manifest's counts); too large for the polled list
    v["adapter"] = json!(e.adapter.as_deref().map(|text| serde_json::from_str::<Value>(text).unwrap_or_else(|_| json!(text))));
    if e.metrics_db.as_deref().is_some_and(|p| Path::new(p).exists()) {
        let mut meta = crate::app::run_record(&e);
        v["datasets"] = app.run_datasets(meta.get("datasets"))?;
        v["environment"] = environment_view(app, &e, meta.get("environment"))?;
        meta.remove("config");
        meta.remove("hparams");
        meta.remove(metrics::DIRECTIONS);
        v["meta"] = serde_json::to_value(meta).unwrap();
    }
    Ok((v, e))
}

/// The run's environment and what it differs in from the group's baseline; null if not recorded
fn environment_view(app: &App, e: &Experiment, record: Option<&Value>) -> anyhow::Result<Value> {
    let Some(env) = environment::parse(record) else { return Ok(Value::Null) };
    let group = app.db().group(&e.group)?; // the DB lock is released before `get`
    let baseline = group.and_then(|g| g.baseline).filter(|b| *b != e.name);
    let theirs = baseline.as_deref().and_then(|b| app.get(b).ok()).and_then(|b| environment::of(&b));
    Ok(environment::view(&env, baseline.as_deref().map(|b| (b, theirs.as_ref()))))
}

#[derive(Deserialize)]
pub(super) struct PatchBody {
    /// Move an imported run to another group (returns the new id)
    group: Option<String>,
    description: Option<String>,
    archived: Option<bool>,
    options: Option<Value>,
    /// Hand it over to this user ("": to nobody)
    owner: Option<String>,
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

pub(super) async fn patch(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, Json(body): Json<PatchBody>) -> ApiResult<Json<Value>> {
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
    let guarded = body.owner.is_some() || set.iter().any(|(column, _)| *column == "options");
    // No move while it is being deleted under its present id, no other owner while a guarded change goes on
    let _busy = (body.group.is_some() || body.owner.is_some()).then(|| app.mark_busy(&name)).transpose()?;
    let mut answer = json!({"ok": true});
    if let Some(owner) = body.owner {
        let owner = if owner.is_empty() { None } else { Some(crate::users::user_name(&owner)?) };
        answer["owner"] = json!(owner);
        set.push(("owner", owner.into()));
    }
    {
        let db = app.db();
        if guarded {
            by.may("change it", [&db.must_get(&name)?])?;
        }
        db.update(&name, &set)?;
    }
    let mut id = name.clone();
    if let Some(group) = body.group {
        id = app.db().regroup_imported(&name, &group)?;
    }
    answer["id"] = json!(id);
    Ok(Json(answer))
}

#[derive(Deserialize)]
pub(super) struct DeleteQuery {
    run: Option<u8>,
}

pub(super) async fn delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, Query(q): Query<DeleteQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.delete(&name, q.run == Some(1), &by).await?;
    Ok(Json(json!({"ok": true})))
}

pub(super) async fn get_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let text = app.read_config(&name)?;
    Ok(([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response())
}

pub(super) async fn put_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, body: String) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let status = app.write_config(&name, &body, &by)?;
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

pub(super) async fn resume(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, Query(q): Query<ResumeQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"checkpoint": app.resume(&name, q.on.as_deref(), &by).await?})))
}

pub(super) async fn restart(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"old_run": app.restart(&name, &by)?})))
}

pub(super) async fn stop(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"result": app.stop(&name, &by)?})))
}

#[derive(Deserialize, Default)]
pub(super) struct RebaseBody {
    /// The ref to move the base to (default: main)
    pub(super) onto: Option<String>,
}

pub(super) async fn rebase(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, body: Option<Json<RebaseBody>>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let onto = body.map(|b| b.0).unwrap_or_default().onto;
    Ok(Json(json!({"job": app.rebase_job(&name, onto.as_deref(), &by)?})))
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
    #[serde(default)]
    file: LogFile,
}

/// The logs of a run directory: a request names one of them, never a path
#[derive(Clone, Copy, Default, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum LogFile {
    /// The training's console
    #[default]
    Run,
    /// The preparation before it
    Build,
}

impl LogFile {
    fn path(self, run_dir: &Path) -> PathBuf {
        match self {
            Self::Run => crate::app::run_log(run_dir),
            Self::Build => crate::app::build_log(run_dir),
        }
    }
}

/// The tail of a log of the experiment, with progress bar redraws (\r) collapsed to their last state; which logs there
/// are (`logs`), and the one of the latest attempt (`current`): the preparation's until its training writes
pub(super) async fn log(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<LogQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    let run_dir = Path::new(e.run_dir.as_deref().unwrap_or_default());
    let written = |f: LogFile| std::fs::metadata(f.path(run_dir)).and_then(|m| m.modified()).ok();
    // Of one attempt the training writes last, and a preparation removes the earlier build.log before it starts: the
    // newer file is the latest attempt's. Both are written on this machine (a host's logs are mirrored), by one clock
    let (run, build) = (written(LogFile::Run), written(LogFile::Build));
    let current = if e.status == Status::Preparing || build > run { LogFile::Build } else { LogFile::Run };
    let logs: Vec<LogFile> = [run.map(|_| LogFile::Run), build.map(|_| LogFile::Build)].into_iter().flatten().collect();
    let mut answer = json!({"text": "", "size": 0, "status": e.status, "logs": logs, "current": current});
    let path = q.file.path(run_dir);
    let want = q.bytes.unwrap_or(60_000).min(2_000_000);
    let Ok((text, size)) = crate::files::tail(&path, want) else { return Ok(Json(answer)) };
    let text: Vec<&str> = text.split('\n').map(|line| line.rsplit('\r').find(|s| !s.is_empty()).unwrap_or("")).collect();
    answer["text"] = text.join("\n").into();
    answer["size"] = size.into();
    answer["path"] = json!(path);
    Ok(Json(answer))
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
