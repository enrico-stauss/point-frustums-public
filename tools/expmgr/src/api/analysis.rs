//! Analysis on checkpoints: renders and object ledgers (started as the manifest's jobs, see app/analysis.rs)

use super::*;

#[derive(Deserialize)]
pub(super) struct RenderBody {
    ckpt: String,
    #[serde(default)]
    indices: String,
    split: Option<String>,
    code: Option<String>,
}

pub(super) async fn render(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<RenderBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let job = app.render_job(&name, &b.ckpt, &b.indices, b.split.as_deref().unwrap_or("val"), b.code.as_deref()).await?;
    Ok(Json(json!({"job": job})))
}

/// What a render runs with: the code (managed: the experiment's worktree; imported: the guess from the queue
/// scripts) and the worktrees to choose from (imported runs)
pub(super) async fn render_info(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    if e.kind == "managed" {
        return Ok(Json(json!({"code": e.worktree, "worktrees": []})));
    }
    let worktrees = app.worktrees().await;
    Ok(Json(json!({"code": app.legacy_code_dir(&e), "worktrees": worktrees})))
}

fn ledger_path(app: &App, name: &str, file: &str) -> anyhow::Result<PathBuf> {
    crate::ledger::check_name(file)?;
    let e = app.get(name)?;
    let run = e.run_path()?;
    let path = crate::ledger::dir(&run).join(file);
    if !path.is_file() {
        anyhow::bail!("no ledger {file}");
    }
    Ok(path)
}

pub(super) async fn ledger_delete(State(app): S, UrlPath((g, n, file)): UrlPath<(String, String, String)>) -> ApiResult<Json<Value>> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    std::fs::remove_file(&path).map_err(anyhow::Error::from)?;
    Ok(Json(json!({"deleted": file})))
}

pub(super) async fn ledgers_of(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let e = app.get(&format!("{g}/{n}"))?;
    let Some(run) = e.run_dir else { return Ok(Json(json!([]))) };
    Ok(Json(blocking(move || Ok(Value::Array(crate::ledger::list(Path::new(&run))))).await?))
}

/// The ledgers of all experiments: [{experiment, file, bytes, meta}]
pub(super) async fn ledgers_all(State(app): S) -> ApiResult<Json<Value>> {
    let app2 = app.clone();
    Ok(Json(
        blocking(move || {
            let mut out = vec![];
            for e in app2.db().list(true)? {
                let Some(run) = e.run_dir.as_deref() else { continue };
                for mut l in crate::ledger::list(Path::new(run)) {
                    l["experiment"] = json!(e.name);
                    out.push(l);
                }
            }
            Ok(Value::Array(out))
        })
        .await?,
    ))
}

#[derive(Deserialize)]
pub(super) struct LedgerBody {
    ckpt: String,
    split: Option<String>,
    frames: Option<u32>,
    probes: Option<bool>,
    code: Option<String>,
}

pub(super) async fn ledger_create(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<LedgerBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    // The parameters given; the others take the job's defaults
    let mut params = serde_json::Map::new();
    for (k, v) in [("split", json!(b.split)), ("frames", json!(b.frames)), ("probes", json!(b.probes))] {
        if !v.is_null() {
            params.insert(k.into(), v);
        }
    }
    let job = app.ledger_job(&name, &b.ckpt, Value::Object(params), b.code.as_deref()).await?;
    Ok(Json(json!({"job": job})))
}

pub(super) async fn ledger_load(State(app): S, UrlPath((g, n, file)): UrlPath<(String, String, String)>) -> ApiResult<Json<Value>> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    Ok(Json(blocking(move || crate::ledger::load(&path)).await?))
}

pub(super) async fn ledger_frame(State(app): S, UrlPath((g, n, file, idx)): UrlPath<(String, String, String, i64)>) -> ApiResult<Json<Value>> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    Ok(Json(blocking(move || crate::ledger::frame(&path, idx)).await?))
}

pub(super) async fn ledger_points(State(app): S, UrlPath((g, n, file, idx)): UrlPath<(String, String, String, i64)>) -> ApiResult<Response> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    let data = blocking(move || crate::ledger::points(&path, idx)).await?;
    Ok((
        [
            (header::CONTENT_TYPE, "application/octet-stream"),
            (header::CONTENT_ENCODING, "deflate"),
            (header::CACHE_CONTROL, "private, max-age=86400, immutable"),
        ],
        Body::from(data),
    )
        .into_response())
}
