//! A run's logged data: tags, scalars, comparisons, events, point clouds, images, checkpoints

use super::*;

fn store(app: &App, name: &str) -> anyhow::Result<rusqlite::Connection> {
    let e = app.get(name)?;
    let path = e.metrics_db.ok_or_else(|| anyhow::anyhow!("no metrics store"))?;
    if !Path::new(&path).exists() {
        anyhow::bail!("no metrics yet");
    }
    metrics::open(Path::new(&path))
}

pub(super) async fn tags(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(serde_json::to_value(metrics::tags(&conn)?).unwrap()))
}

#[derive(Deserialize)]
pub(super) struct ScalarsQuery {
    tags: String,
    max_points: Option<usize>,
}

fn series_json(conn: &rusqlite::Connection, tags: &str, max_points: usize) -> anyhow::Result<Value> {
    let mut out = serde_json::Map::new();
    for tag in tags.split(',').filter(|t| !t.is_empty()).take(64) {
        let s = metrics::downsample(&metrics::scalars(conn, tag)?, max_points);
        out.insert(tag.to_string(), json!(s));
    }
    Ok(Value::Object(out))
}

pub(super) async fn scalars(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<ScalarsQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(series_json(&conn, &q.tags, q.max_points.unwrap_or(1500))?))
}

#[derive(Deserialize)]
pub(super) struct CompareQuery {
    names: String,
    tags: String,
    max_points: Option<usize>,
}

pub(super) async fn compare(State(app): S, Query(q): Query<CompareQuery>) -> ApiResult<Json<Value>> {
    let mut out = serde_json::Map::new();
    for name in q.names.split(',').filter(|n| !n.is_empty()).take(16) {
        let Ok(conn) = store(&app, name) else { continue };
        let e = app.get(name)?;
        let progress = app.progress(&e, None);
        out.insert(
            name.to_string(),
            json!({
                "steps_per_epoch": progress.and_then(|p| p.steps_per_epoch),
                "series": series_json(&conn, &q.tags, q.max_points.unwrap_or(800))?,
            }),
        );
    }
    Ok(Json(Value::Object(out)))
}

pub(super) async fn events(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    let events: Vec<Value> = metrics::events(&conn)?
        .into_iter()
        .map(|e| json!({"wall_time": e.wall_time, "kind": e.kind, "step": e.step, "data": e.data}))
        .collect();
    Ok(Json(Value::Array(events)))
}

pub(super) async fn pointclouds(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let Ok(conn) = store(&app, &name) else { return Ok(Json(json!([]))) };
    Ok(Json(serde_json::to_value(metrics::pointclouds(&conn)?).unwrap()))
}

/// The zlib compressed records, served as `Content-Encoding: deflate` (the browser inflates them natively)
pub(super) async fn pointcloud_points(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    let data = metrics::pointcloud_points(&conn, id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such frame".into()))?;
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

pub(super) async fn pointcloud_boxes(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(metrics::pointcloud_boxes(&conn, id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such frame".into()))?))
}

pub(super) async fn images(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let Ok(conn) = store(&app, &name) else { return Ok(Json(json!([]))) };
    Ok(Json(serde_json::to_value(metrics::images(&conn)?).unwrap()))
}

pub(super) async fn image(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    let (mime, data) = metrics::image(&conn, id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such image".into()))?;
    Ok(([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "private, max-age=86400".to_string())], data).into_response())
}

#[derive(Deserialize)]
pub(super) struct PointcloudsDelete {
    tag: String,
}

/// The metrics store of an experiment, writable
fn metrics_rw(app: &App, g: &str, n: &str) -> anyhow::Result<rusqlite::Connection> {
    let e = app.get(&format!("{g}/{n}"))?;
    metrics::open(Path::new(e.metrics_db.as_deref().ok_or_else(|| anyhow::anyhow!("no metrics store"))?))
}

pub(super) async fn pointcloud_delete(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Json<Value>> {
    let conn = metrics_rw(&app, &g, &n)?;
    Ok(Json(json!({"deleted": metrics::delete_pointclouds(&conn, Some(id), None)?})))
}

pub(super) async fn pointclouds_delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<PointcloudsDelete>) -> ApiResult<Json<Value>> {
    let conn = metrics_rw(&app, &g, &n)?;
    Ok(Json(json!({"deleted": metrics::delete_pointclouds(&conn, None, Some(&q.tag))?})))
}

pub(super) async fn checkpoints(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    let Some(run) = e.run_dir.as_deref() else { return Ok(Json(json!([]))) };
    let mut out = vec![];
    let mut stack = vec![PathBuf::from(run)];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|x| x == "ckpt") {
                let meta = entry.metadata().ok();
                out.push(json!({
                    "path": path.strip_prefix(run).unwrap_or(&path),
                    "bytes": meta.as_ref().map(|m| m.len()),
                    "modified": meta.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs_f64()),
                }));
            }
        }
    }
    Ok(Json(Value::Array(out)))
}
