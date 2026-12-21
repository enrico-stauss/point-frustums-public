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
    Ok(Json(blocking(move || Ok(serde_json::to_value(metrics::tags(&store(&app, &format!("{g}/{n}"))?)?)?)).await?))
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
    Ok(Json(blocking(move || series_json(&store(&app, &format!("{g}/{n}"))?, &q.tags, q.max_points.unwrap_or(1500))).await?))
}

#[derive(Deserialize)]
pub(super) struct CompareQuery {
    names: String,
    tags: String,
    max_points: Option<usize>,
}

pub(super) async fn compare(State(app): S, Query(q): Query<CompareQuery>) -> ApiResult<Json<Value>> {
    let out = blocking(move || {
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
        Ok(Value::Object(out))
    });
    Ok(Json(out.await?))
}

pub(super) async fn events(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let events = blocking(move || metrics::events(&store(&app, &format!("{g}/{n}"))?)).await?;
    Ok(Json(events.into_iter().map(|e| json!({"wall_time": e.wall_time, "kind": e.kind, "step": e.step, "data": e.data})).collect()))
}

pub(super) async fn pointclouds(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let list = blocking(move || {
        let name = format!("{g}/{n}");
        app.get(&name)?; // an unknown experiment is a 404; one without a store yet has none
        let Ok(conn) = store(&app, &name) else { return Ok(json!([])) };
        Ok(serde_json::to_value(metrics::pointclouds(&conn)?)?)
    });
    Ok(Json(list.await?))
}

/// The zlib compressed records, served as `Content-Encoding: deflate` (the browser inflates them natively)
pub(super) async fn pointcloud_points(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let data = blocking(move || metrics::pointcloud_points(&store(&app, &format!("{g}/{n}"))?, id)).await?;
    let data = data.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such frame".into()))?;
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
    let boxes = blocking(move || metrics::pointcloud_boxes(&store(&app, &format!("{g}/{n}"))?, id)).await?;
    Ok(Json(boxes.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such frame".into()))?))
}

pub(super) async fn images(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let list = blocking(move || {
        let name = format!("{g}/{n}");
        app.get(&name)?; // an unknown experiment is a 404; one without a store yet has none
        let Ok(conn) = store(&app, &name) else { return Ok(json!([])) };
        Ok(serde_json::to_value(metrics::images(&conn)?)?)
    });
    Ok(Json(list.await?))
}

pub(super) async fn image(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let image = blocking(move || metrics::image(&store(&app, &format!("{g}/{n}"))?, id)).await?;
    let (mime, data) = image.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such image".into()))?;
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
    let deleted = blocking(move || metrics::delete_pointclouds(&metrics_rw(&app, &g, &n)?, Some(id), None)).await?;
    Ok(Json(json!({"deleted": deleted})))
}

pub(super) async fn pointclouds_delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<PointcloudsDelete>) -> ApiResult<Json<Value>> {
    let deleted = blocking(move || metrics::delete_pointclouds(&metrics_rw(&app, &g, &n)?, None, Some(&q.tag))).await?;
    Ok(Json(json!({"deleted": deleted})))
}

pub(super) async fn checkpoints(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    // The cached listing if the executor does not answer in time (see `App::listing`)
    let places = app.checkpoint_places(&e).await?;
    let pulling = app.pull_state(&name).map(|p| p["items"].clone()).unwrap_or_default();
    let out: Vec<Value> = places
        .into_iter()
        .map(|(c, place)| {
            let queued = pulling.as_array().is_some_and(|a| a.contains(&json!(c.rel)));
            json!({"path": c.rel, "bytes": c.bytes, "modified": c.mtime, "step": c.step, "complete": c.complete,
                   "where": place, "pulling": queued})
        })
        .collect();
    Ok(Json(Value::Array(out)))
}

#[derive(Deserialize)]
pub(super) struct PullBody {
    /// last, best, all or a checkpoint's path
    ckpt: Option<String>,
    #[serde(default)]
    tb: bool,
}

/// Queue a pull of a run's checkpoints and event files into its local run directory (a background transfer)
pub(super) async fn pull(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<PullBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let queued = app.pull(&name, b.ckpt.as_deref(), b.tb).await?;
    Ok(Json(json!({"queued": queued, "pull": app.pull_state(&name)})))
}
