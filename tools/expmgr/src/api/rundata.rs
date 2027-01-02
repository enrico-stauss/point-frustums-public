//! A run's logged data: tags, scalars, comparisons, events, point clouds, images, checkpoints

use super::*;
use crate::elapsed::Clock;

/// The metrics store of an experiment, None if it has none yet
pub(super) fn store_if_any(app: &App, name: &str) -> anyhow::Result<Option<rusqlite::Connection>> {
    let e = app.get(name)?;
    e.metrics_db.as_deref().map(Path::new).filter(|p| p.exists()).map(metrics::open_known).transpose()
}

pub(super) fn store(app: &App, name: &str) -> anyhow::Result<rusqlite::Connection> {
    store_if_any(app, name)?.ok_or_else(|| anyhow::anyhow!("no metrics yet"))
}

pub(super) async fn tags(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let tags = move || {
        // A training that has just started has logged none yet: Compare asks for those as well
        let conn = store_if_any(&app, &format!("{g}/{n}"))?;
        Ok(serde_json::to_value(conn.map(|c| metrics::tags(&c)).transpose()?.unwrap_or_default())?)
    };
    Ok(Json(blocking(tags).await?))
}

#[derive(Deserialize)]
pub(super) struct ScalarsQuery {
    tags: String,
    max_points: Option<usize>,
}

/// More tags than any page draws at once
const MAX_TAGS: usize = 512;

/// The points of each tag, at most `max_points`, as `shape` makes them
fn series_json<T: serde::Serialize>(
    conn: &rusqlite::Connection,
    tags: &str,
    max_points: usize,
    shape: impl Fn(metrics::Series) -> T,
) -> anyhow::Result<Value> {
    let tags: Vec<&str> = tags.split(',').filter(|t| !t.is_empty()).collect();
    // Refused, not cut: a missing series reads as a metric the run never logged
    anyhow::ensure!(tags.len() <= MAX_TAGS, "{} tags in one request, at most {MAX_TAGS}: ask for them in parts", tags.len());
    let mut out = serde_json::Map::new();
    for tag in tags {
        let s = metrics::downsample(&metrics::scalars(conn, tag)?, max_points);
        out.insert(tag.to_string(), json!(shape(s)));
    }
    Ok(Value::Object(out))
}

pub(super) async fn scalars(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<ScalarsQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(blocking(move || series_json(&store(&app, &format!("{g}/{n}"))?, &q.tags, q.max_points.unwrap_or(1500), |s| s)).await?))
}

#[derive(Deserialize)]
pub(super) struct CompareQuery {
    names: String,
    tags: String,
    max_points: Option<usize>,
    /// Also how long the run had trained at each point (it reads the times of the whole run)
    #[serde(default)]
    time: bool,
}

pub(super) async fn compare(State(app): S, Query(q): Query<CompareQuery>) -> ApiResult<Json<Value>> {
    let out = blocking(move || {
        let mut out = serde_json::Map::new();
        for name in q.names.split(',').filter(|n| !n.is_empty()).take(16) {
            let Ok(conn) = store(&app, name) else { continue };
            let e = app.get(name)?;
            let progress = app.progress(&e, None);
            // Without its times, a run is still drawn by its steps, and so are the others
            let clock = if q.time {
                Clock::of(&conn).inspect_err(|e| tracing::warn!("{name}: no training time: {e:#}")).unwrap_or_default()
            } else {
                Clock::default()
            };
            out.insert(
                name.to_string(),
                json!({
                    "steps_per_epoch": progress.as_ref().and_then(|p| p.steps_per_epoch),
                    // Known once it trains: a run that starts up has no schedule yet
                    "without_epochs": progress.is_some_and(|p| p.step.is_some() && p.steps_per_epoch.is_none()),
                    "time_from": clock.from,
                    "series": series_json(&conn, &q.tags, q.max_points.unwrap_or(800), |s| clock.stamp(s))?,
                }),
            );
        }
        Ok(Value::Object(out))
    });
    Ok(Json(out.await?))
}

#[derive(Deserialize)]
pub(super) struct EnvironmentsQuery {
    names: String,
}

/// The environments of runs, each with what it differs in from the first recorded one; null: not recorded
pub(super) async fn environments(State(app): S, Query(q): Query<EnvironmentsQuery>) -> ApiResult<Json<Value>> {
    let out = blocking(move || {
        let mut runs = vec![];
        for name in q.names.split(',').filter(|n| !n.is_empty()).take(16) {
            // One that was deleted meanwhile does not keep the others from being compared
            let Ok(e) = app.get(name) else { continue };
            runs.push((name, environment::of(&e)));
        }
        let first = runs.iter().find_map(|(name, env)| Some((*name, env.as_ref()?)));
        let view = |name: &str, env: &environment::Environment| {
            environment::view(env, first.filter(|(f, _)| *f != name).map(|(f, env)| (f, Some(env))))
        };
        let views = runs.iter().map(|(name, env)| (name.to_string(), env.as_ref().map_or(Value::Null, |env| view(name, env))));
        Ok(Value::Object(views.collect()))
    });
    Ok(Json(out.await?))
}

pub(super) async fn events(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let events = blocking(move || metrics::events(&store(&app, &format!("{g}/{n}"))?)).await?;
    Ok(Json(events.into_iter().map(|e| json!({"wall_time": e.wall_time, "kind": e.kind, "step": e.step, "data": e.data})).collect()))
}

pub(super) async fn pointclouds(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let list = blocking(move || {
        let Some(conn) = store_if_any(&app, &format!("{g}/{n}"))? else { return Ok(json!([])) };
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
        let Some(conn) = store_if_any(&app, &format!("{g}/{n}"))? else { return Ok(json!([])) };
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

pub(super) async fn pointcloud_delete(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>, by: Actor) -> ApiResult<Json<Value>> {
    by.may("delete its point cloud", [&app.get(&format!("{g}/{n}"))?])?;
    let deleted = blocking(move || metrics::delete_pointclouds(&store(&app, &format!("{g}/{n}"))?, Some(id), None)).await?;
    Ok(Json(json!({"deleted": deleted})))
}

pub(super) async fn pointclouds_delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, Query(q): Query<PointcloudsDelete>) -> ApiResult<Json<Value>> {
    by.may("delete its point clouds", [&app.get(&format!("{g}/{n}"))?])?;
    let deleted = blocking(move || metrics::delete_pointclouds(&store(&app, &format!("{g}/{n}"))?, None, Some(&q.tag))).await?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tag_of_a_request_is_answered_or_it_is_refused() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE tags (id INTEGER, name TEXT); CREATE TABLE scalars (tag_id INTEGER, step INTEGER, wall_time REAL, value REAL)").unwrap();
        let ask = |n: usize| {
            let tags: Vec<String> = (0..n).map(|i| format!("M/{i}")).collect();
            series_json(&conn, &tags.join(","), 0, |s| s)
        };
        assert_eq!(ask(130).unwrap().as_object().unwrap().len(), 130, "two sets of 6 metrics for 10 classes, and more");
        assert!(ask(MAX_TAGS + 1).unwrap_err().to_string().contains("in parts"));
    }
}
