//! A run's artifacts and the project's custom views of them (artifacts.rs, views.rs)

use super::rundata::{store, store_if_any};
use super::*;
use crate::{artifacts, views};

#[derive(Deserialize)]
pub(super) struct ArtifactsQuery {
    /// Only these (separated by commas)
    #[serde(default)]
    media_type: String,
    limit: Option<usize>,
}

pub(super) async fn artifacts_list(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<ArtifactsQuery>) -> ApiResult<Json<Value>> {
    let list = blocking(move || match store_if_any(&app, &format!("{g}/{n}"))? {
        Some(conn) => artifacts::list(&conn, &q.media_type, q.limit.unwrap_or(usize::MAX)),
        None => Ok(json!({"types": {}, "skipped": null, "artifacts": []})),
    });
    Ok(Json(list.await?))
}

/// The bytes, as a download of no type whatever the producer calls them: a browser that is sent here must not run them in
/// the origin of the UI. An id is unique in a store, but a restarted run has a new one: nothing is cached
pub(super) async fn artifact(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let found = blocking(move || artifacts::read(&store(&app, &format!("{g}/{n}"))?, id)).await?;
    let (media_type, data) = found.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such artifact".into()))?;
    let text = |t: &str| HeaderValue::from_str(t).unwrap_or(HeaderValue::from_static(""));
    let headers = [
        (header::CONTENT_TYPE, text("application/octet-stream")),
        (header::X_CONTENT_TYPE_OPTIONS, text("nosniff")),
        (header::CONTENT_DISPOSITION, text(&format!("attachment; filename=\"artifact-{id}.bin\""))),
        (header::CACHE_CONTROL, text("no-store")),
        // The page checks it against what the view declares
        (header::HeaderName::from_static("x-expmgr-media-type"), text(&media_type)),
    ];
    Ok((headers, data).into_response())
}

pub(super) async fn artifact_delete(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>, by: Actor) -> ApiResult<Json<Value>> {
    by.may("delete its artifact", [&app.get(&format!("{g}/{n}"))?])?;
    let deleted = blocking(move || artifacts::delete(&store(&app, &format!("{g}/{n}"))?, Some(id), None)).await?;
    Ok(Json(json!({"deleted": deleted})))
}

#[derive(Deserialize)]
pub(super) struct ArtifactsDelete {
    media_type: String,
}

pub(super) async fn artifacts_delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, by: Actor, Query(q): Query<ArtifactsDelete>) -> ApiResult<Json<Value>> {
    by.may("delete its artifacts", [&app.get(&format!("{g}/{n}"))?])?;
    let deleted = blocking(move || artifacts::delete(&store(&app, &format!("{g}/{n}"))?, None, Some(&q.media_type))).await?;
    Ok(Json(json!({"deleted": deleted})))
}

pub(super) async fn views_list(State(app): S) -> ApiResult<Json<Value>> {
    Ok(Json(blocking(move || Ok(Value::Array(views::list(&app.settings.repo)))).await?))
}

pub(super) async fn view_document(State(app): S, UrlPath(id): UrlPath<String>) -> ApiResult<Response> {
    let html = blocking(move || views::document(&app.settings.repo, &id)).await.map_err(|e| ApiError(StatusCode::NOT_FOUND, e.1))?;
    let headers = [
        (header::CONTENT_TYPE, "text/html; charset=utf-8"),
        (header::CONTENT_SECURITY_POLICY, views::CSP),
        // No connection to anywhere, not even by what no CSP covers (<link rel=prerender> and preconnect, WebRTC). Of the
        // browsers only Chromium knows it
        (header::HeaderName::from_static("connection-allowlist"), "()"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::CACHE_CONTROL, "no-store"),
    ];
    Ok((headers, html).into_response())
}
