//! The embedded web UI: its files, served with no-cache, and machine-local camera images

use super::*;

pub(super) const INDEX: &str = include_str!("../../web/index.html");

pub(super) const APP_JS: &str = include_str!("../../web/app.js");

pub(super) const CHARTS_JS: &str = include_str!("../../web/charts.js");

pub(super) const VIEWER_JS: &str = include_str!("../../web/viewer.js");

pub(super) const DUEL_JS: &str = include_str!("../../web/duel.js");

pub(super) const CAMERAS_JS: &str = include_str!("../../web/cameras.js");

/// CodeMirror 5 (MIT; the config editor), see web/vendor
pub(super) const CODEMIRROR_JS: &str = include_str!("../../web/vendor/codemirror.js");

pub(super) const CODEMIRROR_CSS: &str = include_str!("../../web/vendor/codemirror.css");

pub(super) const STYLE: &str = include_str!("../../web/style.css");

pub(super) const LOGIN: &str = include_str!("../../web/login.html");

pub(super) const ICON: &str = include_str!("../../web/icon.svg");

/// The embedded web assets; with EXPMGR_WEB_DIR set they are read from that directory instead (UI development)
pub(super) fn asset(file: &str, embedded: &'static str, mime: &'static str) -> Response {
    let body = std::env::var("EXPMGR_WEB_DIR")
        .ok()
        .and_then(|dir| std::fs::read_to_string(Path::new(&dir).join(file)).ok())
        .unwrap_or_else(|| embedded.to_string());
    ([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")], body).into_response()
}

#[derive(Deserialize)]
pub(super) struct CameraFileQuery {
    path: String,
}

/// A nuScenes camera image (frames list the images of their sample with the projections; the browser draws on them)
pub(super) async fn camera_file(State(app): S, Query(q): Query<CameraFileQuery>) -> ApiResult<Response> {
    let repo = app.settings.repo.clone();
    let data = blocking(move || {
        let path = crate::ledger::camera_file(&repo, &q.path)?;
        Ok(std::fs::read(path)?)
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "private, max-age=86400, immutable")], data).into_response())
}
