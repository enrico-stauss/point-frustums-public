//! The embedded web UI: its files, served with no-cache, and machine-local camera images

use super::*;

const INDEX: &str = include_str!("../../web/index.html");

/// The page. The frame of a custom view may navigate only within this server: an address elsewhere could carry what the
/// view was given, and nothing in the frame's own policy forbids it
pub(super) async fn index() -> Response {
    let mut page = asset("index.html", INDEX, "text/html; charset=utf-8");
    page.headers_mut().insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("frame-src 'self'"));
    page
}

/// The UI's ES modules (web/js, entry main.js), served at /js/<file>
const JS_MODULES: [(&str, &str); 22] = [
    ("main.js", include_str!("../../web/js/main.js")),
    ("core.js", include_str!("../../web/js/core.js")),
    ("experiments.js", include_str!("../../web/js/experiments.js")),
    ("newexp.js", include_str!("../../web/js/newexp.js")),
    ("experiment.js", include_str!("../../web/js/experiment.js")),
    ("metrics.js", include_str!("../../web/js/metrics.js")),
    ("classtable.js", include_str!("../../web/js/classtable.js")),
    ("variant.js", include_str!("../../web/js/variant.js")),
    ("rows.js", include_str!("../../web/js/rows.js")),
    ("xaxis.js", include_str!("../../web/js/xaxis.js")),
    ("media.js", include_str!("../../web/js/media.js")),
    ("views.js", include_str!("../../web/js/views.js")),
    ("compare.js", include_str!("../../web/js/compare.js")),
    ("comparetabs.js", include_str!("../../web/js/comparetabs.js")),
    ("ticker.js", include_str!("../../web/js/ticker.js")),
    ("environment.js", include_str!("../../web/js/environment.js")),
    ("data.js", include_str!("../../web/js/data.js")),
    ("chunks.js", include_str!("../../web/js/chunks.js")),
    ("system.js", include_str!("../../web/js/system.js")),
    ("groupdelete.js", include_str!("../../web/js/groupdelete.js")),
    ("hosts.js", include_str!("../../web/js/hosts.js")),
    ("hostmachine.js", include_str!("../../web/js/hostmachine.js")),
];

pub(super) async fn js_module(UrlPath(file): UrlPath<String>) -> Response {
    match JS_MODULES.iter().find(|(name, _)| *name == file) {
        Some((name, text)) => asset(&format!("js/{name}"), text, "text/javascript"),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

pub(super) const CHARTS_JS: &str = include_str!("../../web/charts.js");

pub(super) const VIEWER_JS: &str = include_str!("../../web/viewer.js");

pub(super) const DUEL_JS: &str = include_str!("../../web/duel.js");

pub(super) const LEVELS_JS: &str = include_str!("../../web/levels.js");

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

/// A camera image below a `[[file_roots]]` entry (frames list the images of their sample with the projections; the
/// browser draws on them)
pub(super) async fn camera_file(State(app): S, Query(q): Query<CameraFileQuery>) -> ApiResult<Response> {
    let (repo, manifest) = (app.settings.repo.clone(), app.manifest());
    let data = blocking(move || {
        let path = manifest.root_file(&repo, &q.path)?;
        Ok(std::fs::read(path)?)
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "private, max-age=86400, immutable")], data).into_response())
}
