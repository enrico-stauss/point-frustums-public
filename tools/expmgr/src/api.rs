//! The HTTP API (JSON, used by the web UI, the CLI and agents) and the embedded web UI.

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{ConnectInfo, Path as UrlPath, Query, Request, State};
use axum::Extension;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::app::{App, CreateRequest};
use crate::db::{Experiment, Status};
use crate::{git, metrics, procs};

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        let msg = format!("{e:#}");
        let code = if msg.starts_with("no experiment named") { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST };
        ApiError(code, msg)
    }
}

type ApiResult<T> = Result<T, ApiError>;
type S = State<Arc<App>>;

const INDEX: &str = include_str!("../web/index.html");
const APP_JS: &str = include_str!("../web/app.js");
const CHARTS_JS: &str = include_str!("../web/charts.js");
const VIEWER_JS: &str = include_str!("../web/viewer.js");
const DUEL_JS: &str = include_str!("../web/duel.js");
const CAMERAS_JS: &str = include_str!("../web/cameras.js");
/// CodeMirror 5 (MIT; the config editor), see web/vendor
const CODEMIRROR_JS: &str = include_str!("../web/vendor/codemirror.js");
const CODEMIRROR_CSS: &str = include_str!("../web/vendor/codemirror.css");
const STYLE: &str = include_str!("../web/style.css");
const LOGIN: &str = include_str!("../web/login.html");
const ICON: &str = include_str!("../web/icon.svg");

pub fn router(app: Arc<App>) -> Router {
    let api = Router::new()
        .route("/experiments", get(list).post(create))
        .route("/experiments/{group}/{name}", get(show).patch(patch).delete(delete))
        .route("/experiments/{group}/{name}/config", get(get_config).put(put_config))
        .route("/experiments/{group}/{name}/view", get(get_view).put(put_view))
        .route("/experiments/{group}/{name}/validate", post(validate))
        .route("/experiments/{group}/{name}/start", post(start))
        .route("/experiments/{group}/{name}/stop", post(stop))
        .route("/experiments/{group}/{name}/rebase", post(rebase))
        .route("/experiments/{group}/{name}/diff", get(diff))
        .route("/experiments/{group}/{name}/log", get(log))
        .route("/experiments/{group}/{name}/tags", get(tags))
        .route("/experiments/{group}/{name}/scalars", get(scalars))
        .route("/experiments/{group}/{name}/events", get(events))
        .route("/experiments/{group}/{name}/pointclouds", get(pointclouds).delete(pointclouds_delete))
        .route("/experiments/{group}/{name}/pointclouds/{id}/points", get(pointcloud_points))
        .route("/experiments/{group}/{name}/pointclouds/{id}", axum::routing::delete(pointcloud_delete))
        .route("/experiments/{group}/{name}/pointclouds/{id}/boxes", get(pointcloud_boxes))
        .route("/experiments/{group}/{name}/images", get(images))
        .route("/experiments/{group}/{name}/images/{id}", get(image))
        .route("/experiments/{group}/{name}/checkpoints", get(checkpoints))
        .route("/experiments/{group}/{name}/render", post(render))
        .route("/experiments/{group}/{name}/render-info", get(render_info))
        .route("/experiments/{group}/{name}/ledgers", get(ledgers_of).post(ledger_create))
        .route("/experiments/{group}/{name}/ledgers/{file}", get(ledger_load).delete(ledger_delete))
        .route("/experiments/{group}/{name}/ledgers/{file}/frames/{idx}", get(ledger_frame))
        .route("/experiments/{group}/{name}/ledgers/{file}/frames/{idx}/points", get(ledger_points))
        .route("/ledgers", get(ledgers_all))
        .route("/camera-file", get(camera_file))
        .route("/experiments/{group}/{name}/config-from", get(config_from))
        .route("/experiments/{group}/{name}/config-docs", get(config_docs))
        .route("/config-tree", post(config_tree))
        .route("/groups", get(groups).post(create_group))
        .route("/groups/{group}", axum::routing::patch(patch_group).delete(delete_group))
        .route("/groups/{group}/rebase", post(rebase_group))
        .route("/storage", get(storage))
        .route("/datasets", get(datasets))
        .route("/datasets/refresh", post(datasets_refresh))
        .route("/datasets/{family}/{version}", get(dataset))
        .route("/ignored-runs/{run}", axum::routing::delete(restore_run))
        .route("/queue", put(reorder))
        .route("/queue/hold", post(queue_hold).delete(queue_release))
        .route("/experiments/{group}/{name}/resume", post(resume))
        .route("/jobs", get(jobs).post(job_run))
        .route("/jobs/{id}", get(job))
        .route("/jobs/{id}/cancel", post(job_cancel))
        .route("/jobs/{id}/log", get(job_log))
        .route("/job-kinds", get(job_kinds))
        .route("/job-kinds/{kind}/check", post(job_check))
        .route("/import", post(import))
        .route("/system", get(system))
        .route("/reload", post(reload))
        .route("/refs", get(refs))
        .route("/config-files", get(config_files))
        .route("/compare", get(compare))
        .route("/pair", post(pair))
        .route("/sessions", get(sessions))
        .route("/sessions/{id}", axum::routing::delete(revoke))
        .layer(middleware::from_fn_with_state(app.clone(), auth));
    Router::new()
        .route("/", get(|| async { asset("index.html", INDEX, "text/html; charset=utf-8") }))
        .route("/login", get(login_page).post(login_form))
        .route("/logout", get(logout))
        .route("/app.js", get(|| async { asset("app.js", APP_JS, "text/javascript") }))
        .route("/charts.js", get(|| async { asset("charts.js", CHARTS_JS, "text/javascript") }))
        .route("/viewer.js", get(|| async { asset("viewer.js", VIEWER_JS, "text/javascript") }))
        .route("/duel.js", get(|| async { asset("duel.js", DUEL_JS, "text/javascript") }))
        .route("/cameras.js", get(|| async { asset("cameras.js", CAMERAS_JS, "text/javascript") }))
        .route("/vendor/codemirror.js", get(|| async { asset("vendor/codemirror.js", CODEMIRROR_JS, "text/javascript") }))
        .route("/vendor/codemirror.css", get(|| async { asset("vendor/codemirror.css", CODEMIRROR_CSS, "text/css") }))
        .route("/style.css", get(|| async { asset("style.css", STYLE, "text/css") }))
        .route("/icon.svg", get(|| async { asset("icon.svg", ICON, "image/svg+xml") }))
        .nest("/api", api)
        .layer(tower_http::compression::CompressionLayer::new())
        .layer(middleware::from_fn_with_state(app.clone(), network))
        .with_state(app)
}

/// The embedded web assets; with EXPMGR_WEB_DIR set they are read from that directory instead (UI development)
fn asset(file: &str, embedded: &'static str, mime: &'static str) -> Response {
    let body = std::env::var("EXPMGR_WEB_DIR")
        .ok()
        .and_then(|dir| std::fs::read_to_string(Path::new(&dir).join(file)).ok())
        .unwrap_or_else(|| embedded.to_string());
    ([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")], body).into_response()
}

// --- auth (see auth.rs) --------------------------------------------------------------------------------------------------
const COOKIE: &str = "expmgr_session";

/// Where a request comes from: `local` = this machine, not through a proxy (requests without connection info, i.e.
/// tests, count as local)
#[derive(Clone, Debug)]
pub struct Peer {
    pub ip: Option<IpAddr>,
    pub local: bool,
}

impl Peer {
    fn of(request: &Request) -> Self {
        let ip = request.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip().to_canonical());
        let proxied = request.headers().contains_key("x-forwarded-for") || request.headers().contains_key(header::FORWARDED);
        Self { ip, local: !proxied && ip.is_none_or(|ip| ip.is_loopback()) }
    }

    fn ip_text(&self) -> Option<String> {
        self.ip.map(|ip| ip.to_string())
    }
}

/// Answer other machines only from the allowed networks (`serve --allow`)
async fn network(State(app): S, mut request: Request, next: Next) -> Response {
    let peer = Peer::of(&request);
    if let Some(ip) = peer.ip {
        if !ip.is_loopback() && !app.settings.allow.iter().any(|n| n.contains(ip)) {
            tracing::warn!("refused a request from {ip} (not in an allowed network)");
            return (StatusCode::FORBIDDEN, "not allowed from this network").into_response();
        }
    }
    request.extensions_mut().insert(peer);
    next.run(request).await
}

fn presented_secret(headers: &HeaderMap) -> Option<String> {
    if let Some(v) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(t) = v.strip_prefix("Bearer ") {
            return Some(t.trim().to_string());
        }
    }
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|kv| kv.trim().strip_prefix(&format!("{COOKIE}=")).map(str::to_string))
        .next()
}

async fn auth(State(app): S, mut request: Request, next: Next) -> Response {
    if !app.settings.auth {
        return next.run(request).await;
    }
    let peer = Peer::of(&request);
    match presented_secret(request.headers()).and_then(|t| app.auth.check(&t, peer.local, peer.ip_text().as_deref())) {
        Some(session) => {
            request.extensions_mut().insert(session);
            next.run(request).await
        }
        None => ApiError(StatusCode::UNAUTHORIZED, "unauthorized: pair this device (expmgr pair on the Mac)".into()).into_response(),
    }
}

fn session_cookie(secret: &str, secure: bool) -> HeaderValue {
    let secure = if secure { "; Secure" } else { "" };
    let age = crate::auth::SESSION_SECS as u64;
    HeaderValue::from_str(&format!("{COOKIE}={secret}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}{secure}")).unwrap()
}

fn is_https(headers: &HeaderMap) -> bool {
    headers.get("x-forwarded-proto").and_then(|v| v.to_str().ok()) == Some("https")
}

fn local_target(next: Option<&str>) -> String {
    match next {
        Some(n) if n.starts_with('/') && !n.starts_with("//") && !n.contains('\\') && !n.contains("://") => n.to_string(),
        _ => "/".into(),
    }
}

/// Redeem a pairing code: a new session cookie and a redirect, or back to the login page with the reason
fn redeem(app: &App, code: &str, next: Option<&str>, headers: &HeaderMap, peer: &Peer) -> Response {
    let ua = headers.get(header::USER_AGENT).and_then(|v| v.to_str().ok()).unwrap_or("");
    match app.auth.redeem(code, ua, peer.ip_text().as_deref()) {
        Ok(secret) => {
            tracing::info!("paired a device ({}) from {:?}", crate::auth::device_label(ua), peer.ip);
            let mut r = Redirect::to(&local_target(next)).into_response();
            r.headers_mut().insert(header::SET_COOKIE, session_cookie(&secret, is_https(headers)));
            r
        }
        Err(e) => {
            tracing::warn!("pairing failed from {:?}: {e:#}", peer.ip);
            let reason = if format!("{e}").starts_with("too many") { "limit" } else { "invalid" };
            Redirect::to(&format!("/login?failed={reason}")).into_response()
        }
    }
}

/// The login page. A pairing link (/login?code=...) does not redeem the code by itself: the page fills it in and
/// submits it (POST), so that link previews and prefetching (which do not run scripts) cannot use it up
async fn login_page() -> Response {
    asset("login.html", LOGIN, "text/html; charset=utf-8")
}

#[derive(Deserialize)]
struct LoginForm {
    code: String,
    next: Option<String>,
}

async fn login_form(State(app): S, Extension(peer): Extension<Peer>, headers: HeaderMap, axum::Form(form): axum::Form<LoginForm>) -> Response {
    redeem(&app, &form.code, form.next.as_deref(), &headers, &peer)
}

async fn logout(State(app): S, headers: HeaderMap) -> Response {
    if let Some(secret) = presented_secret(&headers) {
        app.auth.end(&secret);
    }
    let mut r = Redirect::to("/login").into_response();
    r.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_static("expmgr_session=; Path=/; Max-Age=0"));
    r
}

#[derive(Deserialize, Default)]
struct PairBody {
    #[serde(default)]
    label: String,
}

/// The base URLs devices can open: the configured public URL, else this machine's address in its network and its
/// Bonjour name (when listening beyond loopback), and the loopback address
fn base_urls(app: &App) -> Vec<(String, String)> {
    let port = app.settings.bind.rsplit(':').next().unwrap_or("8770").to_string();
    let host = app.settings.bind.rsplit_once(':').map_or("127.0.0.1", |(h, _)| h).trim_matches(['[', ']']);
    let loopback_only = host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()) || host == "localhost";
    let mut urls = vec![];
    if let Some(u) = &app.settings.public_url {
        urls.push(("devices".to_string(), u.trim_end_matches('/').to_string()));
    } else if !loopback_only {
        if let Some(ip) = crate::auth::primary_ip() {
            urls.push(("devices".to_string(), format!("http://{ip}:{port}")));
        }
        if let Ok(o) = std::process::Command::new("scutil").args(["--get", "LocalHostName"]).output() {
            let name = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if o.status.success() && !name.is_empty() {
                urls.push(("devices (same Wi-Fi, Bonjour)".to_string(), format!("http://{name}.local:{port}")));
            }
        }
    }
    urls.push(("this machine".to_string(), format!("http://127.0.0.1:{port}")));
    urls
}

/// A pairing code for a new device (only on this machine: pairing needs physical access)
async fn pair(State(app): S, Extension(peer): Extension<Peer>, body: Option<Json<PairBody>>) -> ApiResult<Json<Value>> {
    if !peer.local {
        return Err(ApiError(StatusCode::FORBIDDEN, "devices can only be paired on the machine expmgr runs on".into()));
    }
    let label = body.map(|b| b.0.label).unwrap_or_default();
    let (code, expires) = app.auth.pair(&label);
    let urls: Vec<Value> = base_urls(&app)
        .into_iter()
        .map(|(kind, base)| json!({"kind": kind, "url": format!("{base}/login?code={code}")}))
        .collect();
    let first = urls[0]["url"].as_str().unwrap_or_default().to_string();
    let (svg, text) = crate::auth::qr(&first)?;
    Ok(Json(json!({"code": code, "expires": expires, "urls": urls, "qr_svg": svg, "qr_text": text})))
}

async fn sessions(State(app): S, Extension(peer): Extension<Peer>, current: Option<Extension<crate::auth::Session>>) -> Json<Value> {
    let current = current.map(|c| c.0.id);
    let list: Vec<Value> = app
        .auth
        .list()
        .into_iter()
        .map(|s| {
            let mut v = serde_json::to_value(&s).unwrap();
            v["current"] = json!(current.as_deref() == Some(s.id.as_str()));
            v
        })
        .collect();
    Json(json!({"sessions": list, "allow": app.settings.allow.iter().map(|n| n.to_string()).collect::<Vec<_>>(), "bind": app.settings.bind, "can_pair": peer.local}))
}

async fn revoke(State(app): S, UrlPath(id): UrlPath<String>) -> ApiResult<Json<Value>> {
    app.auth.revoke(&id)?;
    Ok(Json(json!({"ok": true})))
}

#[cfg(test)]
mod tests {
    #[test]
    fn login_redirects_only_locally() {
        use super::local_target;
        assert_eq!(local_target(Some("/#/exp/a/metrics")), "/#/exp/a/metrics");
        for bad in ["//evil.com", "https://evil.com", "evil", "/\\evil.com", "/x://y"] {
            assert_eq!(local_target(Some(bad)), "/", "{bad}");
        }
        assert_eq!(local_target(None), "/");
    }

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

// --- experiments ---------------------------------------------------------------------------------------------------------
/// Key metrics of a run (the manifest's `[[summary]]`): the last and the best value of each
fn summary(defs: &[crate::manifest::Summary], e: &Experiment) -> Value {
    let Some(path) = e.metrics_db.as_deref() else { return Value::Null };
    let Ok(conn) = metrics::open(Path::new(path)) else { return Value::Null };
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
    Value::Object(out)
}

fn experiment_json(app: &App, e: &Experiment, legacy_running: &HashSet<String>, with_summary: bool) -> Value {
    let alive = app.alive(e, legacy_running);
    let mut v = serde_json::to_value(e).unwrap_or(Value::Null);
    v["progress"] = app.progress(e, alive).map_or(Value::Null, |p| serde_json::to_value(p).unwrap());
    v["alive"] = json!(alive);
    v["busy"] = json!(app.is_busy(&e.name));
    v["behind"] = app.base_behind(e).unwrap_or(Value::Null);
    if with_summary {
        v["summary"] = summary(&app.manifest().summary, e);
    }
    v
}

#[derive(Deserialize)]
struct ListQuery {
    archived: Option<u8>,
}

async fn list(State(app): S, Query(q): Query<ListQuery>) -> ApiResult<Json<Value>> {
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

async fn create(State(app): S, Json(req): Json<CreateRequest>) -> ApiResult<Json<Value>> {
    let name = req.name.clone();
    let job = app.create(req)?;
    Ok(Json(json!({"name": name, "job": job})))
}

async fn show(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    let legacy = app.running_legacy_runs();
    let mut v = experiment_json(&app, &e, &legacy, true);
    v["jobs"] = jobs_json(&app, app.db().jobs(Some(&name), 10)?);
    if let Some(path) = e.metrics_db.as_deref().filter(|p| Path::new(p).exists()) {
        if let Ok(conn) = metrics::open(Path::new(path)) {
            let mut meta = metrics::meta(&conn).unwrap_or_default();
            meta.remove("config");
            meta.remove("hparams");
            v["meta"] = serde_json::to_value(meta).unwrap();
        }
    }
    Ok(Json(v))
}

#[derive(Deserialize)]
struct PatchBody {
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

async fn patch(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(body): Json<PatchBody>) -> ApiResult<Json<Value>> {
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
        set.push(("options", merge_options(&e.options, &o).to_string().into()));
    }
    app.db().update(&name, &set)?;
    let mut id = name.clone();
    if let Some(group) = body.group {
        id = app.db().regroup_imported(&name, &group)?;
    }
    Ok(Json(json!({"ok": true, "id": id})))
}

#[derive(Deserialize)]
struct DeleteQuery {
    run: Option<u8>,
}

async fn delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<DeleteQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.delete(&name, q.run == Some(1)).await?;
    Ok(Json(json!({"ok": true})))
}

async fn get_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let text = app.read_config(&name)?;
    Ok(([(header::CONTENT_TYPE, "text/yaml; charset=utf-8")], text).into_response())
}

async fn put_config(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, body: String) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.write_config(&name, &body)?;
    Ok(Json(json!({"ok": true})))
}

/// The view settings of the web UI for an experiment ({} before any were saved)
async fn get_view(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    app.get(&name)?;
    Ok(Json(app.db().view_settings(&name)?.unwrap_or_else(|| json!({}))))
}

/// Settings are small (a few run names and toggles); the limit keeps a broken client from filling the database
const VIEW_SETTINGS_MAX: usize = 64 * 1024;

async fn put_view(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(body): Json<Value>) -> ApiResult<Json<Value>> {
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

async fn validate(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"job": app.validate_job(&name, false)?})))
}

#[derive(Deserialize)]
struct StartQuery {
    validate: Option<u8>,
    /// Start even while a training outside of expmgr runs (sets the experiment's `ignore_external` option)
    ignore_external: Option<u8>,
}

/// Start = validate the config, then queue (`?validate=0` queues directly)
async fn start(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<StartQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    if let Some(flag) = q.ignore_external {
        let e = app.get(&name)?;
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

async fn resume(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"checkpoint": app.resume(&name)?})))
}

async fn queue_hold(State(app): S) -> ApiResult<Json<Value>> {
    app.hold_queue()?;
    Ok(Json(json!({"held": true})))
}

#[derive(Deserialize)]
struct ReleaseQuery {
    /// 1: resume the interrupted trainings of the hold first
    resume: Option<u8>,
}

async fn queue_release(State(app): S, Query(q): Query<ReleaseQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(app.release_queue(q.resume == Some(1))?))
}

async fn stop(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(json!({"result": app.stop(&name)?})))
}

#[derive(Deserialize, Default)]
struct RebaseBody {
    /// The ref to move the base to (default: main)
    onto: Option<String>,
}

async fn rebase(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, body: Option<Json<RebaseBody>>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let onto = body.map(|b| b.0).unwrap_or_default().onto;
    Ok(Json(json!({"job": app.rebase_job(&name, onto.as_deref())?})))
}

async fn rebase_group(State(app): S, UrlPath(group): UrlPath<String>, body: Option<Json<RebaseBody>>) -> ApiResult<Json<Value>> {
    let onto = body.map(|b| b.0).unwrap_or_default().onto;
    Ok(Json(json!({"job": app.rebase_group_job(&group, onto.as_deref())?})))
}

async fn diff(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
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
struct LogQuery {
    bytes: Option<u64>,
}

/// The tail of the run's console log, with progress bar redraws (\r) collapsed to their last state
async fn log(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<LogQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    use std::io::{Read, Seek, SeekFrom};
    let e = app.get(&name)?;
    let path = PathBuf::from(e.run_dir.as_deref().unwrap_or_default()).join("run.log");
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

fn store(app: &App, name: &str) -> anyhow::Result<rusqlite::Connection> {
    let e = app.get(name)?;
    let path = e.metrics_db.ok_or_else(|| anyhow::anyhow!("no metrics store"))?;
    if !Path::new(&path).exists() {
        anyhow::bail!("no metrics yet");
    }
    metrics::open(Path::new(&path))
}

async fn tags(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(serde_json::to_value(metrics::tags(&conn)?).unwrap()))
}

#[derive(Deserialize)]
struct ScalarsQuery {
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

async fn scalars(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<ScalarsQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(series_json(&conn, &q.tags, q.max_points.unwrap_or(1500))?))
}

#[derive(Deserialize)]
struct CompareQuery {
    names: String,
    tags: String,
    max_points: Option<usize>,
}

async fn compare(State(app): S, Query(q): Query<CompareQuery>) -> ApiResult<Json<Value>> {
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

async fn events(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    let events: Vec<Value> = metrics::events(&conn)?
        .into_iter()
        .map(|e| json!({"wall_time": e.wall_time, "kind": e.kind, "step": e.step, "data": e.data}))
        .collect();
    Ok(Json(Value::Array(events)))
}

async fn pointclouds(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let Ok(conn) = store(&app, &name) else { return Ok(Json(json!([]))) };
    Ok(Json(serde_json::to_value(metrics::pointclouds(&conn)?).unwrap()))
}

/// The zlib compressed records, served as `Content-Encoding: deflate` (the browser inflates them natively)
async fn pointcloud_points(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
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

async fn pointcloud_boxes(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    Ok(Json(metrics::pointcloud_boxes(&conn, id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such frame".into()))?))
}

async fn images(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let Ok(conn) = store(&app, &name) else { return Ok(Json(json!([]))) };
    Ok(Json(serde_json::to_value(metrics::images(&conn)?).unwrap()))
}

async fn image(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Response> {
    let name = format!("{g}/{n}");
    let conn = store(&app, &name)?;
    let (mime, data) = metrics::image(&conn, id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such image".into()))?;
    Ok(([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "private, max-age=86400".to_string())], data).into_response())
}

async fn checkpoints(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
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

#[derive(Deserialize)]
struct RenderBody {
    ckpt: String,
    #[serde(default)]
    indices: String,
    split: Option<String>,
    code: Option<String>,
}

async fn render(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<RenderBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let job = app.render_job(&name, &b.ckpt, &b.indices, b.split.as_deref().unwrap_or("val"), b.code.as_deref()).await?;
    Ok(Json(json!({"job": job})))
}

/// What a render runs with: the code (managed: the experiment's worktree; imported: the guess from the queue
/// scripts) and the worktrees to choose from (imported runs)
async fn render_info(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let e = app.get(&name)?;
    if e.kind == "managed" {
        return Ok(Json(json!({"code": e.worktree, "worktrees": []})));
    }
    let worktrees = app.worktrees().await;
    Ok(Json(json!({"code": app.legacy_code_dir(&e), "worktrees": worktrees})))
}

// --- Object ledgers -----------------------------------------------------------------------------------------------------

fn ledger_path(app: &App, name: &str, file: &str) -> anyhow::Result<PathBuf> {
    crate::ledger::check_name(file)?;
    let e = app.get(name)?;
    let run = e.run_dir.ok_or_else(|| anyhow::anyhow!("no run dir"))?;
    let path = crate::ledger::dir(Path::new(&run)).join(file);
    if !path.is_file() {
        anyhow::bail!("no ledger {file}");
    }
    Ok(path)
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> ApiResult<T> {
    Ok(tokio::task::spawn_blocking(f).await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??)
}

async fn ledger_delete(State(app): S, UrlPath((g, n, file)): UrlPath<(String, String, String)>) -> ApiResult<Json<Value>> {
    crate::ledger::check_name(&file)?;
    let e = app.get(&format!("{g}/{n}"))?;
    let run = e.run_dir.ok_or_else(|| anyhow::anyhow!("no run directory"))?;
    let path = crate::ledger::dir(Path::new(&run)).join(&file);
    if !path.is_file() {
        return Err(anyhow::anyhow!("no ledger {file}").into());
    }
    std::fs::remove_file(&path).map_err(anyhow::Error::from)?;
    Ok(Json(json!({"deleted": file})))
}

#[derive(Deserialize)]
struct PointcloudsDelete {
    tag: String,
}

/// The metrics store of an experiment, writable
fn metrics_rw(app: &App, g: &str, n: &str) -> anyhow::Result<rusqlite::Connection> {
    let e = app.get(&format!("{g}/{n}"))?;
    metrics::open(Path::new(e.metrics_db.as_deref().ok_or_else(|| anyhow::anyhow!("no metrics store"))?))
}

async fn pointcloud_delete(State(app): S, UrlPath((g, n, id)): UrlPath<(String, String, i64)>) -> ApiResult<Json<Value>> {
    let conn = metrics_rw(&app, &g, &n)?;
    Ok(Json(json!({"deleted": metrics::delete_pointclouds(&conn, Some(id), None)?})))
}

async fn pointclouds_delete(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<PointcloudsDelete>) -> ApiResult<Json<Value>> {
    let conn = metrics_rw(&app, &g, &n)?;
    Ok(Json(json!({"deleted": metrics::delete_pointclouds(&conn, None, Some(&q.tag))?})))
}

async fn delete_group(State(app): S, UrlPath(group): UrlPath<String>) -> ApiResult<Json<Value>> {
    app.db().delete_group(&group)?;
    Ok(Json(json!({"ok": true})))
}

async fn storage(State(app): S) -> ApiResult<Json<Value>> {
    let app2 = app.clone();
    Ok(Json(blocking(move || app2.storage()).await?))
}

/// The dataset descriptors (summaries; changed files are read again)
async fn datasets(State(app): S) -> ApiResult<Json<Value>> {
    Ok(Json(blocking(move || app.datasets_list()).await?))
}

/// One dataset: its newest descriptor, the history of its snapshots
async fn dataset(State(app): S, UrlPath((family, version)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let id = format!("{family}/{version}");
    blocking(move || app.dataset(&id)).await?.map(Json).ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such dataset".into()))
}

#[derive(Deserialize)]
struct RefreshQuery {
    full: Option<u8>,
}

/// Run `[datasets].describe` (job `datasets.describe`) → {job}
async fn datasets_refresh(State(app): S, Query(q): Query<RefreshQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({"job": app.refresh_datasets(q.full.unwrap_or(0) != 0)?})))
}

async fn restore_run(State(app): S, UrlPath(run): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.restore_run(&run).await?))
}

async fn ledgers_of(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let e = app.get(&format!("{g}/{n}"))?;
    let Some(run) = e.run_dir else { return Ok(Json(json!([]))) };
    Ok(Json(blocking(move || Ok(Value::Array(crate::ledger::list(Path::new(&run))))).await?))
}

/// The ledgers of all experiments: [{experiment, file, bytes, meta}]
async fn ledgers_all(State(app): S) -> ApiResult<Json<Value>> {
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
struct LedgerBody {
    ckpt: String,
    split: Option<String>,
    frames: Option<u32>,
    probes: Option<bool>,
    code: Option<String>,
}

async fn ledger_create(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Json(b): Json<LedgerBody>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let job = app
        .ledger_job(&name, &b.ckpt, b.split.as_deref().unwrap_or("val"), b.frames.unwrap_or(600), b.probes.unwrap_or(true), b.code.as_deref())
        .await?;
    Ok(Json(json!({"job": job})))
}

async fn ledger_load(State(app): S, UrlPath((g, n, file)): UrlPath<(String, String, String)>) -> ApiResult<Json<Value>> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    Ok(Json(blocking(move || crate::ledger::load(&path)).await?))
}

async fn ledger_frame(State(app): S, UrlPath((g, n, file, idx)): UrlPath<(String, String, String, i64)>) -> ApiResult<Json<Value>> {
    let path = ledger_path(&app, &format!("{g}/{n}"), &file)?;
    Ok(Json(blocking(move || crate::ledger::frame(&path, idx)).await?))
}

async fn ledger_points(State(app): S, UrlPath((g, n, file, idx)): UrlPath<(String, String, String, i64)>) -> ApiResult<Response> {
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

#[derive(Deserialize)]
struct CameraFileQuery {
    path: String,
}

/// A nuScenes camera image (frames list the images of their sample with the projections; the browser draws on them)
async fn camera_file(State(app): S, Query(q): Query<CameraFileQuery>) -> ApiResult<Response> {
    let repo = app.settings.repo.clone();
    let data = blocking(move || {
        let path = crate::ledger::camera_file(&repo, &q.path)?;
        Ok(std::fs::read(path)?)
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "private, max-age=86400, immutable")], data).into_response())
}

#[derive(Deserialize)]
struct ReorderBody {
    order: Vec<String>,
}

async fn reorder(State(app): S, Json(b): Json<ReorderBody>) -> ApiResult<Json<Value>> {
    app.db().reorder(&b.order)?;
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct JobsQuery {
    experiment: Option<String>,
    limit: Option<usize>,
}

/// Jobs as JSON, the running ones with their progress (App::job_progress)
fn jobs_json(app: &App, jobs: Vec<crate::db::Job>) -> Value {
    Value::Array(
        jobs.into_iter()
            .map(|j| {
                let mut v = serde_json::to_value(&j).unwrap();
                if j.status == "running" {
                    if let Some(p) = app.job_progress(&j) {
                        v["progress"] = p;
                    }
                }
                // Detached jobs can be cancelled, and their log read while they run
                v["detached"] = json!(j.spec.is_some());
                v
            })
            .collect(),
    )
}

async fn jobs(State(app): S, Query(q): Query<JobsQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(jobs_json(&app, app.db().jobs(q.experiment.as_deref(), q.limit.unwrap_or(30).min(500))?)))
}

async fn job(State(app): S, UrlPath(id): UrlPath<i64>) -> ApiResult<Json<Value>> {
    let job = app.db().job(id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such job".into()))?;
    let spec = job.spec.clone();
    let mut v = jobs_json(&app, vec![job])[0].take();
    v["spec"] = spec.unwrap_or(Value::Null);
    Ok(Json(v))
}

async fn job_cancel(State(app): S, UrlPath(id): UrlPath<i64>) -> ApiResult<Json<Value>> {
    let status = app.cancel_job(id).await.map_err(|e| ApiError(StatusCode::CONFLICT, format!("{e:#}")))?;
    Ok(Json(json!({ "status": status })))
}

#[derive(Deserialize)]
struct JobLogQuery {
    tail: Option<u64>,
}

async fn job_log(State(app): S, UrlPath(id): UrlPath<i64>, Query(q): Query<JobLogQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(app.job_log(id, q.tail.unwrap_or(60_000).min(2_000_000))?))
}

/// The jobs of the manifest (`[[jobs]]`), with their parameters, scope, slot and the data type they produce
async fn job_kinds(State(app): S) -> Json<Value> {
    Json(json!(app.manifest().jobs))
}

async fn job_check(State(app): S, UrlPath(kind): UrlPath<String>, Json(mut req): Json<crate::jobs::JobRequest>) -> ApiResult<Json<Value>> {
    req.kind = kind;
    Ok(Json(app.check_with_locks(app.check_job(&req).await?)?))
}

async fn job_run(State(app): S, Json(req): Json<crate::jobs::JobRequest>) -> Result<Json<Value>, Response> {
    match app.run_job(&req).await {
        Ok(id) => Ok(Json(json!({"job": id}))),
        // Not enough disk space: 409 with the numbers
        Err(e) => Err(match e.downcast_ref::<crate::locks::Refused>() {
            Some(r) => (StatusCode::CONFLICT, Json(json!({"error": r.message, "disk_check": r.disk}))).into_response(),
            None => ApiError::from(e).into_response(),
        }),
    }
}

#[derive(Deserialize, Default)]
struct ImportBody {
    runs: Option<Vec<String>>,
    if_changed: Option<bool>,
}

async fn import(State(app): S, body: Option<Json<ImportBody>>) -> ApiResult<Json<Value>> {
    let body = body.map(|b| b.0).unwrap_or_default();
    let app2 = app.clone();
    tokio::spawn(async move {
        if let Err(e) = app2.import(body.runs, body.if_changed.unwrap_or(false)).await {
            tracing::error!("import: {e:#}");
        }
    });
    Ok(Json(json!({"started": true})))
}

async fn system(State(app): S) -> ApiResult<Json<Value>> {
    let external = app.external_processes();
    let queue: Vec<String> = app.db().with_status(Status::Queued)?.into_iter().map(|e| e.name).collect();
    let active: Vec<String> = app.db().list(true)?.into_iter().filter(|e| e.status.active()).map(|e| e.name).collect();
    Ok(Json(json!({
        "external_processes": external,
        "legacy_running": app.running_legacy_runs(),
        "blocked_by_external": app.settings.block_on_external && !external.is_empty() && active.is_empty(),
        "block_on_external": app.settings.block_on_external,
        "queue": queue,
        "active": active,
        "queue_hold": app.queue_hold()?,
        // The queue head waits for a job that writes what it reads (locks)
        "queue_waiting": app.queue_waiting().map(|(name, reason)| json!({"experiment": name, "reason": reason})),
        // Interrupted trainings (resumable) with their newest checkpoint
        "interrupted": app.db().with_status(Status::Interrupted)?.into_iter().filter(|e| !e.archived).map(|e| {
            let ckpt = e.run_dir.as_deref().and_then(|d| crate::app::newest_checkpoint(Path::new(d)));
            json!({"name": e.name, "ended": e.ended, "checkpoint": ckpt.as_ref().map(|c| c.0.display().to_string()), "checkpoint_time": ckpt.map(|c| c.1)})
        }).collect::<Vec<_>>(),
        "disk_free": procs::disk_free_bytes(&app.settings.experiments),
        "repo": app.settings.repo,
        "version": env!("CARGO_PKG_VERSION"),
        "project": project(&app),
    })))
}

/// What the UI and clients need to know about the project (from the manifest, so that they hard-code none of it)
fn project(app: &App) -> Value {
    let m = app.manifest();
    let repo = &app.settings.repo;
    let rel = |p: &Path| p.strip_prefix(repo).unwrap_or(p).display().to_string();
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
        "jobs": m.jobs,
        "slots": m.slots(),
        "datasets": m.datasets,
    })
}

/// Read expmgr.toml again (an invalid one is refused and the current one stays)
async fn reload(State(app): S) -> ApiResult<Json<Value>> {
    let mut v = app.reload_manifest().map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    v["project"] = project(&app);
    Ok(Json(v))
}

async fn refs(State(app): S) -> ApiResult<Json<Value>> {
    Ok(Json(serde_json::to_value(git::refs(&app.settings.repo, 200).await?).unwrap()))
}

/// YAML files that can serve as overlays for new experiments (in the manifest's `train.overlay_dirs`)
async fn config_files(State(app): S) -> ApiResult<Json<Value>> {
    let repo = &app.settings.repo;
    let mut files = vec![];
    let mut dirs = app.manifest().overlay_dirs(repo);
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "yaml" || x == "yml") {
                if let Ok(rel) = p.strip_prefix(repo) {
                    files.push(rel.display().to_string());
                }
            }
        }
    }
    files.sort();
    Ok(Json(json!(files)))
}

// --- groups, config tree, config sources, parameter descriptions -----------------------------------------------------
async fn groups(State(app): S) -> ApiResult<Json<Value>> {
    let db = app.db();
    let experiments = db.list(true)?;
    let out: Vec<Value> = db
        .groups()?
        .into_iter()
        .map(|g| {
            let n = experiments.iter().filter(|e| e.group == g.name && !e.archived).count();
            let mut v = serde_json::to_value(&g).unwrap();
            v["count"] = json!(n);
            v
        })
        .collect();
    Ok(Json(Value::Array(out)))
}

#[derive(Deserialize)]
struct GroupBody {
    name: String,
    #[serde(default)]
    description: String,
}

async fn create_group(State(app): S, Json(b): Json<GroupBody>) -> ApiResult<Json<Value>> {
    let db = app.db();
    db.ensure_group(&b.name)?;
    if !b.description.is_empty() {
        db.set_group_description(&b.name, &b.description)?;
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct GroupPatch {
    /// The id of the baseline experiment; "" clears it
    baseline: Option<String>,
    description: Option<String>,
}

async fn patch_group(State(app): S, UrlPath(group): UrlPath<String>, Json(b): Json<GroupPatch>) -> ApiResult<Json<Value>> {
    let db = app.db();
    if let Some(baseline) = b.baseline {
        db.set_baseline(&group, if baseline.is_empty() { None } else { Some(&baseline) })?;
    }
    if let Some(d) = b.description {
        db.set_group_description(&group, &d)?;
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct TreeBody {
    /// The config text (e.g. unsaved edits); default: the config of `id`
    text: Option<String>,
    id: Option<String>,
    /// The id of the experiment to compare with
    against: Option<String>,
}

/// The config as a foldable tree, compared with another experiment's config (see configtree.rs)
async fn config_tree(State(app): S, Json(b): Json<TreeBody>) -> ApiResult<Json<Value>> {
    let text = match (&b.text, &b.id) {
        (Some(t), _) => t.clone(),
        (None, Some(id)) => app.read_config(id)?,
        _ => return Err(ApiError(StatusCode::BAD_REQUEST, "give text or id".into())),
    };
    let this = crate::configtree::parse(&text)?;
    let other = match b.against.as_deref().filter(|a| !a.is_empty()) {
        Some(a) => Some(crate::configtree::parse(&app.read_config(a)?).map_err(|e| anyhow::anyhow!("{a}: {e:#}"))?),
        None => None,
    };
    let tree = crate::configtree::tree(&this, other.as_ref());
    Ok(Json(json!({"tree": tree, "against": b.against})))
}

#[derive(Deserialize)]
struct FromQuery {
    source: Option<String>,
    file: Option<String>,
}

async fn config_from(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>, Query(q): Query<FromQuery>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    let text = app.config_from(&name, q.source.as_deref(), q.file.as_deref()).await?;
    Ok(Json(json!({"text": text})))
}

async fn config_docs(State(app): S, UrlPath((g, n)): UrlPath<(String, String)>) -> ApiResult<Json<Value>> {
    let name = format!("{g}/{n}");
    Ok(Json(app.config_docs(&name).await?))
}
