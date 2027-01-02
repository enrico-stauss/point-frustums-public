//! Access: allowed networks, sessions, login by a pairing code or by a reverse proxy, device pairing (see auth.rs)

use super::*;
use crate::auth::Session;
use crate::settings::Settings;

/// Where a request comes from: `local` = this machine, not through a proxy (requests without connection info, i.e.
/// tests, count as local)
#[derive(Clone, Debug)]
pub struct Peer {
    pub ip: Option<IpAddr>,
    pub local: bool,
}

impl Peer {
    fn of(request: &Request, settings: &Settings) -> Self {
        let ip = request.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip().to_canonical());
        let headers = request.headers();
        // A proxy on this machine that names its users is told by that alone: not every one sends X-Forwarded-For
        let names_user = settings.user_header.as_ref().is_some_and(|h| headers.contains_key(h));
        let proxied = names_user || headers.contains_key("x-forwarded-for") || headers.contains_key(header::FORWARDED);
        Self { ip, local: !proxied && ip.is_none_or(|ip| ip.is_loopback()) }
    }

    fn ip_text(&self) -> Option<String> {
        self.ip.map(|ip| ip.to_string())
    }
}

/// Answer other machines only from the allowed networks (`serve --allow`)
pub(super) async fn network(State(app): S, mut request: Request, next: Next) -> Response {
    let peer = Peer::of(&request, &app.settings);
    if let Some(ip) = peer.ip {
        if !ip.is_loopback() && !app.settings.allow.iter().any(|n| n.contains(ip)) {
            tracing::warn!("refused a request from {ip} (not in an allowed network)");
            return (StatusCode::FORBIDDEN, "not allowed from this network").into_response();
        }
    }
    request.extensions_mut().insert(peer);
    next.run(request).await
}

/// A body up to this size is read before its request is answered
const SMALL: usize = 64 << 10;

/// Read a small body before the request is handled, also where nothing reads it. An answer given while the body is still
/// on its way closes the connection, and the client may lose the answer with it (on Windows: error 10053)
pub(super) async fn whole_if_small(request: Request, next: Next) -> Response {
    let length = request.headers().get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()?.parse::<usize>().ok());
    if !length.is_some_and(|n| (1..=SMALL).contains(&n)) {
        return next.run(request).await;
    }
    let (parts, body) = request.into_parts();
    match axum::body::to_bytes(body, SMALL).await {
        Ok(body) => next.run(Request::from_parts(parts, Body::from(body))).await,
        Err(e) => ApiError(StatusCode::BAD_REQUEST, format!("the request's body did not arrive: {e}")).into_response(),
    }
}

/// A read-only preview (`serve --read-only`) answers what reads and refuses what changes: every method but GET and
/// HEAD, except logging in, pairing and ending a session (they touch only the preview's own state) and the config tree,
/// a read whose text is too long for a query
pub(super) async fn read_only(State(app): S, request: Request, next: Next) -> Response {
    if app.settings.read_only && !matches!(*request.method(), Method::GET | Method::HEAD) {
        let path = request.uri().path();
        let login = path == "/login" || path == "/api/pair" || path.starts_with("/api/sessions/");
        let reads = path == "/api/config-tree" && *request.method() == Method::POST;
        if !login && !reads {
            return ApiError(StatusCode::FORBIDDEN, "read-only preview: changes are made on the real server".into()).into_response();
        }
    }
    next.run(request).await
}

fn presented_secret(headers: &HeaderMap, cookie: &str) -> Option<String> {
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
        .filter_map(|kv| kv.trim().strip_prefix(&format!("{cookie}=")).map(str::to_string))
        .next()
}

pub(super) async fn auth(State(app): S, mut request: Request, next: Next) -> Response {
    if !app.settings.auth {
        return next.run(request).await;
    }
    let peer = Peer::of(&request, &app.settings);
    let headers = request.headers();
    let secret = presented_secret(headers, &app.settings.cookie_name());
    let mut session = secret.and_then(|t| app.auth.check(&t, peer.local, peer.ip_text().as_deref()));
    // A session that names its user wins over the proxy's header: it was given to this very browser or CLI, e.g. to a
    // script that has a name of its own on somebody's machine. One without a name says only that it may come in
    if session.as_ref().is_none_or(|s| s.user.is_none()) {
        match proxy_user(&app.settings, headers, &peer) {
            Err(refused) => return refused.into_response(),
            Ok(None) => {}
            Ok(Some(user)) => {
                // No cookie of ours came along, so its SameSite did not stop a page of another site from sending this
                if session.is_none() && !matches!(*request.method(), Method::GET | Method::HEAD) && from_other_site(headers, &app.settings) {
                    return ApiError(StatusCode::FORBIDDEN, "refused: a page of another site sent this request".into()).into_response();
                }
                session.get_or_insert_with(Session::of_proxy).user = Some(user);
            }
        }
    }
    let Some(session) = session else {
        return ApiError(StatusCode::UNAUTHORIZED, "unauthorized: pair this device (expmgr pair on the Mac)".into()).into_response();
    };
    request.extensions_mut().insert(session);
    next.run(request).await
}

/// Whether this session is an admin's (`serve --admin`): by its user, or by the CLI key, whose holder owns the server
fn is_admin(settings: &Settings, session: &Session) -> bool {
    let named = session.user.as_ref().is_some_and(|user| settings.admins.contains(user));
    !settings.admins.is_empty() && (named || session.kind == "cli")
}

/// Who asks, for the routes the guard covers: the session's user, `?force=1`, and whether that is theirs to use
impl axum::extract::FromRequestParts<Arc<App>> for Actor {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut axum::http::request::Parts, app: &Arc<App>) -> Result<Self, Self::Rejection> {
        let session = parts.extensions.get::<Session>(); // none only without `Settings::auth`
        let user = session.and_then(|s| s.user.clone());
        let force = parts.uri.query().is_some_and(|q| q.split('&').any(|p| p == "force=1"));
        let ask_admins = match session {
            Some(s) if !is_admin(&app.settings, s) => app.settings.admins.clone(),
            _ => vec![],
        };
        Ok(Self { user, force, ask_admins })
    }
}

/// The user a reverse proxy names in the header of `serve --user-header`. From any other address than a trusted proxy's
/// the header does not count, and is no error: whoever reaches the port can send it
fn proxy_user(settings: &Settings, headers: &HeaderMap, peer: &Peer) -> ApiResult<Option<String>> {
    let Some(name) = &settings.user_header else { return Ok(None) };
    let trusted = peer.ip.is_some_and(|ip| settings.trusted_proxies.iter().any(|n| n.contains(ip)));
    let values: Vec<&HeaderValue> = headers.get_all(name).iter().collect();
    let user = match values[..] {
        _ if !trusted => return Ok(None),
        [] => return Ok(None),
        [value] => crate::users::user_name(&String::from_utf8_lossy(value.as_bytes())),
        _ => Err(anyhow::anyhow!("it has {} values", values.len())), // a client's own beside the proxy's?
    };
    user.map(Some).map_err(|e| ApiError(StatusCode::FORBIDDEN, format!("the proxy's {name} header names no user: {e:#}")))
}

/// Whether a page of another site made the browser send this. The browser says so itself (`Sec-Fetch-Site`, over HTTPS
/// and on localhost), else the page's `Origin` has to be the address the browser used: the `Host`, if the proxy passes
/// it on, what the proxy says it was, or `--public-url`. A page can forge none of these. The CLI sends neither
fn from_other_site(headers: &HeaderMap, settings: &Settings) -> bool {
    if let Some(site) = headers.get("sec-fetch-site") {
        return !matches!(site.as_bytes(), b"same-origin" | b"none");
    }
    let Some(origin) = headers.get(header::ORIGIN) else { return false };
    let host_of = |url: &str| url.split_once("://").map(|(_, rest)| rest.split('/').next().unwrap_or_default().to_ascii_lowercase());
    let hosts = [header::HOST, HeaderName::from_static("x-forwarded-host")].into_iter().filter_map(|h| headers.get(h)?.to_str().ok());
    let mut ours: Vec<String> = hosts.flat_map(|v| v.split(',')).map(|h| h.trim().to_ascii_lowercase()).collect();
    ours.extend(settings.public_url.as_deref().and_then(host_of));
    !origin.to_str().ok().and_then(host_of).is_some_and(|o| ours.contains(&o))
}

fn session_cookie(cookie: &str, secret: &str, secure: bool) -> HeaderValue {
    let secure = if secure { "; Secure" } else { "" };
    let age = crate::auth::SESSION_SECS as u64;
    HeaderValue::from_str(&format!("{cookie}={secret}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}{secure}")).unwrap()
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
            r.headers_mut().insert(header::SET_COOKIE, session_cookie(&app.settings.cookie_name(), &secret, is_https(headers)));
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
pub(super) async fn login_page() -> Response {
    asset("login.html", LOGIN, "text/html; charset=utf-8")
}

#[derive(Deserialize)]
pub(super) struct LoginForm {
    code: String,
    next: Option<String>,
}

pub(super) async fn login_form(State(app): S, Extension(peer): Extension<Peer>, headers: HeaderMap, axum::Form(form): axum::Form<LoginForm>) -> Response {
    redeem(&app, &form.code, form.next.as_deref(), &headers, &peer)
}

pub(super) async fn logout(State(app): S, headers: HeaderMap) -> Response {
    let cookie = app.settings.cookie_name();
    if let Some(secret) = presented_secret(&headers, &cookie) {
        app.auth.end(&secret);
    }
    let mut r = Redirect::to("/login").into_response();
    r.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_str(&format!("{cookie}=; Path=/; Max-Age=0")).unwrap());
    r
}

#[derive(Deserialize, Default)]
pub(super) struct PairBody {
    #[serde(default)]
    label: String,
    /// Whose device it is
    user: Option<String>,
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
pub(super) async fn pair(State(app): S, Extension(peer): Extension<Peer>, body: Option<Json<PairBody>>) -> ApiResult<Json<Value>> {
    if !peer.local {
        return Err(ApiError(StatusCode::FORBIDDEN, "devices can only be paired on the machine expmgr runs on".into()));
    }
    let PairBody { label, user } = body.map(|b| b.0).unwrap_or_default();
    let user = user.filter(|u| !u.is_empty()).map(|u| crate::users::user_name(&u)).transpose()?;
    let (code, expires) = app.auth.pair(&label, user.clone());
    let urls: Vec<Value> = base_urls(&app)
        .into_iter()
        .map(|(kind, base)| json!({"kind": kind, "url": format!("{base}/login?code={code}")}))
        .collect();
    let first = urls[0]["url"].as_str().unwrap_or_default().to_string();
    let (svg, text) = crate::auth::qr(&first)?;
    Ok(Json(json!({"code": code, "user": user, "expires": expires, "urls": urls, "qr_svg": svg, "qr_text": text})))
}

pub(super) async fn sessions(State(app): S, Extension(peer): Extension<Peer>, current: Option<Extension<Session>>) -> Json<Value> {
    let admin = current.as_ref().is_some_and(|c| is_admin(&app.settings, c));
    let (current, user) = current.map(|c| (c.0.id, c.0.user)).unzip();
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
    Json(json!({"sessions": list, "user": user.flatten(), "admin": admin, "allow": app.settings.allow.iter().map(|n| n.to_string()).collect::<Vec<_>>(), "bind": app.settings.bind, "can_pair": peer.local}))
}

pub(super) async fn revoke(State(app): S, UrlPath(id): UrlPath<String>) -> ApiResult<Json<Value>> {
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
}
