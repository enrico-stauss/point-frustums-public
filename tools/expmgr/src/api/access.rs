//! Access: allowed networks, sessions, login and device pairing (see auth.rs)

use super::*;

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
pub(super) async fn network(State(app): S, mut request: Request, next: Next) -> Response {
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
    let peer = Peer::of(&request);
    match presented_secret(request.headers(), &app.settings.cookie_name()).and_then(|t| app.auth.check(&t, peer.local, peer.ip_text().as_deref())) {
        Some(session) => {
            request.extensions_mut().insert(session);
            next.run(request).await
        }
        None => ApiError(StatusCode::UNAUTHORIZED, "unauthorized: pair this device (expmgr pair on the Mac)".into()).into_response(),
    }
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

pub(super) async fn sessions(State(app): S, Extension(peer): Extension<Peer>, current: Option<Extension<crate::auth::Session>>) -> Json<Value> {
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
