//! A server that several people share: whose a session is (pairing, a reverse proxy)

mod common;

use std::net::SocketAddr;
use std::path::Path;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Method, Request, StatusCode};
use common::{Harness, git_init, harness_of, listen};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const MANIFEST: &str = r#"
[project]
name = "team"
[train]
base_config = "config.json"
[adapter]
kind = "argv"
train = ["{python}", "train.py"]
[adapter.checkpoints]
pattern = "*.ckpt"
"#;
const LAPTOP: &str = "192.168.178.20:50000";
const PROXY: &str = "127.0.0.1:50000";
const HEADER: &str = "X-Webauth-User";

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".gitignore"), "training_logs/\n").unwrap();
    std::fs::write(dir.path().join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(dir.path().join("config.json"), "{}").unwrap();
    git_init(dir.path());
    dir
}

async fn server(repo: &Path, tune: impl FnOnce(&mut expmgr::settings::Settings)) -> Harness {
    harness_of(repo, vec![], |s| {
        s.allow = vec!["192.168.178.0/24".parse().unwrap()];
        tune(s);
    })
    .await
}

/// The same server, asked by a device that was paired for `user`
fn of(h: &Harness, user: &str) -> Harness {
    let (code, _) = h.app.auth.pair("", Some(user.into()));
    Harness { app: h.app.clone(), router: h.router.clone(), token: h.app.auth.redeem(&code, "", None).unwrap() }
}

/// A request as it arrives: from an address, with these headers only
async fn ask(h: &Harness, method: &str, path: &str, from: &str, headers: &[(&str, &str)]) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(path).extension(ConnectInfo::<SocketAddr>(from.parse().unwrap()));
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let r = h.router.clone().oneshot(request.body(Body::empty()).unwrap()).await.unwrap();
    let status = r.status();
    let body = r.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

/// Who a request comes from, by the server's answer
async fn who(h: &Harness, from: &str, headers: &[(&str, &str)]) -> Result<Value, StatusCode> {
    let (status, v) = ask(h, "GET", "/api/sessions", from, headers).await;
    if status.is_success() { Ok(v["user"].clone()) } else { Err(status) }
}

/// The name of a session is bound to its pairing code on the server's side; no request names its own
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_user_is_named_on_the_servers_side() {
    let repo = project();
    let h = server(repo.path(), |_| ()).await;
    assert_eq!(h.get("/api/sessions").await["user"], Value::Null, "the CLI key is nobody's");
    let (code, v) = h.call(Method::POST, "/api/pair", Some(json!({"user": "<b>bob</b>"})), true).await;
    assert!(code == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("not a user name"), "{v}");

    let pairing = h.send(Method::POST, "/api/pair", json!({"user": "Alice@Example.org"})).await;
    assert_eq!(pairing["user"], "alice@example.org");
    let form = format!("code={}&user=bob", pairing["code"].as_str().unwrap());
    let request = Request::post("/login?user=bob").header("X-User", "bob").header("Content-Type", "application/x-www-form-urlencoded");
    let r = h.router.clone().oneshot(request.body(Body::from(form)).unwrap()).await.unwrap();
    let cookie = r.headers()["set-cookie"].to_str().unwrap().split(';').next().unwrap().to_string();
    assert_eq!(who(&h, LAPTOP, &[("Cookie", &cookie), ("X-User", "bob"), (HEADER, "bob")]).await.unwrap(), "alice@example.org");
    // The same secret as a bearer token, e.g. of a script (EXPMGR_TOKEN)
    let bearer = format!("Bearer {}", cookie.split_once('=').unwrap().1);
    assert_eq!(who(&h, LAPTOP, &[("Authorization", &bearer)]).await.unwrap(), "alice@example.org");
    let listed = h.get("/api/sessions").await["sessions"].clone();
    let users: Vec<&Value> = listed.as_array().unwrap().iter().map(|s| &s["user"]).collect();
    assert!(users.len() == 2 && users.contains(&&json!("alice@example.org")) && users.contains(&&Value::Null), "{listed}");
}

/// A trusted proxy's header logs in without pairing; from anywhere else it does not count
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_trusted_proxy_names_its_users() {
    let repo = project();
    let h = server(repo.path(), |s| {
        s.user_header = Some(HEADER.parse().unwrap());
        s.user = Some("admin".into());
    })
    .await;
    let key = format!("Bearer {}", h.token);
    assert_eq!(who(&h, PROXY, &[(HEADER, "Alice@example.org")]).await.unwrap(), "alice@example.org");
    // Anybody who reaches the port can send it
    assert_eq!(who(&h, LAPTOP, &[(HEADER, "alice")]).await, Err(StatusCode::UNAUTHORIZED));
    // The CLI next to the server does as ever, but nothing that comes through the proxy is this machine
    assert_eq!(who(&h, PROXY, &[("Authorization", &key)]).await.unwrap(), "admin");
    assert_eq!(who(&h, PROXY, &[("Authorization", &key), (HEADER, "alice")]).await.unwrap(), "alice", "not the key's user");
    let (code, v) = ask(&h, "POST", "/api/pair", PROXY, &[(HEADER, "alice"), ("Authorization", &key)]).await;
    assert_eq!(code, StatusCode::FORBIDDEN, "{v}");
    // Refused, not guessed
    for bad in [&[(HEADER, "alice"), (HEADER, "bob")][..], &[(HEADER, "")], &[(HEADER, "alice, bob")], &[(HEADER, "(null)")]] {
        let (code, v) = ask(&h, "GET", "/api/experiments", PROXY, bad).await;
        assert!(code == StatusCode::FORBIDDEN && v["error"].as_str().unwrap().contains("names no user"), "{bad:?}: {v}");
    }
    // A session that names its user wins, one without a name leaves that to the proxy
    let bob = format!("Bearer {}", of(&h, "bob").token);
    assert_eq!(who(&h, PROXY, &[("Authorization", &bob), (HEADER, "alice")]).await.unwrap(), "bob");
    let (code, _) = h.app.auth.pair("", None);
    let nameless = format!("Bearer {}", h.app.auth.redeem(&code, "", None).unwrap());
    assert_eq!(who(&h, PROXY, &[("Authorization", &nameless), (HEADER, "alice")]).await.unwrap(), "alice");
    drop(h);

    // Another machine as the only trusted proxy; and without the setting the header is nothing
    let trusted = |s: &mut expmgr::settings::Settings| {
        s.user_header = Some(HEADER.parse().unwrap());
        s.trusted_proxies = vec!["192.168.178.20".parse().unwrap()];
    };
    let (there, off) = (project(), project());
    let h = server(there.path(), trusted).await;
    assert_eq!(who(&h, LAPTOP, &[(HEADER, "alice")]).await.unwrap(), "alice");
    assert_eq!(who(&h, PROXY, &[(HEADER, "alice")]).await, Err(StatusCode::UNAUTHORIZED));
    let h = server(off.path(), |_| ()).await;
    assert_eq!(who(&h, PROXY, &[(HEADER, "alice")]).await, Err(StatusCode::UNAUTHORIZED));
}

/// A browser behind the proxy sends no cookie of ours, so nothing but these checks keeps a page of another site from
/// changing something in its user's name. Whatever the proxy does to `Host`, the UI and the CLI go on
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn another_site_changes_nothing_through_the_proxy() {
    let repo = project();
    let h = server(repo.path(), |s| {
        s.user_header = Some(HEADER.parse().unwrap());
        s.public_url = Some("https://lab.example.org/".into());
    })
    .await;
    let mac = ("Host", "mac.tailnet.ts.net");
    let (inside, forwarded) = (("Host", "127.0.0.1:8770"), ("X-Forwarded-Host", "mac.tailnet.ts.net"));
    let cases: [(&[(&str, &str)], bool); 12] = [
        (&[mac, ("Sec-Fetch-Site", "cross-site"), ("Origin", "https://evil.example")], false),
        (&[mac, ("Sec-Fetch-Site", "same-site")], false),
        (&[mac, ("Origin", "https://evil.example")], false),
        (&[mac, ("Origin", "null")], false),
        (&[inside, ("Origin", "http://mac.tailnet.ts.net")], false), // no way to know: --public-url tells
        (&[inside, forwarded, ("Origin", "https://evil.example")], false),
        (&[inside, ("Sec-Fetch-Site", "same-origin"), ("Origin", "https://mac.tailnet.ts.net")], true),
        (&[mac, ("Origin", "https://MAC.tailnet.ts.net")], true),
        (&[inside, forwarded, ("Origin", "https://mac.tailnet.ts.net")], true),
        (&[inside, ("Origin", "https://lab.example.org")], true),
        (&[mac], true), // the CLI
        (&[], true),
    ];
    for (headers, passes) in cases {
        for (method, path) in [("POST", "/api/queue/hold"), ("DELETE", "/api/queue/hold")] {
            let held = h.app.queue_hold().unwrap().is_some();
            let (code, v) = ask(&h, method, path, PROXY, &[headers, &[(HEADER, "alice")]].concat()).await;
            assert_eq!(code == StatusCode::OK, passes, "{method} {headers:?}: {code} {v}");
            assert_eq!(h.app.queue_hold().unwrap().is_some() != held, passes, "{method} {headers:?}");
        }
        // Reading is no matter: a page of another site cannot see the answer
        assert!(who(&h, PROXY, &[headers, &[(HEADER, "alice")]].concat()).await.is_ok());
    }
    // Logged in by a secret that only our own pages and the CLI send: as before
    let bearer = format!("Bearer {}", of(&h, "bob").token);
    let (code, v) = ask(&h, "POST", "/api/queue/hold", PROXY, &[("Authorization", &bearer), ("Origin", "null"), (HEADER, "alice")]).await;
    assert_eq!(code, StatusCode::OK, "{v}");
}

/// The CLI: pairing for a user, a token in the environment; the column with the users comes with the first one
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_pairs_and_shows_users() {
    let repo = project();
    let h = server(repo.path(), |_| ()).await;
    let (url, home) = (listen(&h).await, tempfile::tempdir().unwrap());
    let cli = async |token: &str, args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(args).current_dir(home.path()).env("EXPMGR_URL", &url).env("EXPMGR_TOKEN", token).env("HOME", home.path());
        let out = cmd.env("EXPMGR_CONFIG_DIR", home.path()).env_remove("ALL_PROXY").output().await.unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    let (_, devices, _) = cli(&h.token, &["devices"]).await;
    assert!(devices.starts_with("ID ") && !devices.contains("USER"), "{devices}");

    let (ok, out, err) = cli(&h.token, &["pair", "--user", "Alice"]).await;
    assert!(ok && out.contains(" for alice "), "{out}{err}");
    let (_alice, bob) = (of(&h, "alice"), of(&h, "bob"));
    let (_, devices, _) = cli(&bob.token, &["devices"]).await;
    assert!(devices.starts_with("you are bob\n") && devices.contains(" USER ") && devices.contains(" alice "), "{devices}");
}
