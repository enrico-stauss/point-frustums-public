//! A server that several people share: whose a session is (pairing, a reverse proxy), whose an experiment is, and the
//! guard that keeps one from stopping or deleting another's by accident. No training runs here: the statuses are set by
//! the tests. Whose turn it is in the queue: placement.rs and src/app/fair.rs

mod common;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Method, Request, StatusCode};
use common::{Harness, git_init, harness_of, listen, sh};
use expmgr::jobs::{Gate, JobSpec};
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

async fn draft(h: &Harness, name: &str) -> String {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    format!("g/{name}")
}

/// The scheduler starts nothing, no training and no job: the statuses that a test sets stay
async fn hold(h: &Harness) {
    h.app.add_pre_start_hook(Arc::new(|_, _| Gate::Wait("held by the test".into())));
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
}

fn set(h: &Harness, name: &str, column: &'static str, value: &str) {
    h.app.db().update(name, &[(column, value.to_string().into())]).unwrap();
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

/// An experiment belongs to who created it, whichever way, until it is handed over
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_experiment_belongs_to_its_creator() {
    let repo = project();
    let head = sh(repo.path(), &["git", "rev-parse", "HEAD"]);
    sh(repo.path(), &["git", "remote", "add", "origin", &repo.path().display().to_string()]);
    let h = server(repo.path(), |_| ()).await;
    hold(&h).await;
    let (alice, bob) = (of(&h, "alice"), of(&h, "bob"));
    let owner = async |name: &str| h.get(&format!("/api/experiments/g/{name}")).await["owner"].clone();
    let create = async |by: &Harness, body: Value| {
        let r = by.send(Method::POST, "/api/experiments", body).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
    };
    create(&h, json!({"group": "g", "name": "nobodys", "owner": "bob"})).await;
    assert_eq!(owner("nobodys").await, Value::Null, "a request names no owner");
    create(&alice, json!({"group": "g", "name": "new"})).await;
    create(&bob, json!({"name": "copy", "parent": "g/new"})).await;
    create(&alice, json!({"group": "g", "name": "fetched", "fetch": true, "base_ref": "main"})).await;
    let submit = format!("/api/submissions?commit={head}&request=%7B%22group%22:%22g%22,%22name%22:%22here%22%7D");
    let (_, r) = alice.call(Method::POST, &submit, None, true).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert_eq!([owner("new").await, owner("copy").await, owner("fetched").await, owner("here").await], ["alice", "bob", "alice", "alice"]);

    // Bob forces a restart and a rebase: it stays hers
    set(&h, "g/new", "status", "failed");
    bob.send(Method::POST, "/api/experiments/g/new/restart?force=1", json!({})).await;
    let r = bob.send(Method::POST, "/api/experiments/g/new/rebase?force=1", json!({})).await;
    h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(owner("new").await, "alice");
    let hand = |to: &str| Some(json!({"owner": to}));
    let (code, v) = bob.call(Method::PATCH, "/api/experiments/g/new", hand("bob"), true).await;
    assert_eq!(code, StatusCode::LOCKED, "{v}");
    let (code, v) = alice.call(Method::PATCH, "/api/experiments/g/new", hand("not a name"), true).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(alice.send(Method::PATCH, "/api/experiments/g/new", hand("Bob").unwrap()).await["owner"], "bob");
    bob.send(Method::PATCH, "/api/experiments/g/new", hand("").unwrap()).await;
    assert_eq!(owner("new").await, Value::Null);
    alice.send(Method::PATCH, "/api/experiments/g/new", json!({"owner": "alice", "description": "taken"})).await;
    assert_eq!(owner("new").await, "alice", "what is nobody's anybody may take");
}

/// Each guarded change of alice's experiment, asked by bob and by a session without a name: refused with her name and
/// nothing changed, done when forced, and never in the way of alice or of an experiment without an owner
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn anothers_experiment_takes_force() {
    let repo = project();
    let h = server(repo.path(), |_| ()).await;
    hold(&h).await;
    let (alice, bob) = (of(&h, "alice"), of(&h, "bob"));
    let id = draft(&alice, "a").await;
    let run = h.app.settings.experiment_dir(&id).join("run");
    std::fs::create_dir_all(run.join("ledgers")).unwrap();
    std::fs::write(run.join("last.ckpt"), "x").unwrap();
    std::fs::write(run.join("ledgers/l.db"), "x").unwrap();
    set(&h, &id, "metrics_db", &run.join("metrics.db").to_string_lossy());
    let job = {
        let db = h.app.db();
        let job = db.job_insert(Some(&id), "render", Some("local"), "local", &json!({})).unwrap();
        let spec = JobSpec { kind: "render".into(), cwd: "/".into(), ..Default::default() };
        db.job_set_spec(job, &serde_json::to_value(&spec).unwrap(), "log", "progress").unwrap();
        job
    };
    let row = || {
        let db = h.app.db();
        format!("{:?} {:?}", db.must_get(&id).unwrap(), db.job(job).unwrap())
    };
    let e = |action: &str| format!("/api/experiments/{id}{action}");
    let text = |t: &str| Some(Value::String(t.into()));
    // In the order in which each leaves what the next one needs
    let guarded = [
        ("queued", Method::POST, e("/stop"), None),
        ("queued", Method::PUT, e("/config"), text("{\"lr\": 1}")),
        ("draft", Method::PATCH, e(""), Some(json!({"options": {"EXPMGR_MAX_POINTS": "1"}}))),
        ("draft", Method::POST, e("/rebase"), None),
        ("draft", Method::POST, "/api/groups/g/rebase".into(), None),
        ("draft", Method::DELETE, e("/ledgers/l.db"), None),
        ("draft", Method::DELETE, e("/pointclouds?tag=t"), None),
        ("draft", Method::DELETE, e("/pointclouds/1"), None),
        ("draft", Method::DELETE, e("/artifacts?media_type=t"), None),
        ("draft", Method::DELETE, e("/artifacts/1"), None),
        ("failed", Method::POST, e("/resume"), None),
        ("failed", Method::POST, e("/restart"), None),
        ("draft", Method::POST, format!("/api/jobs/{job}/cancel"), None),
        ("draft", Method::DELETE, e(""), None),
    ];
    for (status, method, path, body) in guarded {
        set(&h, &id, "status", status);
        let before = row();
        for other in [&bob, &h] {
            let (code, v) = other.call(method.clone(), &path, body.clone(), true).await;
            assert_eq!(code, StatusCode::LOCKED, "{method} {path}: {v}");
            assert!(v["error"].as_str().unwrap().starts_with(&format!("{id} belongs to alice (")), "{v}");
            assert!(v["error"].as_str().unwrap().contains(" anyway: --force"), "{v}");
        }
        assert_eq!(row(), before, "{method} {path}");
        // Not in the way: what else may be wrong with the request (no metrics store, ...) is another error
        let (forced, dry) = (format!("{path}{}force=1", if path.contains('?') { '&' } else { '?' }), ["/pointclouds", "/artifacts"].iter().any(|p| path.contains(p)));
        let (code, v) = bob.call(method.clone(), &forced, body.clone(), true).await;
        assert!(if dry { code != StatusCode::LOCKED } else { code.is_success() }, "{method} {forced}: {code} {v}");
        if let Some(job) = v["job"].as_i64() {
            h.wait_job(job).await;
        }
    }
    assert!(h.app.get(&id).is_err(), "the last one deleted it");

    // Her own, and what is nobody's
    let (hers, nobodys) = (draft(&alice, "hers").await, draft(&h, "nobodys").await);
    for (by, name) in [(&alice, &hers), (&bob, &nobodys), (&h, &nobodys)] {
        set(&h, name, "status", "queued");
        by.send(Method::POST, &format!("/api/experiments/{name}/stop"), json!({})).await;
    }
    alice.send(Method::DELETE, &format!("/api/experiments/{hers}"), json!({})).await;
    // Left open: notes and the archive, which lose nothing
    let theirs = draft(&alice, "theirs").await;
    bob.send(Method::PATCH, &format!("/api/experiments/{theirs}"), json!({"description": "see g/a", "archived": true})).await;
}

/// The guard of a group deletion names every other owner, and deletes nothing
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_group_deletion_names_all_owners() {
    let repo = project();
    let h = server(repo.path(), |_| ()).await;
    let (alice, bob, carol) = (of(&h, "alice"), of(&h, "bob"), of(&h, "carol"));
    for (by, name) in [(&alice, "a"), (&bob, "b"), (&carol, "c"), (&h, "n")] {
        draft(by, name).await;
    }
    let confirm = json!({"confirm": h.get("/api/groups/g/deletion").await["confirm"], "with_run": false});
    let (code, v) = bob.call(Method::POST, "/api/groups/g/deletion", Some(confirm.clone()), true).await;
    let error = v["error"].as_str().unwrap();
    assert_eq!((code, error.lines().next()), (StatusCode::LOCKED, Some("g/a belongs to alice, g/c belongs to carol (you are bob)")));
    assert_eq!(h.get("/api/experiments").await.as_array().unwrap().len(), 4);
    assert!(["a", "b", "c", "n"].iter().all(|n| !h.app.is_busy(&format!("g/{n}"))), "the refusal keeps no marks");
    let r = bob.send(Method::POST, "/api/groups/g/deletion?force=1", confirm).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert_eq!(h.get("/api/experiments").await, json!([]));
}

/// The CLI: pairing for a user, a token in the environment, the refusal and `--force`; the owner columns come with the
/// first user, until then every command prints what it did
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_shows_users_and_forces() {
    let repo = project();
    let h = server(repo.path(), |_| ()).await;
    let (url, home) = (listen(&h).await, tempfile::tempdir().unwrap());
    let cli = async |token: &str, args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(args).current_dir(home.path()).env("EXPMGR_URL", &url).env("EXPMGR_TOKEN", token).env("HOME", home.path());
        let out = cmd.env("EXPMGR_CONFIG_DIR", home.path()).env_remove("ALL_PROXY").output().await.unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    hold(&h).await;
    draft(&h, "n").await;
    set(&h, "g/n", "status", "queued");
    let (_, ls, _) = cli(&h.token, &["ls"]).await;
    let (_, queue, _) = cli(&h.token, &["queue"]).await;
    let (_, devices, _) = cli(&h.token, &["devices"]).await;
    assert!(ls.starts_with("NAME                         KIND ") && !ls.contains("OWNER"), "{ls}");
    assert_eq!(serde_json::from_str::<Value>(&queue).unwrap(), json!(["g/n"]));
    assert!(devices.starts_with("ID ") && !devices.contains("USER"), "{devices}");

    let (ok, out, err) = cli(&h.token, &["pair", "--user", "Alice"]).await;
    assert!(ok && out.contains(" for alice "), "{out}{err}");
    let (ok, out, err) = cli(&h.token, &["pair", "--user", ""]).await;
    assert!(ok && out.contains("Pairing code ") && !out.contains(" for alice"), "nobody's, as with edit --owner: {out}{err}");
    let (alice, bob) = (of(&h, "alice"), of(&h, "bob"));
    draft(&alice, "a").await;
    set(&h, "g/a", "status", "queued");
    let (_, ls, _) = cli(&bob.token, &["ls"]).await;
    assert!(ls.lines().next().unwrap().contains(" OWNER ") && ls.lines().any(|l| l.contains("g/a ") && l.contains(" alice ")), "{ls}");
    let (_, queue, _) = cli(&bob.token, &["queue"]).await;
    assert_eq!(serde_json::from_str::<Value>(&queue).unwrap(), json!([{"name": "g/n", "owner": null}, {"name": "g/a", "owner": "alice"}]));
    let (_, devices, _) = cli(&bob.token, &["devices"]).await;
    assert!(devices.starts_with("you are bob\n") && devices.contains(" USER ") && devices.contains(" alice "), "{devices}");
    let (ok, _, err) = cli(&bob.token, &["stop", "g/a"]).await;
    assert!(!ok && err.contains("g/a belongs to alice (you are bob)") && err.contains("--force"), "{err}");
    let (ok, _, err) = cli(&bob.token, &["stop", "g/a", "--force"]).await;
    assert!(ok && h.app.get("g/a").unwrap().status.as_str() == "draft", "{err}");
    let (ok, _, err) = cli(&alice.token, &["edit", "g/a", "--owner", "bob"]).await;
    assert!(ok && h.app.get("g/a").unwrap().owner.as_deref() == Some("bob"), "{err}");
}
