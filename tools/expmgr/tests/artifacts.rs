//! A run's artifacts and the project's views of them, over the HTTP API

mod common;

use std::path::Path;

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use common::{Harness, harness_of, imported_run, numpy_project};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

/// A run whose store an older expmgr wrote: it has no table for artifacts
fn old_run(h: &Harness) -> String {
    imported_run(h, "g", "a", 10, &[(0, 0.1)])
}

/// The table as python/expmgr/store.py makes it, with (media type, key, step, meta, data) rows
fn log(h: &Harness, name: &str, rows: &[(&str, &str, i64, &str, &str)]) {
    let conn = rusqlite::Connection::open(h.app.get(name).unwrap().metrics_db.unwrap()).unwrap();
    let schema = include_str!("../python/expmgr/store.py").split("CREATE TABLE IF NOT EXISTS artifacts").nth(1).unwrap();
    conn.execute_batch(&format!("CREATE TABLE IF NOT EXISTS artifacts{};", schema.split(';').next().unwrap())).unwrap();
    for (media_type, key, step, meta, data) in rows {
        conn.execute("INSERT INTO artifacts (media_type, key, step, wall_time, meta, data) VALUES (?, ?, ?, 7, ?, CAST(? AS BLOB))", (media_type, key, step, meta, data)).unwrap();
    }
}

async fn response(h: &Harness, path: &str) -> (StatusCode, HeaderMap, String) {
    let req = Request::builder().uri(path).header("Authorization", format!("Bearer {}", h.token)).body(Body::empty()).unwrap();
    let (parts, body) = h.router.clone().oneshot(req).await.unwrap().into_parts();
    (parts.status, parts.headers, String::from_utf8(body.collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

fn view(repo: &Path, id: &str, script: &str) {
    let dir = repo.join(".expmgr/views").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("manifest.json"), json!({"id": id, "title": "V", "media_types": ["toy/table@v1"], "entry": "view.js"}).to_string()).unwrap();
    std::fs::write(dir.join("view.js"), script).unwrap();
}

#[tokio::test]
async fn a_store_from_before_artifacts_has_none() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    let list = format!("/api/experiments/{}/artifacts", old_run(&h));
    assert_eq!(h.get(&list).await, json!({"types": {}, "skipped": null, "artifacts": []}));
    assert_eq!(h.call(Method::GET, &format!("{list}/1"), None, true).await.0, StatusCode::NOT_FOUND);
    assert_eq!(h.send(Method::DELETE, &format!("{list}?media_type=toy/table@v1"), Value::Null).await, json!({"deleted": 0}));
}

#[tokio::test]
async fn artifacts_are_listed_served_and_deleted() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    let list = format!("/api/experiments/{}/artifacts", old_run(&h));
    let html = "<script>alert(document.cookie)</script>";
    log(&h, "g/g-a", &[
        ("toy/table@v1", "a", 1, r#"{"unit": "dB"}"#, "one"),
        ("toy/page@v1", "b", 3, "{}", html),
        ("toy/table@v1", "a", 2, "{}", "two"),
        ("toy/table@v2", "a", 3, "{}", ""),
    ]);
    let ids = |v: &Value| v["artifacts"].as_array().unwrap().iter().map(|a| a["id"].as_i64().unwrap()).collect::<Vec<_>>();
    let all = h.get(&list).await;
    assert_eq!((&all["types"], ids(&all)), (&json!({"toy/page@v1": 1, "toy/table@v1": 2, "toy/table@v2": 1}), vec![4, 2, 3, 1]));
    assert_eq!(all["artifacts"][3], json!({"id": 1, "media_type": "toy/table@v1", "key": "a", "step": 1, "wall_time": 7.0, "meta": {"unit": "dB"}, "bytes": 3}));
    for (query, expected) in [
        ("media_type=toy/table@v1", vec![3, 1]),
        ("media_type=toy/table@v1,toy/page@v1&limit=2", vec![2, 3]),
        ("media_type=toy/table", vec![]),
        ("limit=0", vec![]),
    ] {
        let found = h.get(&format!("{list}?{query}")).await;
        assert_eq!((ids(&found), &found["types"]), (expected, &all["types"]), "{query}");
    }

    // Whatever it holds and is called, a browser only saves it
    let (status, headers, body) = response(&h, &format!("{list}/2")).await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, html));
    for (name, value) in [
        ("content-type", "application/octet-stream"),
        ("x-content-type-options", "nosniff"),
        ("content-disposition", "attachment; filename=\"artifact-2.bin\""),
        ("cache-control", "no-store"),
        ("x-expmgr-media-type", "toy/page@v1"),
    ] {
        assert_eq!(headers[name], value, "{name}");
    }

    assert_eq!(h.send(Method::DELETE, &format!("{list}/2"), Value::Null).await["deleted"], 1);
    assert_eq!(h.send(Method::DELETE, &format!("{list}?media_type=toy/table@v1"), Value::Null).await["deleted"], 2);
    assert_eq!(ids(&h.get(&list).await), [4]);
    assert_eq!(h.call(Method::DELETE, &list, None, true).await.0, StatusCode::BAD_REQUEST, "all of a run at once by mistake");
}

/// More than the list may hold: the newest steps
#[tokio::test]
async fn the_list_is_bounded() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    let name = old_run(&h);
    log(&h, &name, &(0..2001).map(|step| ("toy/table@v1", "a", step, "{}", "")).collect::<Vec<_>>());
    let found = h.get(&format!("/api/experiments/{name}/artifacts?limit=9999")).await;
    let steps = found["artifacts"].as_array().unwrap();
    assert_eq!((&found["types"]["toy/table@v1"], steps.len(), &steps[1999]["step"]), (&json!(2001), 2000, &json!(1)));
}

#[tokio::test]
async fn views_are_read_at_each_request_and_kept_in_a_sandbox() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    assert_eq!(h.get("/api/views").await, json!([]));
    view(repo.path(), "good", "first()");
    view(repo.path(), "broken", "");
    std::fs::write(repo.path().join(".expmgr/views/broken/manifest.json"), "{").unwrap();
    std::fs::write(repo.path().join(".expmgr/secret.js"), "SECRET").unwrap();
    let found = h.get("/api/views").await;
    assert_eq!((&found[0]["id"], &found[1]["id"], &found[1]["error"]), (&json!("broken"), &json!("good"), &Value::Null));
    assert!(found[0]["error"].as_str().unwrap().starts_with("manifest.json"), "{found}");
    assert_eq!(found[1]["media_types"], json!(["toy/table@v1"]));

    let (status, headers, body) = response(&h, "/api/views/good/document").await;
    assert!(status == StatusCode::OK && body.contains("first()") && body.contains("window.expmgr"), "{body}");
    let csp = headers["content-security-policy"].to_str().unwrap();
    for part in ["sandbox allow-scripts;", "default-src 'none';", "form-action 'none'"] {
        assert!(csp.contains(part) && !csp.contains("allow-same-origin") && !csp.contains("connect-src"), "{csp}");
    }
    assert_eq!((&headers["connection-allowlist"], &headers["x-content-type-options"], &headers["cache-control"]), (&"()".parse().unwrap(), &"nosniff".parse().unwrap(), &"no-store".parse().unwrap()));
    assert_eq!(response(&h, "/").await.1["content-security-policy"], "frame-src 'self'", "its frame goes nowhere else");

    // An edit shows without a restart
    view(repo.path(), "good", "second()");
    assert!(response(&h, "/api/views/good/document").await.2.contains("second()"));
    for id in ["none", "broken", "..", "%2e%2e", "..%2fviews%2fgood", "good%2f..%2fgood", "%2fgood", "..%5cviews%5cgood"] {
        let (status, _, body) = response(&h, &format!("/api/views/{id}/document")).await;
        assert!(status == StatusCode::NOT_FOUND && !body.contains("second()") && !body.contains("SECRET"), "{id}: {status} {body}");
    }
}

#[tokio::test]
async fn a_preview_shows_views_and_deletes_nothing() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |s| s.read_only = true).await;
    let list = format!("/api/experiments/{}/artifacts", old_run(&h));
    log(&h, "g/g-a", &[("toy/table@v1", "a", 1, "{}", "one")]);
    view(repo.path(), "v", "");
    assert_eq!((response(&h, "/api/views/v/document").await.0, response(&h, &format!("{list}/1")).await.2.as_str()), (StatusCode::OK, "one"));
    for path in [format!("{list}/1"), format!("{list}?media_type=toy/table@v1")] {
        assert_eq!(h.call(Method::DELETE, &path, None, true).await.0, StatusCode::FORBIDDEN, "{path}");
    }
    assert_eq!(h.get(&list).await["types"], json!({"toy/table@v1": 1}));
}

/// A job whose `produces` is a media type writes into the store of a run that has ended, naming its code
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_adds_artifacts_to_a_run() {
    const JOB: &str = r#"
[[jobs]]
kind = "toy.table"
scope = "experiment"
produces = "toy/table@v1"
argv = ["{python}", "-P", "table.py", "{metrics_db}"]
"#;
    const SCRIPT: &str = "import sys\nfrom expmgr.store import MetricsStore\nstore = MetricsStore(sys.argv[1])\nstore.add_artifact('toy/table@v1', 5, 'a', {'n': 1}, [1, 2])\nstore.close()\n";
    let repo = numpy_project();
    let manifest = std::fs::read_to_string(repo.path().join("expmgr.toml")).unwrap();
    std::fs::write(repo.path().join("expmgr.toml"), manifest + JOB).unwrap();
    std::fs::write(repo.path().join("table.py"), SCRIPT).unwrap();
    std::fs::write(repo.path().join("toy.json"), r#"{"steps": 2, "every": 1, "lr": 0.1, "sleep": 0}"#).unwrap();
    common::sh(repo.path(), &["git", "add", "-A"]);
    common::sh(repo.path(), &["git", "commit", "-qm", "table"]);
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let r = h.send(Method::POST, "/api/experiments/g/a/start", json!({})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert_eq!(h.wait_status("g/a", &["finished", "failed"], 60).await["status"], "finished");
    let r = h.send(Method::POST, "/api/jobs", json!({"kind": "toy.table", "experiment": "g/a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let found = h.get("/api/experiments/g/a/artifacts").await["artifacts"][0].clone();
    assert_eq!((&found["key"], &found["step"], &found["meta"]["n"]), (&json!("a"), &json!(5), &json!(1)));
    let code = &found["meta"]["code"];
    assert!(code["worktree"].as_str().unwrap().ends_with("code") && code["version"].is_string(), "{code}");
    assert_eq!(response(&h, &format!("/api/experiments/g/a/artifacts/{}", found["id"])).await.2, "[1, 2]");
}

/// An agent asks for the spec wherever it works: without a repository, a server or a login
#[test]
fn the_spec_is_printed_anywhere() {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
    cmd.arg("view-spec").current_dir(dir.path()).env("EXPMGR_URL", "http://127.0.0.1:1").env("EXPMGR_CONFIG_DIR", dir.path());
    let out = cmd.env_remove("EXPMGR_REPO").env_remove("EXPMGR_TOKEN").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expmgr::views::SPEC);
}
