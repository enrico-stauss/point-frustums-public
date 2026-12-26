//! The API on a metrics store that a newer expmgr wrote (the server was rolled back): what it logged is refused with
//! the reason, and nothing else of the server is affected

use axum::http::{Method, StatusCode};
use serde_json::{Value, json};

mod common;
use common::*;

#[tokio::test]
async fn a_newer_store_is_refused_with_the_reason() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n[[summary]]\nkey = \"a\"\ntag = \"a\"\n").unwrap();
    sh(dir.path(), &["git", "init", "-q", "-b", "main"]);
    let h = harness_tuned(dir.path(), None, |_| {}).await;
    for (name, version) in [("g/newer", Some(99)), ("g/known", Some(1)), ("g/none", None)] {
        let run = dir.path().join(name);
        h.app.db().insert_managed(name, "c.yaml", "", None, "main", "exp/x", "/w", run.to_str().unwrap(), &json!({})).unwrap();
        h.app.db().update(name, &[("status", "finished".to_string().into())]).unwrap();
        let Some(version) = version else { continue };
        std::fs::create_dir_all(&run).unwrap();
        let store = rusqlite::Connection::open(run.join("metrics.db")).unwrap();
        store
            .execute_batch(&format!(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 INSERT INTO meta VALUES ('schema_version', '{version}'), ('status', '\"finished\"');
                 CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
                 CREATE TABLE scalars (tag_id INTEGER, step INTEGER, wall_time REAL, value REAL);
                 CREATE TABLE progress (wall_time REAL, step INTEGER, epoch INTEGER, phase TEXT, batch INTEGER, batches INTEGER);
                 CREATE TABLE events (wall_time REAL, kind TEXT, step INTEGER, epoch INTEGER, data TEXT);
                 CREATE TABLE images (id INTEGER PRIMARY KEY, tag TEXT, step INTEGER, wall_time REAL, mime TEXT, data BLOB);
                 CREATE TABLE pointclouds (id INTEGER PRIMARY KEY, tag TEXT, step INTEGER, epoch INTEGER, wall_time REAL, source TEXT,
                                           sample TEXT, n_points INTEGER, meta TEXT, points BLOB, boxes TEXT);
                 INSERT INTO tags VALUES (1, 'a');
                 INSERT INTO scalars VALUES (1, 1, 0, 0.5);
                 INSERT INTO images VALUES (1, 'a', 1, 0, 'image/png', x'00');
                 INSERT INTO pointclouds VALUES (1, 'val/0', 1, 0, 0, 'val', NULL, 0, '{{}}', x'', '{{}}');"
            ))
            .unwrap();
    }

    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": "g/newer"})).await;
    let list = h.get("/api/experiments").await;
    let of = |name: &str| list.as_array().unwrap().iter().find(|e| e["name"] == name).unwrap().clone();
    let newer = of("g/newer");
    let reason = newer["metrics_error"].as_str().unwrap();
    assert!(reason.contains("schema version 99") && reason.contains("newer expmgr binary"), "{reason}");
    assert_eq!((&newer["status"], &newer["progress"], &newer["summary"]), (&json!("finished"), &Value::Null, &Value::Null));
    assert_eq!((&of("g/known")["metrics_error"], &of("g/known")["progress"]["phase"]), (&Value::Null, &json!("finished")));
    assert_eq!((&of("g/none")["metrics_error"], &of("g/none")["summary"]), (&Value::Null, &Value::Null));
    // As the baseline it does not take the others' metrics away: they only cannot be compared with it
    let known = &of("g/known")["summary"]["a"];
    assert_eq!((&known["last"], &known["vs_baseline"]), (&json!(0.5), &json!({"reason": "the baseline has no readable value of it"})));
    // The run's own record is still shown
    assert_eq!(h.get("/api/experiments/g/newer").await["meta"]["status"], "finished");

    for route in ["tags", "scalars?tags=a", "events", "images", "pointclouds"] {
        let (status, body) = h.call(Method::GET, &format!("/api/experiments/g/newer/{route}"), None, true).await;
        assert_eq!((status, body["error"].as_str()), (StatusCode::BAD_REQUEST, Some(reason)), "{route}");
        h.get(&format!("/api/experiments/g/known/{route}")).await;
    }
    let (status, _) = h.call(Method::DELETE, "/api/experiments/g/newer/pointclouds?tag=val/0", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let store = rusqlite::Connection::open(dir.path().join("g/newer/metrics.db")).unwrap();
    assert_eq!(store.query_row("SELECT COUNT(*) FROM pointclouds", [], |r| r.get::<_, i64>(0)).unwrap(), 1);
    // Without a store there is nothing to list; one newer run does not take the others out of a comparison
    for route in ["images", "pointclouds"] {
        assert_eq!(h.get(&format!("/api/experiments/g/none/{route}")).await, json!([]));
        let (status, _) = h.call(Method::GET, &format!("/api/experiments/g/unknown/{route}"), None, true).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
    let compared = h.get("/api/compare?names=g/newer,g/known&tags=a").await;
    assert_eq!(compared.as_object().unwrap().keys().collect::<Vec<_>>(), ["g/known"]);
}
