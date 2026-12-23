//! The environments runs trained in, as the API compares them: with the group's baseline and with each other

mod common;

use std::path::Path;

use axum::http::Method;
use common::{Harness, harness_of};
use serde_json::{Value, json};

fn environment(torch: &str, extra: &[(&str, &str)]) -> Value {
    let mut packages = json!({"torch": torch, "numpy": "2.3.0"});
    extra.iter().for_each(|(name, version)| packages[name] = json!(version));
    json!({"python": "3.14.0", "platform": "Darwin arm64", "lock_sha256": "ab12", "key_packages": ["torch"], "packages": packages})
}

/// An imported run `g/g-<name>` whose store has this record (None: a run from before it)
fn run(h: &Harness, name: &str, record: Option<Value>) -> String {
    let dir = h.app.settings.repo.join("training_logs").join(format!("g-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let store = dir.join("metrics.db");
    let conn = rusqlite::Connection::open(&store).unwrap();
    conn.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);").unwrap();
    if let Some(record) = record {
        conn.execute("INSERT INTO meta VALUES ('environment', ?)", [record.to_string()]).unwrap();
    }
    h.app.db().upsert_imported(&format!("g-{name}"), &dir.display().to_string(), &store.display().to_string()).unwrap()
}

async fn server(repo: &Path) -> Harness {
    std::fs::write(repo.join("expmgr.toml"), "[project]\nname = \"toy\"\n[train]\nmodule = \"toy\"\nbase_config = \"c.yaml\"\n[build]\nkey_paths = []\n").unwrap();
    common::sh(repo, &["git", "init", "-q", "-b", "main"]);
    harness_of(repo, vec![], |_| {}).await
}

/// Runs are compared with the first recorded one; a run without a record is null, never different; the packages stay out
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn selected_runs_are_compared_with_the_first_recorded_one() {
    let repo = tempfile::tempdir().unwrap();
    let h = server(repo.path()).await;
    let old = run(&h, "old", None);
    let base = run(&h, "base", Some(environment("2.9.0", &[])));
    let same = run(&h, "same", Some(environment("2.9.0", &[])));
    let other = run(&h, "other", Some(environment("2.10.0", &[("nvidia-nccl", "2.1")])));
    let envs = h.get(&format!("/api/environments?names={old},g/deleted,{base},{same},{other}")).await;
    assert_eq!(envs.as_object().unwrap().len(), 4, "a run that is gone is left out: {envs}");
    assert!(envs[&old].is_null(), "{envs}");
    assert_eq!((&envs[&base]["against"], &envs[&base]["changes"]), (&Value::Null, &Value::Null));
    assert_eq!((&envs[&same]["against"], &envs[&same]["changes"]), (&json!(base), &json!([])));
    assert_eq!(
        envs[&other],
        json!({
            "python": "3.14.0", "platform": "Darwin arm64", "key_packages": {"torch": "2.10.0"}, "lock_sha256": "ab12", "packages": 3,
            "against": base,
            "changes": [{"name": "torch", "from": "2.9.0", "to": "2.10.0"}, {"name": "nvidia-nccl", "from": null, "to": "2.1"}],
        })
    );
    let list = h.get("/api/experiments").await;
    assert!(!list.to_string().contains("nvidia-nccl"), "the list carries no packages");
}

/// A run's own page compares it with the group's baseline: null changes if that one has no record
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_is_compared_with_the_baseline_of_its_group() {
    let repo = tempfile::tempdir().unwrap();
    let h = server(repo.path()).await;
    let old = run(&h, "old", None);
    let base = run(&h, "base", Some(environment("2.9.0", &[])));
    let other = run(&h, "other", Some(environment("2.10.0", &[])));
    let shown = async |name: &str| h.get(&format!("/api/experiments/{name}")).await["environment"].clone();
    let against = |env: &Value| (env["against"].clone(), env["changes"].clone());

    assert_eq!(against(&shown(&other).await), (Value::Null, Value::Null), "no baseline");
    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": base})).await;
    assert_eq!(against(&shown(&other).await), (json!(base), json!([{"name": "torch", "from": "2.9.0", "to": "2.10.0"}])));
    assert_eq!(against(&shown(&base).await), (Value::Null, Value::Null), "the baseline itself");
    assert!(shown(&old).await.is_null(), "not recorded");
    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": old})).await;
    assert_eq!(against(&shown(&other).await), (json!(old), Value::Null), "the baseline is not recorded");
}
