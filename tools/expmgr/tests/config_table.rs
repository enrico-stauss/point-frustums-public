//! The configs of several experiments side by side, as the Config tab of the Compare page shows them

mod common;

use common::{harness_of, imported_run};
use serde_json::json;

/// Only the keys that differ, with each run's value; a run whose config cannot be read is named and the others are
/// still compared
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn configs_of_several_runs_are_compared() {
    let repo = tempfile::tempdir().unwrap();
    std::fs::write(repo.path().join("expmgr.toml"), "[project]\nname = \"toy\"\n[train]\nmodule = \"toy\"\nbase_config = \"c.yaml\"\n[build]\nkey_paths = []\n").unwrap();
    common::sh(repo.path(), &["git", "init", "-q", "-b", "main"]);
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    let run = |name: &str, config: Option<&str>| {
        let id = imported_run(&h, "g", name, 10, &[]);
        if let Some(config) = config {
            let store = rusqlite::Connection::open(repo.path().join(format!("training_logs/g-{name}/metrics.db"))).unwrap();
            store.execute("INSERT INTO meta VALUES ('config', ?)", [json!(config).to_string()]).unwrap();
        }
        id
    };
    let a = run("a", Some("seed: 0\nlr: 0.1\n"));
    let b = run("b", Some("seed: 0\nlr: 0.2\n"));
    let c = run("c", Some("seed: 0\nlr: 0.2\nema: true\n"));
    let (none, broken) = (run("none", None), run("broken", Some("lr: [")));

    let table = h.get(&format!("/api/config-table?names={a},{none},{b},g/deleted,{broken},{c}")).await;
    assert_eq!(
        table["rows"],
        json!([{"path": "lr", "values": {&a: 0.1, &b: 0.2, &c: 0.2}}, {"path": "ema", "values": {&c: true}}])
    );
    assert_eq!(table["errors"].as_object().unwrap().len(), 3, "{table}");
    assert_eq!(table["errors"][&none], "no config is recorded for this run");
    assert!(table["errors"][&broken].as_str().unwrap().contains("not valid YAML"), "{table}");
    assert!(table["errors"]["g/deleted"].as_str().unwrap().contains("g/deleted"), "{table}");
}
