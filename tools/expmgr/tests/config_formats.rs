//! A config in JSON or TOML from its creation to the comparison, and the effective config that a run logged

mod common;

use axum::http::{Method, StatusCode};
use common::*;
use serde_json::{Value, json};

/// The numpy project with this base config, whose `save_dir` is the run directory
fn project_with(base: &str, config: &str) -> tempfile::TempDir {
    let repo = numpy_project();
    let p = repo.path();
    std::fs::write(p.join(base), config).unwrap();
    let manifest = NUMPY_MANIFEST.replace("toy.json", base).replace("kind = \"argv\"\n", "kind = \"argv\"\noutput_keys = [\"save_dir\"]\n");
    std::fs::write(p.join("expmgr.toml"), manifest).unwrap();
    sh(p, &["git", "add", "."]);
    sh(p, &["git", "commit", "-q", "-m", "a config"]);
    repo
}

async fn create(h: &Harness, body: Value) {
    let r = h.send(Method::POST, "/api/experiments", body).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

async fn keeps_its_format(extension: &str, config: &str, changed: (&str, &str), invalid: &str) {
    let repo = project_with(&format!("base.{extension}"), config);
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    create(&h, json!({"group": "n", "name": "a"})).await;
    let e = h.get("/api/experiments/n/a").await;
    assert_eq!(e["config_rel"], format!("experiments/n/a/config.{extension}"));
    let text = h.app.read_config("n/a").unwrap();
    let run_dir = e["run_dir"].as_str().unwrap();
    assert_eq!(text, config.replace("\"runs\"", &json!(run_dir).to_string()), "only the output directory is another");

    // A fork has the format too, and differs in what is edited
    create(&h, json!({"group": "n", "name": "b", "parent": "n/a"})).await;
    let fork = h.app.read_config("n/b").unwrap();
    assert!(fork.contains(changed.0), "{fork}");
    let (status, v) = h.call(Method::PUT, "/api/experiments/n/b/config", Some(Value::String(fork.replace(changed.0, changed.1))), true).await;
    assert!(status.is_success(), "{v}");
    let r = h.send(Method::POST, "/api/config-tree", json!({"id": "n/b", "against": "n/a"})).await;
    assert_eq!((&r["tree"]["n"], &r["logged"]), (&json!(1), &json!(false)), "{r}");
    let table = h.get("/api/config-table?names=n/a,n/b").await;
    assert_eq!(table["rows"], json!([{"path": "optimizer.lr", "values": {"n/a": 0.1, "n/b": 0.2}}]), "{table}");
    // The editor's text is in the format of its experiment
    let edited = |text: &str| json!({"id": "n/b", "text": text, "against": "n/a"});
    let r = h.send(Method::POST, "/api/config-tree", edited(&fork)).await;
    assert_eq!(r["tree"]["n"], 0, "{r}");
    let (status, r) = h.call(Method::POST, "/api/config-tree", Some(edited(invalid)), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(r["error"].as_str().unwrap().contains(&format!("not valid {}", extension.to_uppercase())), "{r}");
}

#[tokio::test]
async fn a_json_config_stays_json() {
    let config = "{\n\t\"save_dir\": \"runs\",\n\t\"optimizer\": {\"lr\": 0.1, \"b\": [1, 2]}\n}\n";
    keeps_its_format("json", config, ("\"lr\": 0.1", "\"lr\": 0.2"), "lr: 0.1\n").await;
}

#[tokio::test]
async fn a_toml_config_stays_toml() {
    let config = "# where it writes\nsave_dir = \"runs\"\n\n[optimizer]\nlr = 0.1  # a note\nb = [1, 2]\n";
    keeps_its_format("toml", config, ("lr = 0.1", "lr = 0.2"), "lr: 0.1\n").await;
}

/// A project that changes the format of its base config: the experiments from before stay as they are, and no text of one
/// format ends up in a file of the other
#[tokio::test]
async fn experiments_of_two_formats_live_side_by_side() {
    let repo = project_with("base.yaml", "optimizer: {lr: 0.1}\n");
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    create(&h, json!({"group": "n", "name": "old"})).await;
    let p = repo.path();
    std::fs::write(p.join("base.toml"), "[optimizer]\nlr = 0.5\n").unwrap();
    std::fs::write(p.join("expmgr.toml"), std::fs::read_to_string(p.join("expmgr.toml")).unwrap().replace("base.yaml", "base.toml")).unwrap();
    sh(p, &["git", "add", "."]);
    sh(p, &["git", "commit", "-q", "-m", "toml"]);
    h.send(Method::POST, "/api/reload", json!({})).await;
    create(&h, json!({"group": "n", "name": "new"})).await;
    create(&h, json!({"group": "n", "name": "fork", "parent": "n/old"})).await;
    let rel = async |name: &str| h.get(&format!("/api/experiments/n/{name}")).await["config_rel"].clone();
    assert_eq!((rel("old").await, rel("fork").await), (json!("experiments/n/old/config.yaml"), json!("experiments/n/fork/config.yaml")));
    let table = h.get("/api/config-table?names=n/old,n/new").await;
    assert_eq!(table["rows"], json!([{"path": "optimizer.lr", "values": {"n/old": 0.1, "n/new": 0.5}}]), "{table}");
    let (status, r) = h.call(Method::GET, "/api/experiments/n/new/config-from?source=n/old", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(r["error"].as_str().unwrap().contains("fork n/old"), "{r}");
    let (status, r) = h.call(Method::GET, "/api/experiments/n/old/config-from?file=base.toml", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(r["error"].as_str().unwrap().contains("the project's base config is a .toml and the config of n/old a .yaml"), "{r}");
}

/// `run.log_config`: shown and compared in place of the files, as long as every config shown is a logged one
#[tokio::test]
async fn the_config_that_a_run_logged_is_shown_and_compared() {
    let repo = numpy_project();
    let h = harness_of(repo.path(), vec![], |_| {}).await;
    for name in ["a", "b", "draft"] {
        create(&h, json!({"group": "n", "name": name})).await;
    }
    for (name, logged) in [("a", r#"{"lr": 0.1, "seed": 1}"#), ("b", r#"{"lr": 0.1, "seed": 2}"#)] {
        let e = h.get(&format!("/api/experiments/n/{name}")).await;
        let store = rusqlite::Connection::open(e["metrics_db"].as_str().unwrap()).unwrap();
        store.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)").unwrap();
        for (key, value) in [("config", json!(logged)), ("config_logged", json!(true))] {
            store.execute("INSERT INTO meta VALUES (?, ?)", [key, &value.to_string()]).unwrap();
        }
    }
    let table = h.get("/api/config-table?names=n/a,n/b").await;
    assert_eq!((&table["logged"], &table["rows"]), (&json!(true), &json!([{"path": "seed", "values": {"n/a": 1, "n/b": 2}}])), "{table}");
    let with_a_draft = h.get("/api/config-table?names=n/a,n/draft").await;
    assert_eq!((&with_a_draft["logged"], &with_a_draft["rows"]), (&json!(false), &json!([])), "{with_a_draft}");

    let tree = async |body: Value| h.send(Method::POST, "/api/config-tree", body).await;
    let keys = |r: &Value| r["tree"]["c"].as_array().unwrap().iter().map(|c| c["k"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let r = tree(json!({"id": "n/a"})).await;
    assert_eq!((&r["logged"], keys(&r)), (&json!(true), vec!["lr".into(), "seed".into()]));
    let r = tree(json!({"id": "n/a", "against": "n/b"})).await;
    assert_eq!((&r["logged"], &r["tree"]["n"]), (&json!(true), &json!(1)));
    // Against a draft, and for a text, the files count
    let r = tree(json!({"id": "n/a", "against": "n/draft"})).await;
    assert_eq!((&r["logged"], &r["tree"]["n"]), (&json!(false), &json!(0)));
    let file = h.app.read_config("n/a").unwrap();
    assert!(file.contains("\"steps\""), "a fork and the editor start from the file: {file}");
    let r = tree(json!({"id": "n/a", "text": file, "against": "n/b"})).await;
    assert_eq!((&r["logged"], &r["tree"]["n"]), (&json!(false), &json!(0)));
}
