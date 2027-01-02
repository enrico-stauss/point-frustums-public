//! What expmgr does for any training: the same scenario for the Lightning toy, whose launcher and callback record it, and
//! for a numpy loop that records itself by `expmgr.run` and in which importing a deep learning framework fails. Another
//! way to train (a bridge to another framework) joins as another `Training`.

mod common;

use axum::http::Method;
use common::*;
use serde_json::{Value, json};

/// A training of 120 steps, and how its config is changed: (text, its replacement)
struct Training {
    repo: tempfile::TempDir,
    long: &'static [(&'static str, &'static str)],
    invalid: (&'static str, &'static str),
    /// Raises "toy failure" once 12 steps are done
    failing: (&'static str, &'static str),
    /// The training loss, and the steps between two of its points
    loss: (&'static str, i64),
    epochs: Option<i64>,
    /// Where the failed run is compared with the baseline: its last epoch with a validation, or its last step
    compared: (&'static str, i64),
}

async fn conforms(t: Training) {
    let h = harness_of(t.repo.path(), vec![], |_| {}).await;
    let create = async |name: &str, changes: &[(&str, &str)]| {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "n", "name": name})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        h.send(Method::PATCH, &format!("/api/experiments/n/{name}"), json!({"options": {"EXPMGR_HEARTBEAT_SECS": "0.2"}})).await;
        let mut config = h.app.read_config(&format!("n/{name}")).unwrap();
        for (from, to) in changes {
            assert!(config.contains(from), "{from} is not in\n{config}");
            config = config.replace(from, to);
        }
        h.app.write_config(&format!("n/{name}"), &config, &expmgr::users::Actor::SERVER).unwrap();
        config
    };
    let start = async |name: &str| {
        let r = h.send(Method::POST, &format!("/api/experiments/n/{name}/start"), json!({})).await;
        h.wait_job(r["job"].as_i64().unwrap()).await
    };

    // An invalid config is not queued
    let valid = create("a", t.long).await;
    h.app.write_config("n/a", &valid.replace(t.invalid.0, t.invalid.1), &expmgr::users::Actor::SERVER).unwrap();
    let job = start("a").await;
    assert_eq!((job["status"].as_str(), &job["result"]["valid"]), (Some("failed"), &json!(false)), "{job}");
    assert_eq!(h.get("/api/experiments/n/a").await["status"], "draft");

    // It trains: how far it is, and when it ends
    h.app.write_config("n/a", &valid, &expmgr::users::Actor::SERVER).unwrap();
    let job = start("a").await;
    assert_eq!(job["status"], "done", "{job}");
    // On a slow machine the imports alone take half a minute
    wait_until("its first steps", async || h.get("/api/experiments/n/a").await["progress"]["phase"] == "training").await;
    let mut e = Value::Null;
    wait_until("an ETA and a checkpoint to go on from", async || {
        e = h.get("/api/experiments/n/a").await;
        assert!(!["failed", "finished"].contains(&e["status"].as_str().unwrap()), "{e}");
        e["progress"]["eta"].is_number() && h.get("/api/experiments/n/a/checkpoints").await[0]["complete"] == true
    })
    .await;
    let p = &e["progress"];
    assert_eq!((&p["phase"], &p["total_steps"], &p["max_epochs"]), (&json!("training"), &json!(120), &json!(t.epochs)), "{e}");
    assert_eq!(p["epoch"].is_number(), t.epochs.is_some(), "{e}");
    assert!(p["fraction"].as_f64().is_some_and(|f| 0.0 < f && f < 1.0), "{e}");

    // Stopped, it goes on from a checkpoint, and no step is in its record twice
    h.send(Method::POST, "/api/experiments/n/a/stop", json!({})).await;
    let e = h.wait_status("n/a", &["stopped", "failed", "finished"], 120).await;
    // Its own record says so too: it ended by itself, not by the signals that follow after two minutes
    assert_eq!((&e["status"], &e["meta"]["status"]), (&json!("stopped"), &json!("interrupted")), "{e}");
    h.send(Method::POST, "/api/experiments/n/a/resume", json!({})).await;
    let e = h.wait_status("n/a", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!((&e["status"], &e["progress"]["fraction"]), (&json!("finished"), &json!(1.0)), "{e}");
    let events = h.get("/api/experiments/n/a/events").await;
    assert_eq!(events.as_array().unwrap().iter().filter(|x| x["kind"] == "resume").count(), 1, "{events}");
    // From the store: the API shows a step once, however often it was logged
    let store = rusqlite::Connection::open(e["metrics_db"].as_str().unwrap()).unwrap();
    let mut steps = store.prepare("SELECT step FROM scalars JOIN tags ON tags.id = tag_id WHERE name = ? ORDER BY step").unwrap();
    let steps: Vec<i64> = steps.query_map([t.loss.0], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
    assert!(steps.len() as i64 == 120 / t.loss.1 && steps.windows(2).all(|w| w[1] - w[0] == t.loss.1), "{steps:?}");

    // What it trained on
    let datasets = &e["datasets"];
    assert_eq!((datasets.as_array().map(Vec::len), &datasets[0]["id"]), (Some(1), &json!("toy/files")), "{e}");
    assert!(datasets[0]["splits"]["train"].as_str().unwrap().starts_with("sha256:"), "{datasets}");

    // One that crashes says why, and is compared with the baseline as far as it got
    h.send(Method::PATCH, "/api/groups/n", json!({"baseline": "n/a"})).await;
    create("b", &[t.long, &[t.failing]].concat()).await;
    start("b").await;
    let e = h.wait_status("n/b", &["failed", "finished", "interrupted"], 120).await;
    assert_eq!((&e["status"], &e["exit_code"], &e["error"]), (&json!("failed"), &json!(1), &json!("toy failure")), "{e}");
    let vs = &e["summary"]["loss"]["vs_baseline"];
    assert_eq!(vs[t.compared.0], t.compared.1, "{e}");
    assert!(vs["value"].is_number() && vs["value"] == vs["baseline"], "the same training up to there: {vs}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lightning_training_conforms() {
    let repo = project();
    for split in ["train.txt", "val.txt"] {
        std::fs::write(repo.path().join(split), "1 2 3 4\n").unwrap();
    }
    sh(repo.path(), &["git", "add", "."]);
    sh(repo.path(), &["git", "commit", "-q", "-m", "a dataset"]);
    conforms(Training {
        repo,
        long: &[
            ("max_epochs: 1", "max_epochs: 15"),
            ("sleep: 0.0", "sleep: 0.1"),
            ("toy.ToyData", "toy.DeclaredData"),
            ("stream: null", "stream: ."),
        ],
        invalid: ("max_epochs: 15", "max_epochs: not-a-number"),
        failing: ("fail_at_step: -1", "fail_at_step: 12"),
        loss: ("Loss/sum/train", 2),
        epochs: Some(15),
        compared: ("epoch", 0),
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plain_loop_conforms() {
    let repo = numpy_project();
    std::fs::write(repo.path().join("expmgr.toml"), numpy_manifest_checked()).unwrap();
    conforms(Training {
        repo,
        // Resumed, as the Lightning toy, from a checkpoint before its last step
        long: &[("\"steps\": 60", "\"save_on_stop\": false, \"steps\": 120")],
        invalid: ("\"lr\": 0.1", "\"lr\": \"fast\""),
        failing: ("\"lr\"", "\"fail_at_step\": 12, \"lr\""),
        loss: ("loss", 1),
        epochs: None,
        compared: ("step", 12),
    })
    .await;
}
