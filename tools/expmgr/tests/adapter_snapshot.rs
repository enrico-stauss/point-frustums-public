//! The adapter an experiment starts with is stored with it: its run is listed, stopped and resumed by that copy, however
//! `[adapter]` of the manifest changes meanwhile and whenever the server restarts; and `[adapter].validate`, which
//! checks a config, or says that nothing did

mod common;

use std::path::Path;

use axum::http::{Method, StatusCode};
use common::*;
use expmgr::executor::{Executor, Handle, LocalExecutor, Signal};
use serde_json::{Value, json};
use tokio::runtime::Runtime;

/// Another training with other rules: files instead of directories, another command and stop signal, no resume by step
const OTHER_ADAPTER: &str = r#"
[adapter]
kind = "argv"
train = ["{python}", "-c", "print('the other training')"]
stop_signal = "HUP"
[adapter.checkpoints]
pattern = "*.ckpt"
"#;

/// The numpy project's manifest with its `[adapter]` replaced
fn other_manifest() -> String {
    format!("{}{OTHER_ADAPTER}", NUMPY_MANIFEST.split("[adapter]").next().unwrap())
}

fn runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
}

/// A server on the repository
async fn serve(repo: &Path) -> Harness {
    harness_of(repo, vec![], |_| {}).await
}

/// A draft whose training runs for a minute: no test waits for its end
async fn create(h: &Harness, name: &str) {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "n", "name": name})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.app.write_config(&format!("n/{name}"), r#"{"steps": 600, "every": 10, "lr": 0.1, "sleep": 0.1}"#).unwrap();
}

/// Started, and running with a complete checkpoint
async fn train(h: &Harness, name: &str) {
    h.send(Method::POST, &format!("/api/experiments/n/{name}/start?validate=0"), json!({})).await;
    let url = format!("/api/experiments/n/{name}/checkpoints");
    wait_until("a complete checkpoint", async || h.get(&url).await[0]["complete"] == true).await;
}

/// The stop signal of its stored adapter
async fn signal_of(h: &Harness, name: &str) -> Value {
    h.get(&format!("/api/experiments/n/{name}")).await["adapter"]["stop_signal"].clone()
}

/// Stop it, and see that the training got the signal of the adapter it started with; the step it saved then
async fn stopped_by_its_own_signal(h: &Harness, name: &str) -> i64 {
    let r = h.send(Method::POST, &format!("/api/experiments/n/{name}/stop"), json!({})).await;
    assert!(r.to_string().contains("SIGTERM"), "{r}");
    let e = h.wait_status(&format!("n/{name}"), &["stopped", "failed", "finished"], 30).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(0)), "{e}");
    let events = h.get(&format!("/api/experiments/n/{name}/events")).await;
    let stopped = events.as_array().unwrap().iter().find(|x| x["kind"] == "stopped").unwrap_or_else(|| panic!("{events}"));
    // On Windows a console break, which Python sees as SIGBREAK (21)
    assert_eq!(stopped["data"]["signal"], if cfg!(windows) { 21 } else { Signal::Term.number() });
    stopped["step"].as_i64().unwrap()
}

/// The manifest's `[adapter]` changes while a training runs: the training is stopped by its own signal, its checkpoints
/// stay listed, and it resumes from the newest one, also by the next server; only a restart takes the new adapter
#[test]
fn a_run_keeps_the_adapter_it_started_with() {
    let repo = numpy_project();
    let rt1 = runtime();
    let h = rt1.block_on(serve(repo.path()));
    let at = rt1.block_on(async {
        create(&h, "a").await;
        assert_eq!(h.get("/api/experiments/n/a").await["adapter"], Value::Null, "a draft follows the manifest");
        train(&h, "a").await;
        std::fs::write(repo.path().join("expmgr.toml"), other_manifest()).unwrap();
        h.send(Method::POST, "/api/reload", json!({})).await;
        let at = stopped_by_its_own_signal(&h, "a").await;
        assert_eq!(h.app.newest_checkpoint(&h.app.get("n/a").unwrap()).await.unwrap().unwrap().step, Some(at as u64));
        assert!(h.get("/api/experiments").await[0].get("adapter").is_none(), "not in the polled list");
        at
    });
    drop(h);
    rt1.shutdown_background();

    let rt2 = runtime();
    let h = rt2.block_on(serve(repo.path()));
    rt2.block_on(async {
        let newest = format!("ckpt/step_{at}");
        let listed = h.get("/api/experiments/n/a/checkpoints").await;
        assert!(listed.as_array().unwrap().iter().any(|c| c["path"] == newest), "{listed}");
        assert_eq!(h.get("/api/experiments/n/a").await["resumable"], true);
        let resumed = h.send(Method::POST, "/api/experiments/n/a/resume", json!({})).await;
        assert_eq!(resumed["checkpoint"], newest, "{resumed}");
        h.wait_status("n/a", &["running", "failed"], 60).await;
        wait_until("it goes on from the checkpoint", async || {
            h.get("/api/experiments/n/a/events").await.as_array().unwrap().iter().any(|x| x["kind"] == "resume" && x["step"] == at)
        })
        .await;
        assert_eq!(signal_of(&h, "a").await, "TERM", "a resume does not replace it");
        stopped_by_its_own_signal(&h, "a").await;

        h.send(Method::POST, "/api/experiments/n/a/restart", json!({})).await;
        assert_eq!(h.get("/api/experiments/n/a").await["adapter"], Value::Null);
        h.send(Method::POST, "/api/experiments/n/a/start?validate=0", json!({})).await;
        h.wait_status("n/a", &["finished"], 60).await;
        assert_eq!(signal_of(&h, "a").await, "HUP");
        let log = h.get("/api/experiments/n/a/log").await;
        assert!(log["text"].as_str().unwrap().contains("the other training"), "{log}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// The server goes down between storing the adapter and storing the process, and the manifest changes before the next
/// one starts: a training that was spawned is adopted with the adapter it runs by; one that was not is queued again and
/// follows the manifest until it starts by the new adapter, unless it was to go on with a run, which keeps its adapter
#[test]
fn a_launch_cut_short_by_a_restart_ends_with_the_adapter_it_runs_by() {
    let repo = numpy_project();
    let rt1 = runtime();
    let h = rt1.block_on(serve(repo.path()));
    rt1.block_on(async {
        create(&h, "spawned").await;
        create(&h, "unspawned").await;
        create(&h, "resuming").await;
        train(&h, "spawned").await;
    });
    let (db_path, e) = (h.app.settings.db_path(), h.app.get("n/spawned").unwrap());
    drop(h);
    rt1.shutdown_background();
    // As the launch left them before it stored the handle, and before it spawned a process
    {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        let preparing = || ("status", "preparing".to_string().into());
        let null = || rusqlite::types::Value::Null;
        db.update("n/spawned", &[preparing(), ("executor_state", null()), ("started", null())]).unwrap();
        let unspawned = || [preparing(), ("adapter", e.adapter.clone().unwrap().into()), ("queued_at", expmgr::db::now().into())];
        db.update("n/unspawned", &unspawned()).unwrap();
        db.update("n/resuming", &unspawned()).unwrap();
        db.update("n/resuming", &[("options", json!({"resume_from": "ckpt/step_10"}).to_string().into())]).unwrap();
        db.set_state(expmgr::app::QUEUE_HOLD, Some(&json!({"reason": "user", "experiments": []}))).unwrap();
    }
    std::fs::write(repo.path().join("expmgr.toml"), other_manifest()).unwrap();

    let rt2 = runtime();
    let h = rt2.block_on(serve(repo.path()));
    rt2.block_on(async {
        h.wait_status("n/spawned", &["running"], 30).await;
        assert_eq!(signal_of(&h, "spawned").await, "TERM");
        stopped_by_its_own_signal(&h, "spawned").await;
        for (name, signal) in [("unspawned", Value::Null), ("resuming", json!("TERM"))] {
            assert_eq!(h.get(&format!("/api/experiments/n/{name}")).await["status"], "queued", "{name}");
            assert_eq!(signal_of(&h, name).await, signal, "{name}");
        }
        h.send(Method::POST, "/api/experiments/n/resuming/stop", json!({})).await;
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        h.wait_status("n/unspawned", &["finished"], 60).await;
        assert_eq!(signal_of(&h, "unspawned").await, "HUP");
        let log = h.get("/api/experiments/n/unspawned/log").await;
        assert!(log["text"].as_str().unwrap().contains("the other training"), "{log}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// A run stopped before the column existed: the first server of this version keeps the manifest's adapter of that moment
/// for it (a preview only reads by it), so a later edit does not take its checkpoints away
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn runs_from_before_keep_the_adapter_of_the_upgrade() {
    let repo = numpy_project();
    let h = serve(repo.path()).await;
    create(&h, "old").await;
    create(&h, "draft").await;
    let e = h.app.get("n/old").unwrap();
    let ckpt = Path::new(e.run_dir.as_deref().unwrap()).join("ckpt/step_10");
    std::fs::create_dir_all(&ckpt).unwrap();
    std::fs::write(ckpt.join("COMMITTED"), "").unwrap();
    h.app.db().update("n/old", &[("status", "stopped".to_string().into()), ("started", 1.0.into())]).unwrap();
    let older = repo.path().join("older");
    std::fs::create_dir(&older).unwrap();
    let copy = |state: &str| {
        let state = older.join(state);
        std::fs::create_dir(&state).unwrap();
        h.app.db().conn.execute("VACUUM INTO ?1", [state.join("expmgr.db").to_string_lossy()]).unwrap();
        let conn = rusqlite::Connection::open(state.join("expmgr.db")).unwrap();
        conn.execute_batch("ALTER TABLE experiments DROP COLUMN adapter").unwrap();
        state
    };
    let (preview, state) = (copy("preview"), copy("state"));

    let p = harness_of(repo.path(), vec![], |s| (s.state, s.read_only) = (preview, true)).await;
    assert_eq!(p.get("/api/experiments/n/old").await["resumable"], true);
    assert_eq!(p.app.get("n/old").unwrap().adapter, None, "a preview stores nothing");

    let h = harness_of(repo.path(), vec![], |s| s.state = state).await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    std::fs::write(repo.path().join("expmgr.toml"), other_manifest()).unwrap();
    h.send(Method::POST, "/api/reload", json!({})).await;
    assert_eq!((signal_of(&h, "old").await, signal_of(&h, "draft").await), (json!("TERM"), Value::Null));
    let resumed = h.send(Method::POST, "/api/experiments/n/old/resume", json!({})).await;
    assert_eq!(resumed["checkpoint"], "ckpt/step_10", "{resumed}");
}

/// A stored adapter that this binary cannot read (a newer one wrote it) is never replaced by the manifest's: what needs
/// it fails and says for which experiment and what to do, while the pages, the tick and the other experiments go on
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unreadable_adapter_stops_only_its_own_experiment() {
    let repo = numpy_project();
    let h = serve(repo.path()).await;
    create(&h, "bad").await;
    create(&h, "good").await;
    train(&h, "bad").await;
    h.app.db().update("n/bad", &[("adapter", r#"{"kind": "argv", "stop_signal": "NEWER"}"#.to_string().into())]).unwrap();
    let refused = async |action: &str| {
        let (status, body) = h.call(Method::POST, &format!("/api/experiments/n/bad/{action}"), None, true).await;
        let error = body["error"].as_str().unwrap_or_default().to_string();
        let explained = ["n/bad: the adapter stored at its start", "expmgr version that started it", "expmgr restart n/bad", "NEWER"];
        assert!(status == StatusCode::BAD_REQUEST && explained.iter().all(|t| error.contains(t)), "{action}: {status} {body}");
    };
    refused("stop").await;
    for page in ["experiments", "system", "storage", "groups/n/deletion"] {
        h.get(&format!("/api/{page}")).await;
    }

    // Its process ends (by hand): the tick, which cannot list its checkpoints, ends it and starts the next one
    h.app.write_config("n/good", r#"{"steps": 2, "every": 1, "lr": 0.1, "sleep": 0}"#).unwrap();
    h.send(Method::POST, "/api/experiments/n/good/start?validate=0", json!({})).await;
    let handle = Handle::of(&h.app.get("n/bad").unwrap()).unwrap();
    LocalExecutor::new(false).signal(&handle, Signal::Kill).await.unwrap();
    h.wait_status("n/good", &["finished"], 60).await;
    let bad = h.get("/api/experiments/n/bad").await;
    assert_eq!((bad["status"].as_str(), &bad["resumable"]), (Some("interrupted"), &json!(false)), "{bad}");
    assert!(bad["checkpoints_error"].as_str().unwrap().contains("n/bad: the adapter stored"), "{bad}");
    refused("resume").await;
    h.send(Method::POST, "/api/experiments/n/bad/restart", json!({})).await;
}

/// `[adapter].validate` refuses a config with its reason. Without it a config is "not checked", never "valid", for the
/// API, a rebase and the CLI, and is queued; a config that is gone stays an error
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_config_is_checked_or_said_not_to_be() {
    let repo = numpy_project();
    let checked = NUMPY_MANIFEST.replace("[adapter]\n", "[adapter]\nvalidate = [\"{python}\", \"-P\", \"loop.py\", \"--config\", \"{config}\", \"--check\"]\n");
    std::fs::write(repo.path().join("expmgr.toml"), checked).unwrap();
    let h = serve(repo.path()).await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    create(&h, "v").await;
    let job = async |action: &str| {
        let r = h.send(Method::POST, &format!("/api/experiments/n/v/{action}"), json!({})).await;
        h.wait_job(r["job"].as_i64().unwrap()).await
    };
    let config = h.app.read_config("n/v").unwrap();
    h.app.write_config("n/v", &config.replace("0.1", "\"fast\"")).unwrap();
    let j = job("start").await;
    assert_eq!((j["status"].as_str(), &j["result"]), (Some("failed"), &json!({"valid": false})), "{j}");
    assert!(j["log"].as_str().unwrap().contains("could not convert string to float: 'fast'"), "{j}");
    assert_eq!(h.get("/api/experiments/n/v").await["status"], "draft");
    h.app.write_config("n/v", &config).unwrap();
    assert_eq!(job("validate").await["result"], json!({"valid": true}));

    std::fs::write(repo.path().join("expmgr.toml"), NUMPY_MANIFEST).unwrap();
    h.send(Method::POST, "/api/reload", json!({})).await;
    let j = job("validate").await;
    assert_eq!((j["status"].as_str(), &j["result"]), (Some("done"), &json!({"valid": null})), "{j}");
    sh(repo.path(), &["git", "commit", "-q", "--allow-empty", "-m", "newer"]);
    let j = job("rebase").await;
    assert_eq!((j["status"].as_str(), &j["result"]["validation"]["valid"]), (Some("done"), &Value::Null), "{j}");
    assert!(j["log"].as_str().unwrap().contains("the config on the new base: not checked"), "{j}");

    let url = listen(&h).await;
    let cli = async |args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        let out = cmd.args(["--url", &url]).args(args).env("EXPMGR_TOKEN", &h.token).current_dir(repo.path()).output().await.unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
    };
    let said = |text: &str| text.starts_with("not checked: ") && text.contains("[adapter].validate");
    let (ok, text) = cli(&["validate", "n/v"]).await;
    assert!(ok && said(&text), "{text}");
    let (ok, text) = cli(&["start", "n/v", "--wait"]).await;
    assert!(ok && said(&text) && text.ends_with("queued\n"), "{text}");
    assert_eq!(h.get("/api/experiments/n/v").await["status"], "queued");

    h.send(Method::POST, "/api/experiments/n/v/stop", json!({})).await;
    std::fs::remove_file(h.app.config_path(&h.app.get("n/v").unwrap()).unwrap()).unwrap();
    let j = job("start").await;
    assert!(j["status"] == "failed" && j["log"].as_str().unwrap().contains("read the config"), "{j}");
    assert_eq!(h.get("/api/experiments/n/v").await["status"], "draft");
}
