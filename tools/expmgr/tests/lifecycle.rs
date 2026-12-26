//! End-to-end: a throwaway project repository with a toy Lightning model, the real Python side (launcher, logger,
//! callback) and the HTTP API. Covers create (overlay, fork), config edit and validation, start, the queue, the run,
//! metrics/progress, the snapshot commit, stop, unqueue and delete.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use expmgr::executor::{BoxFuture, Ckpt, Executor, Handle, LocalExecutor, Poll, ProcSpec, RunState, Signal};
use expmgr::{api, app::App, settings};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

mod common;
use common::*;

const TOY: &str = include_str!("../python/tests/toy.py");
/// A file that exists outside every test repository
const OUTSIDE_FILE: &str = if cfg!(windows) { r"C:\Windows\win.ini" } else { "/etc/hosts" };

/// Kill a local process with its group and its waiter, as a crash of the machine would (nothing records an end)
fn kill_hard(pid: i64, log: &Path) {
    let h = Handle::new("local", expmgr::db::now(), json!({"pid": pid, "log": log.display().to_string()})).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(LocalExecutor::new(false).signal(&h, Signal::Kill)).unwrap();
}

/// The shell of the fake commands: Git for Windows' `sh` from PATH on Windows
const SH: &str = if cfg!(windows) { "sh" } else { "/bin/sh" };

/// A path as the fake shell scripts, TOML and JSON strings of these tests take it (forward slashes: no escapes)
fn fwd(p: &Path) -> String {
    p.display().to_string().replace('\\', "/")
}

/// The toy project's manifest: its own module, base config and overlay directories, a linked machine-local file, no
/// extension to build, its own key metrics
const TOY_MANIFEST: &str = r#"
[project]
name = "toy"
[train]
module = "toy_project"
base_config = "configs/toy.yaml"
overlay_dirs = ["configs", "overlays-*"]
[worktree]
link = [".local.yaml"]
[build]
key_paths = []
[external]
patterns = ["toy_project fit"]
[[summary]]
key = "loss"
tag = "Loss/sum/val"
better = "min"
digits = 3
[[summary]]
key = "score"
tag = "Metric/NDS/val"
label = "Score"
"#;

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    std::fs::create_dir_all(p.join("toy_project")).unwrap();
    std::fs::create_dir_all(p.join("configs")).unwrap();
    std::fs::create_dir_all(p.join("overlays-a")).unwrap();
    std::fs::write(p.join(".gitignore"), "training_logs/\n*.so\n__pycache__/\n.local.yaml\n").unwrap();
    std::fs::write(p.join("expmgr.toml"), TOY_MANIFEST).unwrap();
    std::fs::write(p.join(".local.yaml"), "data_root: /nowhere\n").unwrap();
    std::fs::write(p.join("overlays-a/longer.yaml"), "trainer:\n  max_epochs: 3\n").unwrap();
    std::fs::write(p.join("toy_project/__init__.py"), "").unwrap();
    std::fs::write(
        p.join("toy_project/__main__.py"),
        "from pytorch_lightning.cli import LightningCLI\nLightningCLI(parser_kwargs={'parser_mode': 'omegaconf'})\n",
    )
    .unwrap();
    std::fs::write(p.join("toy.py"), TOY).unwrap();
    std::fs::write(
        p.join("configs/toy.yaml"),
        "seed_everything: 0\ntrainer:\n  accelerator: cpu\n  max_epochs: 1\n  log_every_n_steps: 2\n  enable_progress_bar: false\n  \
         enable_model_summary: false\n  default_root_dir: /tmp/expmgr-should-be-rewritten\n  logger:\n  - class_path: pytorch_lightning.loggers.TensorBoardLogger\n    \
         init_args:\n      save_dir: /tmp/expmgr-should-be-rewritten\nmodel:\n  class_path: toy.ToyModel\ndata:\n  class_path: toy.ToyData\n",
    )
    .unwrap();
    std::fs::write(p.join("overlay.yaml"), "trainer:\n  max_epochs: 2\n").unwrap();
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "config", "core.autocrlf", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(p, &args);
    }
    dir
}

async fn harness(repo: &Path) -> Harness {
    harness_with(repo, None).await
}

async fn harness_with(repo: &Path, executor: Option<Arc<dyn Executor>>) -> Harness {
    harness_tuned(repo, executor, |_| {}).await
}

/// The pid in a local executor's handle (the test reads the executor's own id; the core never does)
fn pid_of(h: &Handle) -> i64 {
    serde_json::to_value(h).unwrap()["pid"].as_i64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn experiment_lifecycle() {
    let repo = project();
    let h = harness(repo.path()).await;

    // Auth
    let (status, _) = h.call(Method::GET, "/api/experiments", None, false).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = h.call(Method::GET, "/", None, false).await;
    assert_eq!(status, StatusCode::OK);

    // Create from the base config and an overlay
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a", "config_files": ["overlay.yaml"], "description": "first"})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "done", "{job}");
    let a = h.get("/api/experiments/g/a").await;
    assert_eq!((a["status"].as_str(), a["branch"].as_str()), (Some("draft"), Some("exp/g/a")));
    let worktree = PathBuf::from(a["worktree"].as_str().unwrap());
    let run_dir = a["run_dir"].as_str().unwrap().to_string();
    // The manifest's links are in the worktree
    assert_eq!(std::fs::read_link(worktree.join(".local.yaml")).unwrap(), expmgr::files::canonicalize(repo.path()).unwrap().join(".local.yaml"));
    let config = h.get("/api/experiments/g/a/config").await;
    let config = config.as_str().unwrap().to_string();
    assert!(config.contains("max_epochs: 2") && config.contains("toy.ToyModel"), "{config}");
    assert!(config.contains(&format!("default_root_dir: {run_dir}")) && !config.contains("should-be-rewritten"));
    // Duplicate names are rejected
    let (status, _) = h.call(Method::POST, "/api/experiments", Some(json!({"group": "g", "name": "a"})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Edit the config and the code before starting
    let edited = config.replace("log_every_n_steps: 2", "log_every_n_steps: 1");
    h.send(Method::PUT, "/api/experiments/g/a/config", Value::String(edited.clone())).await;
    std::fs::write(worktree.join("note.txt"), "a code change\n").unwrap();
    let diff = h.get("/api/experiments/g/a/diff").await;
    assert!(diff["code"].as_str().unwrap().contains("note.txt"));

    // Start: validated, queued, run, finished
    let r = h.send(Method::POST, "/api/experiments/g/a/start", json!({})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "done", "{job}");
    let a = h.wait_status("g/a", &["finished", "failed"], 180).await;
    assert_eq!(a["status"], "finished", "{a}");
    assert_eq!(a["progress"]["phase"], "finished");
    assert_eq!(a["progress"]["fraction"], 1.0);
    // The key metrics of the toy's manifest, in its order: the best is the minimum or the maximum
    let summary = a["summary"].as_object().unwrap();
    assert_eq!(summary.keys().collect::<Vec<_>>(), ["loss", "score"]);
    let (loss, score) = (&summary["loss"], &summary["score"]);
    assert!(loss["best"].as_f64().unwrap() <= loss["last"].as_f64().unwrap());
    assert!(score["best"].as_f64().unwrap() >= score["last"].as_f64().unwrap());
    assert_eq!(loss["n"], 2);
    let tags = h.get("/api/experiments/g/a/tags").await;
    let names: Vec<&str> = tags.as_array().unwrap().iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(names.contains(&"Loss/sum/train") && names.contains(&"Metric/NDS/val"), "{names:?}");
    let scalars = h.get("/api/experiments/g/a/scalars?tags=Loss/sum/train,epoch").await;
    assert_eq!(scalars["Loss/sum/train"].as_array().unwrap().len(), 16); // 2 epochs x 8 steps, logged every step
    let events = h.get("/api/experiments/g/a/events").await;
    assert!(events.as_array().unwrap().iter().any(|e| e["kind"] == "fit_end"));
    assert!(Path::new(&run_dir).join("lightning_logs/version_0").is_dir(), "TensorBoard logs in the run dir");
    let log = h.get("/api/experiments/g/a/log").await;
    assert!(log["size"].as_u64().unwrap() > 0);
    // The snapshot commit holds the config and the code change; the worktree is clean
    let snapshot = a["snapshot_commit"].as_str().unwrap().to_string();
    let files = sh(repo.path(), &["git", "ls-tree", "-r", "--name-only", &snapshot]);
    assert!(files.contains("note.txt") && files.contains("experiments/g/a/config.yaml"));
    assert_eq!(sh(repo.path(), &["git", "rev-parse", "exp/g/a"]), snapshot);
    assert_eq!(sh(&worktree, &["git", "status", "--porcelain"]), "");
    // Finished experiments are read-only
    let (status, _) = h.call(Method::PUT, "/api/experiments/g/a/config", Some(Value::String("x".into())), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let checkpoints = h.get("/api/experiments/g/a/checkpoints").await;
    assert!(!checkpoints.as_array().unwrap().is_empty());

    // Fork: code from the snapshot, the config of the parent
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "b", "parent": "g/a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let b = h.get("/api/experiments/g/b").await;
    assert_eq!(b["base_commit"].as_str(), Some(snapshot.as_str()));
    let b_config = h.get("/api/experiments/g/b/config").await;
    assert!(b_config.as_str().unwrap().contains("log_every_n_steps: 1"));
    assert!(b_config.as_str().unwrap().contains(b["run_dir"].as_str().unwrap()));
    let diff = h.get("/api/experiments/g/b/diff").await;
    let run_rel = Path::new("experiments").join("g").join("b").join("run");
    assert!(diff["config"].as_str().unwrap().contains(&run_rel.display().to_string()), "{diff}");

    // Groups and baselines; the config tree against the baseline; a config from another experiment
    let groups = h.get("/api/groups").await;
    assert_eq!(groups[0]["name"], "g");
    let (status, _) = h.call(Method::PATCH, "/api/groups/g", Some(json!({"baseline": "other/x"})), true).await;
    assert!(status.is_client_error());
    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": "g/a"})).await;
    assert_eq!(h.get("/api/groups").await[0]["baseline"], "g/a");
    let tree = h.send(Method::POST, "/api/config-tree", json!({"id": "g/b", "against": "g/a"})).await;
    // b's config differs from a's only in its output paths, which do not count
    assert_eq!(tree["tree"]["n"], 0, "{}", tree["tree"]);
    let edited_b = b_config.as_str().unwrap().replace("log_every_n_steps: 1", "log_every_n_steps: 7");
    let tree = h.send(Method::POST, "/api/config-tree", json!({"text": edited_b, "against": "g/a"})).await;
    assert_eq!(tree["tree"]["n"], 1);
    let from = h.get("/api/experiments/g/b/config-from?source=g/a").await;
    assert!(from["text"].as_str().unwrap().contains(b["run_dir"].as_str().unwrap()));
    let from = h.get("/api/experiments/g/b/config-from?file=overlay.yaml").await;
    assert!(from["text"].as_str().unwrap().contains("max_epochs: 2"));
    // Files outside the repository are refused (their path would reach the trainer's command line)
    let (status, body) = h.call(Method::GET, &format!("/api/experiments/g/b/config-from?file={}", OUTSIDE_FILE.replace('\\', "%5C")), None, true).await;
    assert!(status.is_client_error() && body.to_string().contains("outside the repository"), "{body}");
    let (status, _) = h.call(Method::GET, "/api/experiments/g/b/config-from?file=../../../../etc/hosts", None, true).await;
    assert!(status.is_client_error());
    // Server-owned options can be neither set nor removed by a client
    for patch in [json!({"resume_from": "x.ckpt"}), json!({"EXPMGR_RESUME": "/x.ckpt"}), json!({"resume_from": null})] {
        let (status, body) = h.call(Method::PATCH, "/api/experiments/g/b", Some(json!({"options": patch})), true).await;
        assert!(status.is_client_error() && body.to_string().contains("set by expmgr itself"), "{body}");
    }
    let docs = h.get("/api/experiments/g/b/config-docs").await;
    assert!(docs["trainer.max_epochs"].as_str().unwrap().to_lowercase().contains("epoch"), "{docs}");
    assert_eq!(docs["model.init_args.fail_at_step"], "Raise an exception at this global step (a failing training)");

    // An invalid config is not queued
    h.send(Method::PUT, "/api/experiments/g/b/config", Value::String("trainer: {max_epochs: not-a-number}\n".into())).await;
    let r = h.send(Method::POST, "/api/experiments/g/b/start", json!({})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "failed");
    assert_eq!(h.get("/api/experiments/g/b").await["status"], "draft");

    // Stop a running experiment; queue two more behind it, reorder, unqueue
    let slow = edited.replace("max_epochs: 2", "max_epochs: 50").replace("sleep: 0.0", "sleep: 0.2");
    assert!(slow.contains("sleep: 0.2"), "{slow}");
    for name in ["c", "d", "e"] {
        let r = h.send(Method::POST, "/api/experiments", json!({"name": name, "parent": "g/a"})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        h.send(Method::PUT, &format!("/api/experiments/g/{name}/config"), Value::String(slow.clone())).await;
    }
    h.send(Method::POST, "/api/experiments/g/c/start?validate=0", json!({})).await;
    let c = h.wait_status("g/c", &["running"], 60).await;
    h.send(Method::POST, "/api/experiments/g/d/start?validate=0", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/e/start?validate=0", json!({})).await;
    assert_eq!(h.get("/api/system").await["queue"], json!(["g/d", "g/e"]));
    let (status, _) = h.call(Method::PUT, "/api/queue", Some(json!({"order": ["g/e"]})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    h.send(Method::PUT, "/api/queue", json!({"order": ["g/e", "g/d"]})).await;
    assert_eq!(h.get("/api/system").await["queue"], json!(["g/e", "g/d"]));
    for name in ["d", "e"] {
        assert_eq!(h.send(Method::POST, &format!("/api/experiments/g/{name}/stop"), json!({})).await["result"], "unqueued");
    }
    // Wait for heartbeats, then the progress of the running experiment has a speed and an ETA
    let mut c_now = c;
    for _ in 0..150 {
        c_now = h.get("/api/experiments/g/c").await;
        if c_now["progress"]["eta"].is_number() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(c_now["progress"]["phase"], "training", "{c_now}");
    assert!(c_now["progress"]["eta"].is_number(), "{c_now}");
    let pid = c_now["executor_state"]["pid"].as_i64().unwrap();
    // Detached: not a descendant of the server (survives it, however it is stopped)
    #[cfg(unix)]
    assert_eq!(sh(Path::new("/"), &["ps", "-o", "ppid=", "-p", &pid.to_string()]), "1");
    h.send(Method::POST, "/api/experiments/g/c/stop", json!({})).await;
    let c = h.wait_status("g/c", &["stopped", "failed", "finished"], 120).await;
    assert_eq!(c["status"], "stopped", "{c}");
    assert!(!expmgr::procs::alive(pid));
    assert_eq!(h.get("/api/experiments/g/d").await["status"], "draft");

    // Delete a draft that never ran (without ?run=1): worktree, empty directories and its branch (no commits of its
    // own) go, so the name can be used again
    let (status, _) = h.call(Method::DELETE, "/api/experiments/g/b", None, true).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!h.app.settings.experiment_dir("g/b").exists());
    assert_eq!(sh(repo.path(), &["git", "branch", "--list", "exp/g/b"]), "");
    let (status, _) = h.call(Method::GET, "/api/experiments/g/b", None, true).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "b", "parent": "g/a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    // A leftover branch without commits of its own (e.g. from an older version) is reused
    let (status, _) = h.call(Method::DELETE, "/api/experiments/g/b", None, true).await;
    assert_eq!(status, StatusCode::OK);
    sh(repo.path(), &["git", "branch", "exp/g/b", "main"]);
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "b", "parent": "g/a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert_eq!(h.get("/api/experiments/g/b").await["base_commit"].as_str(), Some(snapshot.as_str()));

    // Delete an experiment that ran, keeping its run: the run directory and the branch with its snapshot stay, and
    // the name is refused (with the reason) instead of overwriting them
    let (status, _) = h.call(Method::DELETE, "/api/experiments/g/c", None, true).await;
    assert_eq!(status, StatusCode::OK);
    assert!(h.app.settings.experiment_dir("g/c").join("run").join("metrics.db").exists());
    assert_eq!(sh(repo.path(), &["git", "branch", "--list", "exp/g/c"]).trim_start_matches(['*', ' ']), "exp/g/c");
    let (status, body) = h.call(Method::POST, "/api/experiments", Some(json!({"group": "g", "name": "c", "parent": "g/a"})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("holds files"), "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_run_is_reported() {
    let repo = project();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "f"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let config = h.get("/api/experiments/g/f/config").await.as_str().unwrap().to_string();
    let failing = config.replace("fail_at_step: -1", "fail_at_step: 3");
    assert!(failing.contains("fail_at_step: 3"), "{failing}");
    h.send(Method::PUT, "/api/experiments/g/f/config", Value::String(failing)).await;
    h.send(Method::POST, "/api/experiments/g/f/start?validate=0", json!({})).await;
    let f = h.wait_status("g/f", &["finished", "failed"], 120).await;
    assert_eq!(f["status"], "failed");
    assert!(f["error"].as_str().unwrap().contains("toy failure"), "{f}");
    assert_eq!(f["progress"]["phase"], "failed");
    // A failed experiment can be edited? No: it ran; fork it instead
    let (status, _) = h.call(Method::POST, "/api/experiments/g/f/start", Some(json!({})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// The event feed for listeners: `expmgr watch --until` (the real binary, over TCP) waits for a failed training and
/// exits with its event; the feed holds the whole run's status changes in order; a long-polling request returns as
/// soon as a matching event happens; `--timeout` gives up with exit code 3
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn events_are_fed_to_listeners() {
    let repo = project();
    let h = harness(repo.path()).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = api::router(h.app.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, service).await.unwrap() });
    let cli = |args: &[&str]| {
        tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"))
            .args(["--url", &url])
            .args(args)
            .env("EXPMGR_TOKEN", &h.token)
            .current_dir(repo.path())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    };

    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "f"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let config = h.get("/api/experiments/g/f/config").await.as_str().unwrap().replace("fail_at_step: -1", "fail_at_step: 3");
    h.send(Method::PUT, "/api/experiments/g/f/config", Value::String(config)).await;
    // From the newest event on (passed explicitly: the listener may connect after the first change)
    let start = h.get("/api/events").await["last"].as_i64().unwrap();
    let watcher = cli(&["watch", "--until", "experiment.finished,experiment.failed", "--experiment", "g/f", "--after", &start.to_string()]);
    h.send(Method::POST, "/api/experiments/g/f/start?validate=0", json!({})).await;
    let out = tokio::time::timeout(Duration::from_secs(120), watcher.wait_with_output()).await.expect("watch did not exit").unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    let lines: Vec<Value> = stdout.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 1, "only the --until kinds are printed: {stdout}");
    assert_eq!((lines[0]["kind"].as_str(), lines[0]["experiment"].as_str()), (Some("experiment.failed"), Some("g/f")));
    assert!(lines[0]["data"]["error"].as_str().unwrap_or("").contains("toy failure"), "{}", lines[0]);

    // The whole run, in order
    let feed = h.get(&format!("/api/events?after={start}&experiment=g/f")).await;
    let kinds: Vec<&str> = feed["events"].as_array().unwrap().iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["experiment.queued", "experiment.preparing", "experiment.running", "experiment.failed"]);
    assert!(feed["last"].as_i64().unwrap() >= feed["events"][3]["id"].as_i64().unwrap());

    // Long polling: the request waits, and returns as soon as the queue is held
    let after = h.get("/api/events").await["last"].as_i64().unwrap();
    let t0 = std::time::Instant::now();
    let poll_path = format!("/api/events?after={after}&kinds=queue.*&wait=30");
    let (poll, _) = tokio::join!(h.get(&poll_path), async {
        tokio::time::sleep(Duration::from_millis(800)).await;
        h.send(Method::POST, "/api/queue/hold", json!({})).await
    });
    assert_eq!(poll["events"][0]["kind"], "queue.held", "{poll}");
    assert!(t0.elapsed() < Duration::from_secs(10), "returned after {:?}", t0.elapsed());
    h.send(Method::DELETE, "/api/queue/hold", json!({})).await;

    // Nothing matching within the timeout: exit code 3
    let idle = cli(&["watch", "--until", "experiment.finished", "--experiment", "g/none", "--timeout", "2"]);
    let out = tokio::time::timeout(Duration::from_secs(30), idle.wait_with_output()).await.unwrap().unwrap();
    assert_eq!(out.status.code(), Some(3), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.stdout.is_empty());
}

/// Other machines: only from allowed networks, only with a paired session (never with the CLI key); pairing only
/// on this machine
#[tokio::test]
async fn devices_pair_and_networks_are_enforced() {
    use axum::extract::ConnectInfo;
    let repo = project();
    let mut s = settings::Settings::new(repo.path()).unwrap();
    s.allow = vec!["192.168.178.0/24".parse().unwrap()];
    let app = App::new(s).unwrap();
    let key = std::fs::read_to_string(app.settings.cli_key_path()).unwrap();
    let router = api::router(app.clone());
    let call = |method: Method, path: &str, from: &str, auth: Option<String>| {
        // POST /login?code=X stands for the form the login page submits
        let (path, form) = match path.split_once("?code=") {
            Some((p, code)) if method == Method::POST => (p.to_string(), Some(format!("code={code}&next=/"))),
            _ => (path.to_string(), None),
        };
        let mut req = Request::builder().method(method).uri(&path);
        if form.is_some() {
            req = req.header("Content-Type", "application/x-www-form-urlencoded");
        }
        if let Some(a) = auth {
            req = req.header("Authorization", format!("Bearer {a}"));
        }
        let mut req = req.header("User-Agent", "Mozilla/5.0 (iPhone) Safari/604.1").body(form.map_or(Body::empty(), Body::from)).unwrap();
        req.extensions_mut().insert(ConnectInfo::<std::net::SocketAddr>(from.parse().unwrap()));
        let r = router.clone();
        async move { r.oneshot(req).await.unwrap() }
    };
    let (mac, phone, stranger) = ("127.0.0.1:50000", "192.168.178.201:50000", "10.1.2.3:50000");
    assert_eq!(call(Method::GET, "/login", stranger, None).await.status(), StatusCode::FORBIDDEN);
    assert_eq!(call(Method::GET, "/api/groups", phone, Some(key.clone())).await.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(call(Method::GET, "/api/groups", mac, Some(key.clone())).await.status(), StatusCode::OK);
    assert_eq!(call(Method::POST, "/api/pair", phone, Some(key.clone())).await.status(), StatusCode::UNAUTHORIZED);
    // Pair the phone: the code from the Mac, redeemed by the phone's browser
    let r = call(Method::POST, "/api/pair", mac, Some(key.clone())).await;
    let p: Value = serde_json::from_slice(&r.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let code = p["code"].as_str().unwrap();
    assert!(p["qr_svg"].as_str().unwrap().starts_with("<?xml"));
    // Opening the link (or a preview fetching it) does not use the code; the page's form does
    assert_eq!(call(Method::GET, &format!("/login?code={code}"), phone, None).await.status(), StatusCode::OK);
    let r = call(Method::POST, &format!("/login?code={code}"), phone, None).await;
    assert_eq!(r.status(), StatusCode::SEE_OTHER);
    let cookie = r.headers()["set-cookie"].to_str().unwrap().to_string();
    let secret = cookie.split(';').next().unwrap().strip_prefix("expmgr_session=").unwrap().to_string();
    assert_eq!(call(Method::GET, "/api/groups", phone, Some(secret.clone())).await.status(), StatusCode::OK);
    // A paired phone cannot pair further devices; the code worked once
    assert_eq!(call(Method::POST, "/api/pair", phone, Some(secret.clone())).await.status(), StatusCode::FORBIDDEN);
    let again = call(Method::POST, &format!("/login?code={code}"), phone, None).await;
    assert_eq!(again.headers()["location"], "/login?failed=invalid");
    let list = app.auth.list();
    let device = list.iter().find(|s| s.kind == "device").unwrap();
    assert_eq!(device.label, "iPhone · Safari");
    app.auth.revoke(&device.id).unwrap();
    assert_eq!(call(Method::GET, "/api/groups", phone, Some(secret)).await.status(), StatusCode::UNAUTHORIZED);
}

/// A preview (`serve --read-only`) next to the real server: it reads, refuses changes but logins, and its login
/// cookie is named after its port, so that logging in there keeps the browser's session of the real server
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_only_preview_refuses_changes() {
    let repo = project();
    let h = harness_tuned(repo.path(), None, |s| {
        s.read_only = true;
        s.bind = "0.0.0.0:8771".into();
    })
    .await;
    assert_eq!(h.get("/api/system").await["read_only"], true);
    assert!(h.get("/api/experiments").await.is_array());
    for (method, path, body) in [
        (Method::POST, "/api/experiments", json!({"group": "g", "name": "a"})),
        (Method::PUT, "/api/queue", json!({"order": []})),
        (Method::POST, "/api/queue/hold", json!({})),
        (Method::POST, "/api/jobs", json!({"kind": "toy.job"})),
        (Method::POST, "/api/reload", json!({})),
    ] {
        let (status, v) = h.call(method.clone(), path, Some(body), true).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}: {v}");
        assert!(v.to_string().contains("read-only preview"), "{v}");
    }
    // The config tree only reads, though it is a POST
    let tree = h.send(Method::POST, "/api/config-tree", json!({"text": "a: 1"})).await;
    assert!(tree["tree"].is_object() || tree["tree"].is_array(), "{tree}");
    // Logging in works: a pairing code, redeemed by the login form, sets a cookie named after the port
    let code = h.send(Method::POST, "/api/pair", json!({"label": "phone"})).await["code"].as_str().unwrap().to_string();
    let req = Request::builder()
        .method(Method::POST)
        .uri("/login")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body(Body::from(format!("code={code}&next=/")))
        .unwrap();
    let r = h.router.clone().oneshot(req).await.unwrap();
    assert_eq!(r.status(), StatusCode::SEE_OTHER);
    let cookie = r.headers()["set-cookie"].to_str().unwrap().to_string();
    assert!(cookie.starts_with("expmgr_session_8771="), "{cookie}");
    let secret = cookie.split(';').next().unwrap().split_once('=').unwrap().1.to_string();
    let req = Request::builder().uri("/api/system").header("Cookie", format!("expmgr_session_8771={secret}")).body(Body::empty()).unwrap();
    assert_eq!(h.router.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);
    // The real server's cookie name is not this server's
    let req = Request::builder().uri("/api/system").header("Cookie", format!("expmgr_session={secret}")).body(Body::empty()).unwrap();
    assert_eq!(h.router.clone().oneshot(req).await.unwrap().status(), StatusCode::UNAUTHORIZED);
}

/// The machine crashes during a training: the server and the training die together. The next server finds the
/// training interrupted, holds the queue, and on "resume" continues the training from its checkpoint (in the same log
/// directory) before the experiment that waited behind it.
#[test]
fn crashed_training_is_resumed_before_the_queue() {
    let repo = project();
    let run = |rt: &tokio::runtime::Runtime| rt.block_on(harness(repo.path()));
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    let h = run(&rt1);
    let (pid, run_dir) = rt1.block_on(async {
        for (name, epochs, sleep) in [("r", 3, "0.3"), ("q", 1, "0.0")] {
            let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name})).await;
            h.wait_done(r["job"].as_i64().unwrap()).await;
            let config = h.get(&format!("/api/experiments/g/{name}/config")).await.as_str().unwrap().to_string();
            let config = config.replace("max_epochs: 1", &format!("max_epochs: {epochs}")).replace("sleep: 0.0", &format!("sleep: {sleep}"));
            h.send(Method::PUT, &format!("/api/experiments/g/{name}/config"), Value::String(config)).await;
        }
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
        let r = h.wait_status("g/r", &["running"], 60).await;
        h.send(Method::POST, "/api/experiments/g/q/start?validate=0", json!({})).await;
        // Until the checkpoint of the first epoch exists
        for _ in 0..600 {
            if !h.get("/api/experiments/g/r/checkpoints").await.as_array().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!(!h.get("/api/experiments/g/r/checkpoints").await.as_array().unwrap().is_empty(), "no checkpoint");
        tokio::time::sleep(Duration::from_millis(1500)).await; // into the second epoch
        (r["executor_state"]["pid"].as_i64().unwrap(), PathBuf::from(r["run_dir"].as_str().unwrap()))
    });
    // The crash: server and training gone at once (nothing records an end)
    drop(h);
    rt1.shutdown_background();
    kill_hard(pid, &run_dir.join("run.log"));
    for _ in 0..100 {
        if !expmgr::procs::alive(pid) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    let h = run(&rt2);
    rt2.block_on(async {
        let r = h.wait_status("g/r", &["interrupted", "failed"], 30).await;
        assert_eq!(r["status"], "interrupted", "{r}");
        let sys = h.get("/api/system").await;
        assert_eq!(sys["queue_hold"]["reason"], "interrupted", "{sys}");
        assert_eq!(sys["queue_hold"]["experiments"], json!(["g/r"]));
        assert_eq!(sys["interrupted"][0]["name"], "g/r");
        assert!(sys["interrupted"][0]["checkpoint"].as_str().unwrap().ends_with(".ckpt"), "{sys}");
        // On hold: the queued experiment does not start
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(h.get("/api/experiments/g/q").await["status"], "queued");

        let released = h.send(Method::DELETE, "/api/queue/hold?resume=1", json!({})).await;
        assert_eq!(released["resumed"][0]["name"], "g/r", "{released}");
        assert_eq!(h.get("/api/system").await["queue_hold"], Value::Null);
        let r = h.wait_status("g/r", &["finished", "failed", "interrupted"], 240).await;
        assert_eq!(r["status"], "finished", "{r}");
        // q waited for the resumed training
        let q = h.get("/api/experiments/g/q").await;
        assert!(q["started"].is_null() || q["started"].as_f64() >= r["ended"].as_f64(), "{q}");
        let q = h.wait_status("g/q", &["finished", "failed"], 120).await;
        assert_eq!(q["status"], "finished", "{q}");
        // Continued in the same log directory, from the checkpoint, every step logged once
        let versions: Vec<_> = std::fs::read_dir(run_dir.join("lightning_logs")).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(versions, vec![std::ffi::OsString::from("version_0")]);
        let events = h.get("/api/experiments/g/r/events").await;
        assert!(events.as_array().unwrap().iter().any(|e| e["kind"] == "resume"), "{events}");
        let scalars = h.get("/api/experiments/g/r/scalars?tags=Loss/sum/train").await;
        let steps: Vec<i64> = scalars["Loss/sum/train"].as_array().unwrap().iter().map(|p| p[0].as_i64().unwrap()).collect();
        let mut unique = steps.clone();
        unique.dedup();
        assert_eq!(steps, unique, "steps logged twice");
        assert_eq!(*steps.last().unwrap(), 23, "3 epochs x 8 steps, logged every second step");
        assert!(r["options"].get("resume_from").is_none(), "the resume is used once");
    });
    drop(h);
    rt2.shutdown_background();
}

/// Housekeeping: delete point cloud frames, ledgers and empty groups; storage per experiment; remove an imported
/// TensorBoard run (not imported again, restorable) and delete one with its files
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn housekeeping() {
    let repo = project();
    // A legacy TensorBoard run next to the experiments (training_logs/<run>/lightning_logs/version_0)
    let python = std::env::var("EXPMGR_TEST_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|_| settings::main_checkout(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap().join(".venv/bin/python"));
    let legacy = repo.path().join("training_logs/old-run");
    let script = format!(
        "from torch.utils.tensorboard import SummaryWriter\nw = SummaryWriter({:?})\nfor s in range(3): w.add_scalar('Loss/sum/train', 1.0 / (s + 1), s)\nw.close()\n",
        legacy.join("lightning_logs/version_0").display().to_string()
    );
    sh(repo.path(), &[python.to_str().unwrap(), "-c", &script]);
    std::fs::write(legacy.join("lightning_logs/version_0/last.ckpt"), vec![0u8; 1000]).unwrap();
    let h = harness(repo.path()).await;
    h.app.import(None, false).await.unwrap();
    let runs = h.get("/api/experiments").await;
    let old = runs.as_array().unwrap().iter().find(|e| e["run_dir"].as_str().is_some_and(|d| d.ends_with("old-run"))).cloned().expect("imported");
    let old_name = old["name"].as_str().unwrap().to_string();
    // Two imports of the same run at once run one after the other and leave a complete store (361cdde: they left an
    // empty one)
    let (first, second) = tokio::join!(h.app.import(None, false), h.app.import(None, false));
    (first.unwrap(), second.unwrap());
    let store = rusqlite::Connection::open(old["metrics_db"].as_str().unwrap()).unwrap();
    let n: i64 = store.query_row("SELECT COUNT(*) FROM scalars", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 3);
    // Closed: Windows does not delete an open file (the store is deleted below)
    drop(store);

    // A finished experiment with a point cloud and a ledger
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "hk", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/hk/a/start?validate=0", json!({})).await;
    let a = h.wait_status("hk/a", &["finished", "failed"], 120).await;
    assert_eq!(a["status"], "finished", "{a}");
    let run = PathBuf::from(a["run_dir"].as_str().unwrap());
    let store = rusqlite::Connection::open(run.join("metrics.db")).unwrap();
    for (tag, step) in [("val/0", 8), ("val/0", 16), ("val/1", 16)] {
        store.execute("INSERT INTO pointclouds (tag, step, epoch, wall_time, source, sample, n_points, meta, points, boxes) VALUES (?, ?, 0, 0, 'val', NULL, 0, '{}', x'', '{}')", rusqlite::params![tag, step]).unwrap();
    }
    let frames = h.get("/api/experiments/hk/a/pointclouds").await;
    let id = frames.as_array().unwrap().iter().find(|f| f["tag"] == "val/1").unwrap()["id"].as_i64().unwrap();
    assert_eq!(h.send(Method::DELETE, &format!("/api/experiments/hk/a/pointclouds/{id}"), json!({})).await["deleted"], 1);
    assert_eq!(h.send(Method::DELETE, "/api/experiments/hk/a/pointclouds?tag=val/0", json!({})).await["deleted"], 2);
    assert!(h.get("/api/experiments/hk/a/pointclouds").await.as_array().unwrap().is_empty());
    std::fs::create_dir_all(run.join("ledgers")).unwrap();
    let ledger = rusqlite::Connection::open(run.join("ledgers/last-val-10-1.db")).unwrap();
    ledger.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL); INSERT INTO meta VALUES ('created', '1');").unwrap();
    drop(ledger);
    assert_eq!(h.get("/api/ledgers").await.as_array().unwrap().len(), 1);
    let (status, _) = h.call(Method::DELETE, "/api/experiments/hk/a/ledgers/..%2Fmetrics.db", None, true).await;
    assert!(status.is_client_error());
    h.send(Method::DELETE, "/api/experiments/hk/a/ledgers/last-val-10-1.db", json!({})).await;
    assert!(h.get("/api/ledgers").await.as_array().unwrap().is_empty());
    assert!(run.join("metrics.db").exists());

    // Storage: sizes per experiment, largest first. An imported run names a shared code directory (the code chosen
    // for its renders), which is not its own and does not count (be3d053)
    h.app.db().update(&old_name, &[("worktree", rusqlite::types::Value::Text(repo.path().display().to_string()))]).unwrap();
    let st = h.get("/api/storage").await;
    let rows = st["experiments"].as_array().unwrap();
    let a_row = rows.iter().find(|r| r["name"] == "hk/a").unwrap();
    assert!(a_row["run"].as_u64().unwrap() > 0 && a_row["n_checkpoints"].as_u64().unwrap() >= 1, "{a_row}");
    let old_row = rows.iter().find(|r| r["name"] == old_name.as_str()).unwrap();
    assert_eq!((old_row["checkpoints"].as_u64(), old_row["deletable_files"].as_bool()), (Some(1000), Some(true)), "{old_row}");
    assert_eq!(old_row["worktree"], 0, "{old_row}");
    assert_eq!(old_row["total"].as_u64(), Some(old_row["run"].as_u64().unwrap() + old_row["store"].as_u64().unwrap()));
    assert!(rows.windows(2).all(|w| w[0]["total"].as_u64() >= w[1]["total"].as_u64()));

    // Groups: deleted only when empty
    h.send(Method::POST, "/api/groups", json!({"name": "empty"})).await;
    let (status, _) = h.call(Method::DELETE, "/api/groups/hk", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    h.send(Method::DELETE, "/api/groups/empty", json!({})).await;
    assert!(!h.get("/api/groups").await.as_array().unwrap().iter().any(|g| g["name"] == "empty"));

    // An imported run removed without its files: not imported again; restorable
    h.send(Method::DELETE, &format!("/api/experiments/{old_name}"), json!({})).await;
    assert!(legacy.join("lightning_logs").is_dir(), "files kept");
    h.app.import(None, false).await.unwrap();
    assert!(!h.get("/api/experiments").await.as_array().unwrap().iter().any(|e| e["name"] == old_name.as_str()));
    assert_eq!(h.get("/api/storage").await["ignored_runs"], json!(["old-run"]));
    h.send(Method::DELETE, "/api/ignored-runs/old-run", json!({})).await;
    assert!(h.get("/api/experiments").await.as_array().unwrap().iter().any(|e| e["name"] == old_name.as_str()));
    // ... and deleted with its files
    h.send(Method::DELETE, &format!("/api/experiments/{old_name}?run=1"), json!({})).await;
    assert!(!legacy.exists());
}

/// Hosts through the API: a PATCH changes only what it names (null clears), a missing host names the command that
/// adds it, and a check of an unreachable host fails with the ssh fix and keeps the error as the host's status
#[tokio::test]
async fn hosts_api() {
    let ssh = std::process::Command::new("ssh").arg("-V").output();
    assert!(ssh.is_ok(), "hosts_api needs an ssh client on PATH (e.g. the openssh-client package)");
    let repo = project();
    let h = harness(repo.path()).await;
    // `.invalid` never resolves (RFC 6761): ssh exits 255 at once on every OS, also where `ssh localhost` works
    let gone = "expmgr-test.invalid";
    h.send(Method::POST, "/api/hosts", json!({"alias": gone, "workdir": "/nvme/expmgr", "gpus": 4})).await;
    let (status, v) = h.call(Method::POST, "/api/hosts", Some(json!({"alias": gone, "workdir": "/x"})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("expmgr host set expmgr-test.invalid"), "{v}");
    let host = h.send(Method::PATCH, &format!("/api/hosts/{gone}"), json!({"gpus": 2})).await;
    assert_eq!((host["workdir"].as_str(), host["gpus"].as_i64()), (Some("/nvme/expmgr"), Some(2)));
    let host = h.send(Method::PATCH, &format!("/api/hosts/{gone}"), json!({"workdir": "/w"})).await;
    assert_eq!((host["workdir"].as_str(), host["gpus"].as_i64()), (Some("/w"), Some(2)));
    let host = h.send(Method::PATCH, &format!("/api/hosts/{gone}"), json!({"gpus": null})).await;
    assert!(host["gpus"].is_null(), "{host}");
    let (status, v) = h.call(Method::POST, "/api/hosts/other/check", None, true).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    assert!(v["error"].as_str().unwrap().contains("expmgr host add other"), "{v}");

    let (status, v) = h.call(Method::POST, &format!("/api/hosts/{gone}/check"), None, true).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{v}");
    assert!(v["error"].as_str().unwrap().contains("~/.ssh/config"), "{v}");
    let hosts = h.get("/api/hosts").await;
    let stored = hosts[0]["last_status"]["error"].as_str().unwrap_or_default();
    assert!(stored.contains(&format!("ssh {gone} failed")) && hosts[0]["last_seen"].is_null(), "{hosts}");

    h.send(Method::DELETE, &format!("/api/hosts/{gone}"), json!({})).await;
    assert_eq!(h.get("/api/hosts").await, json!([]));
}

/// The web UI's view settings of an experiment: stored whole per experiment, behind the same auth as the rest of the
/// API, moved with an imported run to another group and deleted with the experiment
#[tokio::test]
async fn view_settings_per_experiment() {
    let repo = project();
    let h = harness(repo.path()).await;
    let (a, b) = {
        let db = h.app.db();
        let run = |r: &str| repo.path().join("training_logs").join(r).display().to_string();
        let a = db.upsert_imported("vs-a", &run("vs-a"), &format!("{}/metrics.db", run("vs-a"))).unwrap();
        let b = db.upsert_imported("vs-b", &run("vs-b"), &format!("{}/metrics.db", run("vs-b"))).unwrap();
        (a, b)
    };
    let view = |id: &str| format!("/api/experiments/{id}/view");
    assert_eq!(h.get(&view(&a)).await, json!({}));
    // Keys the server does not know are kept as they are
    let settings = json!({"compare": [b.clone()], "robust": false, "smooth": 0.3, "x": "step", "log": {"Loss/sum": true}, "future": {"k": [1, 2]}});
    h.send(Method::PUT, &view(&a), settings.clone()).await;
    assert_eq!(h.get(&view(&a)).await, settings);
    assert_eq!(h.get(&view(&b)).await, json!({}));
    // The whole object is replaced: the last write wins
    h.send(Method::PUT, &view(&b), json!({"x": "epoch"})).await;
    h.send(Method::PUT, &view(&a), json!({"robust": true})).await;
    assert_eq!(h.get(&view(&a)).await, json!({"robust": true}));
    assert_eq!(h.get(&view(&b)).await, json!({"x": "epoch"}));
    // Objects only, of experiments that exist, with a key
    let (status, _) = h.call(Method::PUT, &view(&a), Some(json!([1])), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = h.call(Method::PUT, "/api/experiments/vs/nope/view", Some(json!({})), true).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = h.call(Method::GET, "/api/experiments/vs/nope/view", None, true).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    for method in [Method::GET, Method::PUT] {
        let (status, _) = h.call(method, &view(&a), Some(json!({"x": "step"})), false).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
    assert_eq!(h.get(&view(&a)).await, json!({"robust": true}));
    // Moved with the run to another group
    let moved = h.send(Method::PATCH, &format!("/api/experiments/{a}"), json!({"group": "other"})).await["id"].as_str().unwrap().to_string();
    assert_eq!(moved, "other/vs-a");
    assert_eq!(h.get(&view(&moved)).await, json!({"robust": true}));
    // Deleted with the experiment: a run imported again under the same name starts without settings
    h.send(Method::DELETE, &format!("/api/experiments/{moved}"), json!({})).await;
    assert_eq!(h.call(Method::GET, &view(&moved), None, true).await.0, StatusCode::NOT_FOUND);
    h.app.db().upsert_imported("vs-a", "/elsewhere/vs-a", "/elsewhere/vs-a/metrics.db").unwrap();
    h.app.db().regroup_imported("vs/vs-a", "other").unwrap();
    assert_eq!(h.get(&view(&moved)).await, json!({}));
    assert_eq!(h.get(&view(&b)).await, json!({"x": "epoch"}));
}

/// The API compares a run with its group's baseline at the last epoch both have a value for, in the list and alone, and
/// keeps the run's own last value; an archived baseline is still the baseline
#[tokio::test]
async fn runs_are_compared_with_the_baseline_at_a_common_epoch() {
    let repo = project();
    let h = harness(repo.path()).await;
    let base = imported_run(&h, "cmp", "base", 10, &[(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4)]);
    let short = imported_run(&h, "cmp", "short", 5, &[(0, 0.15), (1, 0.25)]);
    let apart = imported_run(&h, "cmp", "apart", 10, &[(7, 0.9)]);
    let score = |e: &Value| e["summary"]["score"].clone();
    assert_eq!(score(&h.get(&format!("/api/experiments/{short}")).await), json!({"last": 0.25, "best": 0.25, "n": 2}), "no baseline yet");

    h.send(Method::PATCH, "/api/groups/cmp", json!({"baseline": base})).await;
    for archived in [false, true] {
        h.send(Method::PATCH, &format!("/api/experiments/{base}"), json!({"archived": archived})).await;
        let list = h.get("/api/experiments").await;
        let listed = |id: &str| list.as_array().unwrap().iter().find(|e| e["name"] == id).cloned();
        let shown = score(&listed(&short).unwrap());
        assert_eq!(shown["vs_baseline"], json!({"epoch": 1, "value": 0.25, "baseline": 0.2}));
        assert_eq!(score(&h.get(&format!("/api/experiments/{short}")).await), shown);
        let reason = score(&listed(&apart).unwrap())["vs_baseline"]["reason"].clone();
        assert_eq!(reason, "there is no epoch in which both runs have a value");
        assert_eq!(listed(&base).is_none(), archived);
        assert!(score(&h.get(&format!("/api/experiments/{base}")).await).get("vs_baseline").is_none());
    }
}

/// Jobs of the toy project: inline scripts (literal braces doubled), a check that replaces the command, a slot of one
const TOY_JOBS: &str = r#"
[[jobs]]
kind = "toy.py"
title = "Run a Python snippet"
slot = "analysis"
argv = ["{python}", "-c", "{param.script}"]
out = "out"
produces = "toy/v1"
[[jobs.params]]
name = "script"
type = "string"

[[jobs]]
kind = "toy.sh"
argv = ["/bin/sh", "-c", "{param.script}"]
kill_after_s = 1
[[jobs.params]]
name = "script"
type = "string"

[[jobs]]
kind = "toy.progress"
argv = ["/bin/sh", "-c", "echo '{{\"done\": 2, \"total\": 4, \"unit\": \"frames\"}}' >\"$EXPMGR_PROGRESS\"; sleep {param.secs}; echo '{{\"n\": {param.n}, \"job\": '$EXPMGR_JOB_ID'}}' >\"$EXPMGR_RESULT\"; echo hello {param.n}"]
slot = "data"
writes = ["{repo}/data"]
[[jobs.params]]
name = "n"
type = "int"
min = 1
[[jobs.params]]
name = "secs"
type = "float"
default = 1.5

[[jobs]]
kind = "toy.checked"
scope = "experiment"
argv = ["/bin/sh", "-c", "echo template"]
check = ["/bin/sh", "{repo}/check.sh", "{experiment}"]
[[jobs.params]]
name = "n"
type = "int"
"#;

/// The toy project's analysis jobs, started by the ledger and render routes through the data type they produce
const TOY_ANALYSIS: &str = r#"
[[jobs]]
kind = "toy.ledger"
scope = "checkpoint"
slot = "analysis"
produces = "ledger/v1"
out = "{run_dir}/ledgers/{ckpt_stem}-{param.frames}.db"
argv = ["/bin/sh", "-c", "echo '{{\"done\": 0, \"total\": {param.frames}, \"unit\": \"frames\"}}' >\"$EXPMGR_PROGRESS\"; echo {param.split} {param.probes} {experiment} >\"{out}\""]
[[jobs.params]]
name = "split"
type = "enum"
choices = ["val", "train"]
default = "val"
[[jobs.params]]
name = "frames"
type = "int"
min = 10
default = 600
[[jobs.params]]
name = "probes"
type = "bool"
default = true

[[jobs]]
kind = "toy.render"
scope = "checkpoint"
produces = "frames/v1"
argv = ["/bin/sh", "-c", "echo {param.indices}/{param.split} >\"{metrics_db}.rendered\""]
[[jobs.params]]
name = "indices"
type = "string"
pattern = "[0-9 ,]*"
[[jobs.params]]
name = "split"
type = "enum"
choices = ["val", "train"]
"#;

/// Analysis jobs that run a module of the project
const TOY_MODULE_ANALYSIS: &str = r#"
[[jobs]]
kind = "toy.ledger"
scope = "checkpoint"
produces = "ledger/v1"
argv = ["{python}", "-m", "toy_project.analysis"]
[[jobs]]
kind = "toy.render"
scope = "checkpoint"
produces = "frames/v1"
argv = ["{python}", "-m", "toy_project.analysis"]
"#;

/// The check of toy.checked: refuses n = 0, else replaces the command (and says what it writes)
const TOY_CHECK: &str = r#"case "$(cat "$2")" in
  *'"n":0'*) echo '{"ok": false, "errors": ["n must not be 0"]}' ;;
  *) echo '{"ok": true, "argv": ["/bin/sh", "-c", "echo replaced for '"$1"'"], "writes": ["/tmp/toy"], "warnings": ["w"]}' ;;
esac
"#;

/// The toy project with its jobs
fn job_project() -> tempfile::TempDir {
    let repo = project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}")).unwrap();
    std::fs::write(repo.path().join("check.sh"), TOY_CHECK).unwrap();
    repo
}

async fn run_job(h: &Harness, kind: &str, params: Value) -> i64 {
    h.send(Method::POST, "/api/jobs", json!({"kind": kind, "params": params})).await["job"].as_i64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_are_cancelled() {
    let repo = job_project();
    let h = harness(repo.path()).await;
    let marker = repo.path().join("child.pid");
    let partial = repo.path().join("out.partial");
    std::fs::write(&partial, "half a ledger").unwrap();
    // A job with a worker process of its own (like a DataLoader worker), both sleeping
    let script = format!(
        "import os, subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n\
         open({:?}, 'w').write(str(p.pid))\ntime.sleep(120)\n",
        marker.display().to_string()
    );
    let running = run_job(&h, "toy.py", json!({"script": script})).await;
    // A second one waits for the slot
    let waiting = run_job(&h, "toy.py", json!({"script": "print('ran')"})).await;
    wait_until("the worker runs", async || marker.exists() && !std::fs::read_to_string(&marker).unwrap().is_empty()).await;
    let child: i64 = std::fs::read_to_string(&marker).unwrap().trim().parse().unwrap();
    let job = h.get(&format!("/api/jobs/{waiting}")).await;
    assert_eq!((job["status"].as_str(), &job["progress"]["started"]), (Some("running"), &Value::Null), "{job}");

    // Cancelling the waiting one ends it at once, without running it
    assert_eq!(h.send(Method::POST, &format!("/api/jobs/{waiting}/cancel"), json!({})).await["status"], "cancelled");
    assert_eq!(h.get(&format!("/api/jobs/{waiting}")).await["status"], "cancelled");
    // The running one is stopped with its worker, its partial file removed
    let t0 = std::time::Instant::now();
    assert_eq!(h.send(Method::POST, &format!("/api/jobs/{running}/cancel"), json!({})).await["status"], "stopping");
    let job = h.wait_job(running).await;
    assert_eq!(job["status"], "cancelled", "{job}");
    assert!(t0.elapsed() < Duration::from_secs(10));
    wait_until("the worker is killed", async || !expmgr::procs::alive(child)).await;
    assert!(!partial.exists());
    // The waiting job never ran, even though the slot is free now
    tokio::time::sleep(Duration::from_millis(500)).await;
    let job = h.get(&format!("/api/jobs/{waiting}")).await;
    assert_eq!(job["status"], "cancelled");
    assert!(!job["log"].as_str().unwrap_or("").contains("ran"), "{job}");
    // A finished job cannot be cancelled
    let (status, _) = h.call(Method::POST, &format!("/api/jobs/{running}/cancel"), None, true).await;
    assert_eq!(status, StatusCode::CONFLICT);
}

/// One job whose end cannot be recorded (here: the DB refuses it) does not stop the tick: the other jobs still end
/// and start (T5, R4). The failure is injected with a trigger, the way a locked or corrupt row would behave
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_job_tick_goes_on_past_a_failing_job() {
    let repo = job_project();
    let h = harness(repo.path()).await;
    let conn = rusqlite::Connection::open(h.app.settings.db_path()).unwrap();
    conn.execute_batch(
        "CREATE TRIGGER broken BEFORE UPDATE OF status ON jobs WHEN NEW.kind = 'toy.sh' AND NEW.status != 'running'
         BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
    )
    .unwrap();
    let stuck = run_job(&h, "toy.sh", json!({"script": "exit 0"})).await;
    let first = run_job(&h, "toy.progress", json!({"n": 1, "secs": 0.2})).await;
    h.wait_done(first).await;
    // The data slot is free again: the next job starts and ends, while the broken one is retried every tick
    let second = run_job(&h, "toy.progress", json!({"n": 2, "secs": 0.2})).await;
    let job = h.wait_job(second).await;
    assert_eq!((job["status"].as_str(), job["result"]["n"].as_i64()), (Some("done"), Some(2)), "{job}");
    assert_eq!(h.get(&format!("/api/jobs/{stuck}")).await["status"], "running");
    // Repaired, it ends on the next tick
    conn.execute_batch("DROP TRIGGER broken;").unwrap();
    h.wait_done(stuck).await;
}

/// The API routes of the router, as (method, path), read from its source
fn api_routes() -> std::collections::BTreeSet<(String, String)> {
    let src = include_str!("../src/api/mod.rs");
    let api = &src[src.find("let api = Router::new()").unwrap()..];
    let api = &api[..api.find(".layer(").unwrap()];
    let mut routes = std::collections::BTreeSet::new();
    for line in api.lines().map(str::trim).filter(|l| l.starts_with(".route(\"")) {
        let path = line[8..].split('"').next().unwrap();
        for method in ["get", "post", "put", "patch", "delete"] {
            let call = format!("{method}(");
            if line.match_indices(&call).any(|(i, _)| !line[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_')) {
                routes.insert((method.to_uppercase(), path.to_string()));
            }
        }
    }
    routes
}

/// The routes the README's HTTP API table documents
fn documented_routes() -> std::collections::BTreeSet<(String, String)> {
    let readme = include_str!("../README.md");
    let table = &readme[readme.find("## HTTP API").unwrap()..readme.find("## Layout").unwrap()];
    let mut routes = std::collections::BTreeSet::new();
    for row in table.lines().filter(|l| l.starts_with("| ") && l.contains("| `/")) {
        let cells: Vec<&str> = row.split('|').map(str::trim).collect();
        let path = cells[2].trim_matches('`');
        for method in cells[1].split(',') {
            routes.insert((method.trim().to_string(), path.to_string()));
        }
    }
    routes
}

/// Y3, T9 for the API: the README documents exactly the routes the router serves; every route refuses a request
/// without credentials; with them, no route fails with a server error on a draft, and the experiment routes answer
/// 404 for an unknown experiment
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_api_route_is_documented_and_guarded() {
    let routes = api_routes();
    assert!(routes.len() > 50, "{routes:?}");
    let documented = documented_routes();
    let missing: Vec<_> = routes.difference(&documented).collect();
    let stale: Vec<_> = documented.difference(&routes).collect();
    assert!(missing.is_empty() && stale.is_empty(), "undocumented: {missing:?}\ndocumented but not served: {stale:?}");

    let repo = job_project();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let fill = |path: &str, experiment: &str| {
        path.replace("{group}/{name}", experiment)
            .replace("{id}", "1")
            .replace("{file}", "x.db")
            .replace("{idx}", "0")
            .replace("{family}/{version}", "f/v")
            .replace("{run}", "r")
            .replace("{kind}", "toy.py")
            .replace("{group}", "g")
            + if path.ends_with("/scalars") { "?tags=x" } else { "" }
    };
    let mut not_found = vec![];
    for (method, path) in &routes {
        let m = Method::from_bytes(method.as_bytes()).unwrap();
        let url = format!("/api{}", fill(path, "g/a"));
        let (status, body) = h.call(m.clone(), &url, None, false).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {url} without credentials: {body}");
        if method == "GET" {
            let (status, body) = h.call(m.clone(), &url, None, true).await;
            assert!(!status.is_server_error(), "{method} {url}: {status} {body}");
            if path.starts_with("/experiments/{group}/{name}") {
                let url = format!("/api{}", fill(path, "g/nothing"));
                let (status, body) = h.call(m, &url, None, true).await;
                if status != StatusCode::NOT_FOUND {
                    not_found.push(format!("{method} {url}: {status} {body}"));
                }
            }
        }
    }
    assert!(not_found.is_empty(), "unknown experiment not refused with 404:\n{}", not_found.join("\n"));
}

/// SIGTERM goes to the job's process alone (it stops at a safe point, exit code 3); one that ignores it is killed with
/// its group after kill_after_s; exit code 3 alone means cancelled
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[cfg_attr(windows, ignore = "the fake job traps POSIX signals in sh; Windows' cancel is covered by jobs_are_cancelled")]
async fn cancel_signals_the_process_then_kills_the_group() {
    let repo = job_project();
    let h = harness(repo.path()).await;
    let started = repo.path().join("started");
    let worker = repo.path().join("worker");
    // The process traps TERM and exits 3; its worker would die from a TERM to the group, but must not get one
    let script = format!(
        "sh -c 'trap \"\" INT; trap \"echo worker got TERM >{w}; exit 9\" TERM; sleep 30 & wait $!' & echo $! >{w}.pid; \
         trap 'sleep 0.3; echo safe point; exit 3' TERM; touch {s}; sleep 30 & wait $!",
        w = fwd(&worker),
        s = fwd(&started)
    );
    let id = run_job(&h, "toy.sh", json!({"script": script})).await;
    wait_until("it runs", async || started.exists()).await;
    assert_eq!(h.send(Method::POST, &format!("/api/jobs/{id}/cancel"), json!({})).await["status"], "stopping");
    let job = h.wait_job(id).await;
    assert_eq!(job["status"], "cancelled", "{job}");
    assert!(job["log"].as_str().unwrap().contains("safe point"), "{job}");
    assert!(!worker.exists(), "the worker got TERM");
    // The worker that outlived the process is killed with the group
    let wpid: i64 = std::fs::read_to_string(format!("{}.pid", worker.display())).unwrap().trim().parse().unwrap();
    wait_until("the worker is killed", async || !expmgr::procs::alive(wpid)).await;

    // Ignores TERM: SIGKILL after kill_after_s (1 s)
    let _ = std::fs::remove_file(&started);
    let id = run_job(&h, "toy.sh", json!({"script": format!("trap '' TERM; touch {}; sleep 30", fwd(&started))})).await;
    wait_until("it runs", async || started.exists()).await;
    let t0 = std::time::Instant::now();
    h.send(Method::POST, &format!("/api/jobs/{id}/cancel"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(h.get(&format!("/api/jobs/{id}")).await["status"], "running", "TERM is ignored");
    let job = h.wait_job(id).await;
    assert_eq!(job["status"], "cancelled", "{job}");
    assert!(t0.elapsed() >= Duration::from_secs(1) && t0.elapsed() < Duration::from_secs(8), "{:?}", t0.elapsed());

    let id = run_job(&h, "toy.sh", json!({"script": "exit 3"})).await;
    assert_eq!(h.wait_job(id).await["status"], "cancelled");
    let id = run_job(&h, "toy.sh", json!({"script": "echo bad; exit 4"})).await;
    let job = h.wait_job(id).await;
    assert_eq!(job["status"], "failed");
    assert!(job["log"].as_str().unwrap().contains("bad\n\n(exit code 4)"), "{job}");
}

/// Progress, result and log of a manifest job; parameters are validated; a check refuses or replaces the command
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn manifest_jobs_report_progress_and_results() {
    let repo = job_project();
    let h = harness(repo.path()).await;
    let kinds = h.get("/api/job-kinds").await;
    assert_eq!(kinds.as_array().unwrap().len(), 4);
    assert_eq!((kinds[0]["kind"].as_str(), kinds[0]["produces"].as_str()), (Some("toy.py"), Some("toy/v1")));
    assert_eq!(h.get("/api/system").await["project"]["slots"], json!({"analysis": 1, "data": 1, "meta": 1}));

    // Parameters: checked without running
    let r = h.send(Method::POST, "/api/job-kinds/toy.progress/check", json!({"params": {"n": 0, "x": 1}})).await;
    assert_eq!(r["ok"], false);
    assert_eq!(r["errors"].to_string(), json!(["x: no such parameter; n: at least 1"]).to_string(), "{r}");
    let r = h.send(Method::POST, "/api/job-kinds/toy.progress/check", json!({"params": {"n": "2"}})).await;
    assert_eq!((r["ok"].as_bool(), r["writes"][0].as_str()), (Some(true), Some(format!("{}/data", expmgr::files::canonicalize(repo.path()).unwrap().display()).as_str())), "{r}");
    let (status, body) = h.call(Method::POST, "/api/jobs", Some(json!({"kind": "toy.progress", "params": {}})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, _) = h.call(Method::POST, "/api/jobs", Some(json!({"kind": "nope"})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let id = run_job(&h, "toy.progress", json!({"n": 7})).await;
    let mut seen = Value::Null;
    wait_until("progress", async || {
        seen = h.get(&format!("/api/jobs/{id}")).await;
        seen["progress"]["done"] == 2
    })
    .await;
    let p = &seen["progress"];
    assert_eq!((p["total"].as_i64(), p["unit"].as_str()), (Some(4), Some("frames")), "{seen}");
    assert!(p["started"].as_f64().is_some() && p["eta"].as_f64().is_some() && p["seconds_per_unit"].as_f64().is_some(), "{seen}");
    assert_eq!(seen["slot"], "data");
    assert_eq!(seen["spec"]["writes"], json!([format!("{}/data", expmgr::files::canonicalize(repo.path()).unwrap().display())]));
    let job = h.wait_job(id).await;
    assert_eq!(job["status"], "done", "{job}");
    assert_eq!(job["result"], json!({"n": 7, "job": id}));
    assert_eq!(job["params"], json!({"n": 7, "secs": 1.5}));
    assert!(job["log"].as_str().unwrap().ends_with("hello 7\n"), "{job}");
    let log = h.get(&format!("/api/jobs/{id}/log?tail=8")).await;
    assert_eq!(log["text"], "hello 7\n");

    // The check runs with the parameters (and the experiment); it refuses, or replaces the command
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "c"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let r = h.send(Method::POST, "/api/job-kinds/toy.checked/check", json!({"experiment": "g/c", "params": {"n": 0}})).await;
    assert_eq!((r["ok"].as_bool(), r["errors"][0].as_str()), (Some(false), Some("n must not be 0")), "{r}");
    let r = h.send(Method::POST, "/api/job-kinds/toy.checked/check", json!({"params": {"n": 1}})).await;
    assert_eq!(r["ok"], false, "an experiment job needs its experiment: {r}");
    let (status, body) = h.call(Method::POST, "/api/jobs", Some(json!({"kind": "toy.checked", "experiment": "g/c", "params": {"n": 0}})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("n must not be 0"), "{body}");
    let id = h.send(Method::POST, "/api/jobs", json!({"kind": "toy.checked", "experiment": "g/c", "params": {"n": 1}})).await["job"].as_i64().unwrap();
    let job = h.wait_job(id).await;
    assert_eq!((job["status"].as_str(), job["experiment"].as_str()), (Some("done"), Some("g/c")), "{job}");
    assert!(job["log"].as_str().unwrap().contains("replaced for g/c\n") && !job["log"].as_str().unwrap().contains("template"), "{job}");
    let spec = &h.get(&format!("/api/jobs/{id}")).await["spec"];
    assert_eq!((spec["writes"].clone(), spec["warnings"].clone()), (json!(["/tmp/toy"]), json!(["w"])));
    assert_eq!(spec["cwd"], h.get("/api/experiments/g/c").await["worktree"]);

}

/// The ledger and render routes (UI buttons, `expmgr ledger` / `expmgr render`) start the manifest's jobs that
/// produce ledger/v1 and frames/v1, with the parameters of the request and the job's defaults
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn analysis_routes_start_the_producing_jobs() {
    let repo = job_project();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "c"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let e = h.get("/api/experiments/g/c").await;
    let run_dir = PathBuf::from(e["run_dir"].as_str().unwrap());
    std::fs::create_dir_all(run_dir.join("ckpts")).unwrap();
    std::fs::write(run_dir.join("ckpts/last.ckpt"), "not a checkpoint").unwrap();

    // Without a producer in the manifest, the routes say which entry is missing
    let (status, body) = h.call(Method::POST, "/api/experiments/g/c/ledgers", Some(json!({"ckpt": "ckpts/last.ckpt"})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("produces ledger/v1"), "{body}");

    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{TOY_ANALYSIS}")).unwrap();
    portable_shell(repo.path());
    h.send(Method::POST, "/api/reload", json!({})).await;
    let id = h.send(Method::POST, "/api/experiments/g/c/ledgers", json!({"ckpt": "ckpts/last.ckpt", "frames": 10})).await["job"].as_i64().unwrap();
    let job = h.get(&format!("/api/jobs/{id}")).await;
    assert_eq!((job["kind"].as_str(), job["slot"].as_str(), job["detached"].as_bool()), (Some("toy.ledger"), Some("analysis"), Some(true)), "{job}");
    assert_eq!(job["params"], json!({"split": "val", "frames": 10, "probes": true}));
    h.wait_done(id).await;
    let ledger = run_dir.join("ledgers/last-10.db");
    assert_eq!(std::fs::read_to_string(&ledger).unwrap().trim(), "val true g/c");
    let (status, body) = h.call(Method::POST, "/api/experiments/g/c/ledgers", Some(json!({"ckpt": "ckpts/last.ckpt", "frames": 5})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("frames: at least 10"), "{body}");

    let id = h.send(Method::POST, "/api/experiments/g/c/render", json!({"ckpt": "ckpts/last.ckpt", "indices": " 3, 7 "})).await["job"].as_i64().unwrap();
    h.wait_done(id).await;
    let rendered = format!("{}.rendered", e["metrics_db"].as_str().unwrap());
    assert_eq!(std::fs::read_to_string(rendered).unwrap().trim(), "3, 7/val");
    let (status, body) = h.call(Method::POST, "/api/experiments/g/c/render", Some(json!({"ckpt": "ckpts/last.ckpt", "indices": "x"})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("indices"), "{body}");
}

/// A pre-start hook (locks, disk space) holds a job whose slot is free, with its reason, until it says go
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pre_start_hook_holds_a_job() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let repo = job_project();
    let h = harness(repo.path()).await;
    let open = Arc::new(AtomicBool::new(false));
    let seen = Arc::new(std::sync::Mutex::new(vec![]));
    let (o, s) = (open.clone(), seen.clone());
    h.app.add_pre_start_hook(Arc::new(move |spec, _others| {
        s.lock().unwrap().push(spec.writes.clone());
        if o.load(Ordering::SeqCst) { expmgr::jobs::Gate::Go } else { expmgr::jobs::Gate::Wait("data is locked".into()) }
    }));
    let id = run_job(&h, "toy.progress", json!({"n": 1, "secs": 0})).await;
    wait_until("it waits", async || h.get(&format!("/api/jobs/{id}")).await["progress"]["waiting"] == "data is locked").await;
    assert_eq!(seen.lock().unwrap()[0], [format!("{}/data", expmgr::files::canonicalize(repo.path()).unwrap().display())]);
    open.store(true, Ordering::SeqCst);
    h.wait_done(id).await;
}

/// Jobs outlive the server: a new one on the same database adopts the running job (and finishes it) and starts the
/// one that waited for the slot; a job whose process vanished without an exit code is lost
#[test]
fn jobs_survive_a_restart() {
    let repo = job_project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (first, second, lost) = rt1.block_on(async {
        let first = run_job(&h, "toy.progress", json!({"n": 1, "secs": 3})).await;
        let second = run_job(&h, "toy.progress", json!({"n": 2, "secs": 0})).await;
        let lost = run_job(&h, "toy.sh", json!({"script": "sleep 30"})).await;
        wait_until("both run", async || {
            let ok = |j: Value| j["progress"]["started"].is_f64();
            ok(h.get(&format!("/api/jobs/{first}")).await) && ok(h.get(&format!("/api/jobs/{lost}")).await)
        })
        .await;
        assert_eq!(h.get(&format!("/api/jobs/{second}")).await["progress"]["started"], Value::Null, "the slot is taken");
        (first, second, lost)
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();
    // While no server runs: one job's process is killed with its waiter (no exit code)
    let state: Value = {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        serde_json::from_value(db.job(lost).unwrap().unwrap().executor_state.unwrap()).unwrap()
    };
    kill_hard(state["pid"].as_i64().unwrap(), Path::new(state["log"].as_str().unwrap()));

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let job = h.wait_job(first).await;
        assert_eq!((job["status"].as_str(), &job["result"]), (Some("done"), &json!({"n": 1, "job": first})), "{job}");
        let job = h.wait_job(second).await;
        assert_eq!((job["status"].as_str(), &job["result"]), (Some("done"), &json!({"n": 2, "job": second})), "{job}");
        let job = h.wait_job(lost).await;
        assert_eq!(job["status"], "failed");
        assert!(job["log"].as_str().unwrap().contains("(lost"), "{job}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// The project comes from the toy's expmgr.toml: /system shows it, overlays are listed from its directories, and a
/// reload takes a changed manifest and refuses an invalid one
#[tokio::test]
async fn manifest_is_exposed_and_reloaded() {
    let repo = project();
    let h = harness(repo.path()).await;
    let p = &h.get("/api/system").await["project"];
    assert_eq!((p["name"].as_str(), p["manifest"].as_str()), (Some("toy"), Some("expmgr.toml")));
    assert_eq!(p["train"]["module"], "toy_project");
    assert_eq!(p["train"]["base_config"], "configs/toy.yaml");
    assert_eq!(p["experiments"], "training_logs/experiments");
    assert_eq!(p["build"]["key_paths"], json!([]));
    assert_eq!(p["summary"][0], json!({"key": "loss", "tag": "Loss/sum/val", "label": null, "better": "min", "digits": 3}));
    assert_eq!(p["summary"][1]["label"], "Score");
    assert_eq!(p["charts"], json!([]), "a project need not describe its charts");
    assert_eq!(h.get("/api/config-files").await, json!(["configs/toy.yaml", "overlays-a/longer.yaml"]));

    let charts = "[[charts]]\nmatch = \"Score/*/*\"\nkind = \"table\"\ntitle = \"Per class\"\ncolumns = [\"AP\"]\n";
    std::fs::write(repo.path().join("expmgr.toml"), TOY_MANIFEST.replace("\"overlays-*\"", "\"overlays-b\"") + charts).unwrap();
    let r = h.send(Method::POST, "/api/reload", json!({})).await;
    assert_eq!((r["reloaded"].as_bool(), r["restart_needed"].as_bool()), (Some(true), Some(false)));
    assert_eq!(h.get("/api/config-files").await, json!(["configs/toy.yaml"]));
    let table = json!({"match": "Score/*/*", "help": null, "kind": "table", "title": "Per class", "label": null, "columns": ["AP"]});
    assert_eq!(h.get("/api/system").await["project"]["charts"], json!([table]));
    std::fs::write(repo.path().join("expmgr.toml"), TOY_MANIFEST.replace("name = \"toy\"", "name = \"toy2\"\npython = \"other/python\"")).unwrap();
    assert_eq!(h.send(Method::POST, "/api/reload", json!({})).await["restart_needed"], true);

    std::fs::write(repo.path().join("expmgr.toml"), "[train]\nmodul = \"typo\"\n").unwrap();
    let (status, body) = h.call(Method::POST, "/api/reload", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.to_string().contains("modul"), "{body}");
    assert_eq!(h.get("/api/system").await["project"]["name"], "toy2");
}

/// Rebase a draft or queued experiment onto a newer main: without code changes, with uncommitted changes (kept
/// uncommitted, the queue position too), with a conflict (aborted, nothing changed), refused while running
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rebase_onto_main() {
    let repo = project();
    let h = harness(repo.path()).await;
    let commit_on_main = |file: &str, text: &str| {
        std::fs::write(repo.path().join(file), text).unwrap();
        sh(repo.path(), &["git", "add", file]);
        sh(repo.path(), &["git", "commit", "-q", "-m", &format!("change {file}")]);
        sh(repo.path(), &["git", "rev-parse", "HEAD"])
    };
    for name in ["a", "b"] {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "rb", "name": name})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
    }
    let a = h.get("/api/experiments/rb/a").await;
    let wt_a = PathBuf::from(a["worktree"].as_str().unwrap());
    let config_a = std::fs::read_to_string(wt_a.join("experiments/rb/a/config.yaml")).unwrap();

    // main moves on, with a changed default
    let base = std::fs::read_to_string(repo.path().join("configs/toy.yaml")).unwrap();
    let main1 = commit_on_main("configs/toy.yaml", &base.replace("log_every_n_steps: 2", "log_every_n_steps: 3"));
    let a = h.get("/api/experiments/rb/a").await;
    assert_eq!((a["behind"]["commits"].as_u64(), a["behind"]["ref"].as_str()), (Some(1), Some("main")), "{a}");

    // Without code changes
    let r = h.send(Method::POST, "/api/experiments/rb/a/rebase", json!({})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "done", "{job}");
    let report = &job["result"];
    assert_eq!(report["new_base"], main1.as_str());
    let changes = report["default_changes"].as_array().unwrap_or_else(|| panic!("{report}"));
    assert!(changes.iter().any(|c| c["path"] == "trainer.log_every_n_steps" && c["old"] == 2 && c["new"] == 3), "{changes:?}");
    assert_eq!(report["validation"]["valid"], true, "{report}");
    let a = h.get("/api/experiments/rb/a").await;
    assert_eq!((a["base_commit"].as_str(), a["base_ref"].as_str(), a["status"].as_str()), (Some(main1.as_str()), Some("main"), Some("draft")));
    assert_eq!(a["behind"]["commits"], 0);
    assert_eq!(sh(&wt_a, &["git", "rev-parse", "HEAD"]), main1);
    assert_eq!(std::fs::read_to_string(wt_a.join("experiments/rb/a/config.yaml")).unwrap(), config_a, "config unchanged");

    // With uncommitted changes (a modified tracked file, a new file), queued (the queue is held: it stays queued)
    let wt_b = PathBuf::from(h.get("/api/experiments/rb/b").await["worktree"].as_str().unwrap());
    let config_b = std::fs::read_to_string(wt_b.join("experiments/rb/b/config.yaml")).unwrap();
    std::fs::write(wt_b.join("overlay.yaml"), "trainer:\n  max_epochs: 3\n").unwrap();
    std::fs::write(wt_b.join("new_module.py"), "x = 1\n").unwrap();
    let status_before = sh(&wt_b, &["git", "status", "--porcelain"]);
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    h.send(Method::POST, "/api/experiments/rb/b/start?validate=0", json!({})).await;
    let pos = h.get("/api/experiments/rb/b").await["queue_pos"].clone();
    let main2 = commit_on_main("notes.txt", "a note on main\n");
    let r = h.send(Method::POST, "/api/experiments/rb/b/rebase", json!({"onto": "main"})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "done", "{job}");
    let b = h.get("/api/experiments/rb/b").await;
    assert_eq!((b["status"].as_str(), &b["queue_pos"], b["base_commit"].as_str()), (Some("queued"), &pos, Some(main2.as_str())), "{b}");
    assert_eq!(sh(&wt_b, &["git", "rev-parse", "HEAD"]), main2);
    assert_eq!(sh(&wt_b, &["git", "status", "--porcelain"]), status_before, "uncommitted changes kept uncommitted");
    assert_eq!(std::fs::read_to_string(wt_b.join("overlay.yaml")).unwrap(), "trainer:\n  max_epochs: 3\n");
    assert!(wt_b.join("notes.txt").exists() && wt_b.join("new_module.py").exists());
    assert_eq!(std::fs::read_to_string(wt_b.join("experiments/rb/b/config.yaml")).unwrap(), config_b);

    // A conflict: main changes the same file differently; aborted, nothing changed
    commit_on_main("overlay.yaml", "trainer:\n  max_epochs: 5\n");
    let r = h.send(Method::POST, "/api/experiments/rb/b/rebase", json!({})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "failed", "{job}");
    assert_eq!(job["result"]["conflicts"], json!(["overlay.yaml"]), "{job}");
    let b2 = h.get("/api/experiments/rb/b").await;
    assert_eq!((b2["status"].as_str(), &b2["queue_pos"], b2["base_commit"].as_str()), (Some("queued"), &pos, Some(main2.as_str())));
    assert_eq!(b2["behind"]["commits"], 1);
    assert_eq!(sh(&wt_b, &["git", "rev-parse", "HEAD"]), main2);
    assert_eq!(sh(&wt_b, &["git", "status", "--porcelain"]), status_before);
    assert_eq!(std::fs::read_to_string(wt_b.join("overlay.yaml")).unwrap(), "trainer:\n  max_epochs: 3\n");
    assert_eq!(std::fs::read_to_string(wt_b.join("experiments/rb/b/config.yaml")).unwrap(), config_b);

    // The group variant reports per experiment (a rebases, b conflicts again)
    let r = h.send(Method::POST, "/api/groups/rb/rebase", json!({})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    let reports = job["result"]["experiments"].as_array().unwrap_or_else(|| panic!("{job}"));
    let ok: Vec<(String, bool)> = reports.iter().map(|r| (r["name"].as_str().unwrap().to_string(), r["ok"] == true)).collect();
    assert!(ok.contains(&("rb/a".into(), true)) && ok.contains(&("rb/b".into(), false)), "{job}");

    // Refused unless draft or queued
    h.app.db().update("rb/a", &[("status", "running".to_string().into())]).unwrap();
    let (status, body) = h.call(Method::POST, "/api/experiments/rb/a/rebase", Some(json!({})), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("cannot be rebased"), "{body}");
}

/// An executor that runs nothing, in the local one's place: it records what it is asked to start and signal, and ends
/// the process on SIGINT
#[derive(Default)]
struct FakeExecutor {
    spawned: std::sync::Mutex<Vec<ProcSpec>>,
    signals: std::sync::Mutex<Vec<Signal>>,
    ended: std::sync::Mutex<Option<i32>>,
    /// Hangs in its teardown: only SIGKILL ends it
    stubborn: std::sync::atomic::AtomicBool,
    /// Optional pause inside spawn: signals entry, then waits before returning the handle
    spawn_gate: std::sync::Mutex<Option<(tokio::sync::oneshot::Sender<()>, tokio::sync::oneshot::Receiver<()>)>>,
    /// Panic inside spawn (tests RAII cleanup of the busy mark)
    panic_on_spawn: std::sync::atomic::AtomicBool,
}

impl Executor for FakeExecutor {
    fn id(&self) -> &str {
        "local"
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, anyhow::Result<Handle>> {
        if self.panic_on_spawn.load(std::sync::atomic::Ordering::SeqCst) {
            panic!("injected spawn panic");
        }
        self.spawned.lock().unwrap().push(p.clone());
        let gate = self.spawn_gate.lock().unwrap().take();
        let log = p.log.display().to_string();
        Box::pin(async move {
            if let Some((entered, release)) = gate {
                let _ = entered.send(());
                let _ = release.await;
            }
            Handle::new("local", 1.0, json!({"fake": 4242, "log": log}))
        })
    }

    fn poll<'a>(&'a self, _h: &'a Handle) -> BoxFuture<'a, Poll> {
        let state = match *self.ended.lock().unwrap() {
            Some(code) => RunState::Gone { exit: Some(code) },
            None => RunState::Alive,
        };
        Box::pin(async move { Poll::single(state) })
    }

    fn describe(&self, h: &Handle) -> String {
        format!("fake {}", h.id::<Value>().unwrap()["fake"])
    }

    fn sync<'a>(&'a self, _h: &'a Handle, _dir: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn fetch<'a>(&'a self, _h: &'a Handle, rel: &'a str, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<PathBuf>> {
        Box::pin(async move { Ok(dir.join(rel)) })
    }

    fn signal<'a>(&'a self, _h: &'a Handle, sig: Signal) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.signals.lock().unwrap().push(sig);
        if self.stubborn.load(std::sync::atomic::Ordering::SeqCst) {
            if sig == Signal::Kill {
                *self.ended.lock().unwrap() = Some(Signal::Kill.exit_code());
            }
        } else if sig == Signal::Int {
            *self.ended.lock().unwrap() = Some(Signal::Int.exit_code());
        }
        Box::pin(async { Ok(true) })
    }

    /// Its runs are in this machine's run directory, next to the log
    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a expmgr::adapter::Checkpoints) -> BoxFuture<'a, anyhow::Result<Vec<Ckpt>>> {
        let log = PathBuf::from(h.id::<Value>().unwrap()["log"].as_str().unwrap());
        Box::pin(async move { Ok(rule.list(log.parent().unwrap())) })
    }
}

/// The scheduler starts, watches and stops a training only through its executor: what it launches, the handle it
/// stores, the signal of Stop, and the exit code the executor reports
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trainings_go_through_the_executor() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    let h = harness_with(repo.path(), Some(fake.clone())).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "f"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/g/f/start?validate=0", json!({})).await;
    let e = h.wait_status("g/f", &["running"], 60).await;
    assert_eq!((e["executor"].as_str(), e["process"].as_str(), e["alive"].as_bool()), (Some("local"), Some("fake 4242"), Some(true)));
    assert_eq!(e["executor_state"]["fake"], 4242, "the handle is stored as the executor made it: {e}");
    {
        let spawned = fake.spawned.lock().unwrap();
        assert_eq!(spawned.len(), 1);
        let p = &spawned[0];
        let config = Path::new(e["worktree"].as_str().unwrap()).join("experiments/g/f/config.yaml");
        assert!(p.argv.ends_with(&["fit".into(), "--config".into(), config.display().to_string()]), "{:?}", p.argv);
        assert_eq!(p.cwd, PathBuf::from(e["worktree"].as_str().unwrap()));
        assert_eq!(p.log, Path::new(e["run_dir"].as_str().unwrap()).join("run.log"));
        assert!(p.keep_awake && p.env.iter().any(|(k, _)| k == "PYTHONPATH"), "{:?}", p.env);
        assert!(p.env.contains(&("EXPMGR_EXECUTOR".into(), "local".into())), "recorded in the run meta: {:?}", p.env);
    }
    h.send(Method::POST, "/api/experiments/g/f/stop", json!({})).await;
    let e = h.wait_status("g/f", &["stopped", "failed", "interrupted"], 30).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(130)), "{e}");
    assert_eq!(*fake.signals.lock().unwrap(), [Signal::Int]);
    assert_eq!(e["alive"], false);
}

/// A training that ends while no server runs: the next server reads its exit code from the `.exit` file its waiter
/// wrote. The launcher recorded nothing (as in a hard crash), and the code is an error, not a stop signal: failed, not
/// interrupted (a resume would only repeat the crash)
#[test]
fn exit_code_is_read_after_a_restart() {
    let repo = project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (run_dir, worktree) = rt1.block_on(async {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "x"})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        let e = h.get("/api/experiments/g/x").await;
        (PathBuf::from(e["run_dir"].as_str().unwrap()), PathBuf::from(e["worktree"].as_str().unwrap()))
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();

    // As if the previous server had launched it: a process that ends with 5 while no server watches
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    std::fs::create_dir_all(&run_dir).unwrap();
    let spec = ProcSpec {
        argv: [SH, "-c", "sleep 0.5; exit 5"].map(String::from).into(),
        cwd: worktree,
        log: run_dir.join("run.log"),
        ..Default::default()
    };
    let handle = rt.block_on(LocalExecutor::new(false).spawn(&spec)).unwrap();
    {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        db.update(
            "g/x",
            &[
                ("status", "running".to_string().into()),
                ("started", handle.started.into()),
                ("executor_state", serde_json::to_string(&handle).unwrap().into()),
            ],
        )
        .unwrap();
    }
    for _ in 0..100 {
        if run_dir.join("run.log.exit").exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let e = h.wait_status("g/x", &["interrupted", "failed", "finished"], 30).await;
        assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("failed"), Some(5)), "{e}");
        // Plain non-zero crash (not an outside stop / reboot): finalized as failed without holding the queue
        assert_eq!(h.get("/api/system").await["queue_hold"], Value::Null);
    });
    drop(h);
    rt2.shutdown_background();
}

/// Locks: the queue head waits while a job writes what its training reads (here through the linked machine-local
/// file), and a job that writes what a queued or running training reads waits until the training ended
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_and_trainings_lock_their_data() {
    let repo = job_project();
    let data = expmgr::files::canonicalize(repo.path()).unwrap().join("data");
    std::fs::write(repo.path().join(".local.yaml"), format!("data_root: {}/stream\n", data.display())).unwrap();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "l"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;

    // A job writes {repo}/data; the training queued after it waits at the head of the queue
    let writer = run_job(&h, "toy.progress", json!({"n": 1, "secs": 4})).await;
    wait_until("the writer runs", async || h.get(&format!("/api/jobs/{writer}")).await["progress"]["started"].is_f64()).await;
    h.send(Method::POST, "/api/experiments/g/l/start?validate=0", json!({})).await;
    let mut sys = Value::Null;
    wait_until("the queue waits", async || {
        sys = h.get("/api/system").await;
        !sys["queue_waiting"].is_null()
    })
    .await;
    assert_eq!(sys["queue_waiting"]["experiment"], "g/l");
    let reason = sys["queue_waiting"]["reason"].as_str().unwrap();
    assert_eq!(reason, format!("waiting for job {writer} (toy.progress) writes {}", data.display()));
    assert_eq!(h.get("/api/experiments/g/l").await["status"], "queued");

    // A second writer waits for the first and for the queued training; the check says so beforehand
    let r = h.send(Method::POST, "/api/job-kinds/toy.progress/check", json!({"params": {"n": 2}})).await;
    let blockers: Vec<String> = r["blocked_by"].as_array().unwrap().iter().map(|b| b["reason"].as_str().unwrap().to_string()).collect();
    assert_eq!(r["ok"], true, "a lock makes it wait, it does not refuse it: {r}");
    assert_eq!(blockers, [format!("job {writer} (toy.progress) writes {}", data.display()), format!("experiment g/l reads {}", data.join("stream").display())]);
    assert_eq!(r["blocked_by"][1]["experiment"], "g/l");
    let second = run_job(&h, "toy.progress", json!({"n": 2, "secs": 0})).await;
    wait_until("the second waits for the training", async || {
        h.get(&format!("/api/jobs/{second}")).await["progress"]["waiting"].as_str().is_some_and(|w| w.contains("experiment g/l reads"))
    })
    .await;

    // The first ends: the training starts (the second still waits for it), ends, then the second runs
    h.wait_done(writer).await;
    let e = h.wait_status("g/l", &["finished", "failed"], 180).await;
    assert_eq!(e["status"], "finished", "{e}");
    let job = h.wait_job(second).await;
    assert_eq!(job["status"], "done", "{job}");
    assert!(job["started"].as_f64().unwrap() >= e["ended"].as_f64().unwrap(), "{job}\n{e}");
    assert!(h.get("/api/system").await["queue_waiting"].is_null());
}

/// Relative paths under `[adapter].path_keys` (such as `streaming_data_root: litdata/nuscenes-trainval-lidar`) resolve
/// against the repository root at config creation (and `config-from`), so trainings running in `cwd = worktree` read
/// the repository's stream and L2/L4 locks fire on the resulting absolute path with no heuristics in `locks.rs`
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relative_dataset_path_in_config_locks_jobs_and_queue() {
    let repo = job_project();
    let extra = r#"
[adapter]
path_keys = ["streaming_data_root"]

[[jobs]]
kind = "toy.stream_write"
argv = ["/bin/sh", "-c", "sleep {param.secs}; echo wrote {param.n}"]
slot = "data"
writes = ["{repo}/litdata/nuscenes-trainval-lidar"]
[[jobs.params]]
name = "n"
type = "int"
min = 1
[[jobs.params]]
name = "secs"
type = "float"
default = 1.5
"#;
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{extra}")).unwrap();
    let seen_root = expmgr::files::canonicalize(repo.path()).unwrap().join("seen_streaming_root.txt");
    // LF: a Windows checkout may give toy.py CRLF line ends
    let toy_py = std::fs::read_to_string(repo.path().join("toy.py")).unwrap().replace("\r\n", "\n").replace(
        "def __init__(self, n: int = 64, batch_size: int = 8, stream: str | None = None):\n        \"\"\":param stream: a litdata stream directory, only named (expmgr records the datasets from the config)\"\"\"\n        super().__init__()\n        self.stream = stream",
        &format!(
            "def __init__(self, n: int = 64, batch_size: int = 8, stream: str | None = None, streaming_data_root: str | None = None):\n        super().__init__()\n        self.stream = stream\n        if streaming_data_root is not None:\n            open({:?}, 'w').write(os.path.abspath(streaming_data_root))",
            seen_root.display().to_string()
        ),
    );
    std::fs::write(repo.path().join("toy.py"), toy_py).unwrap();
    let base_cfg = std::fs::read_to_string(repo.path().join("configs/toy.yaml")).unwrap()
        + "  init_args:\n    streaming_data_root: litdata/nuscenes-trainval-lidar\n";
    std::fs::write(repo.path().join("configs/toy.yaml"), base_cfg).unwrap();
    std::fs::write(
        repo.path().join("overlays-a/other-stream.yaml"),
        "data:\n  init_args:\n    streaming_data_root: litdata/other-stream\n",
    )
    .unwrap();
    sh(repo.path(), &["git", "add", "expmgr.toml", "toy.py", "configs/toy.yaml", "overlays-a/other-stream.yaml"]);
    sh(repo.path(), &["git", "commit", "-q", "-m", "relative streaming_data_root with path_keys"]);

    let repo_canon = expmgr::files::canonicalize(repo.path()).unwrap();
    let stream = repo_canon.join("litdata").join("nuscenes-trainval-lidar");
    // The value in the YAML (quoted where it has backslashes, as Windows paths do)
    let data_root = |text: &str| {
        let v: serde_yaml::Value = serde_yaml::from_str(text).unwrap();
        v["data"]["init_args"]["streaming_data_root"].as_str().map(String::from)
    };
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "rel"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let cfg = h.get("/api/experiments/g/rel/config").await.as_str().unwrap().to_string();
    assert_eq!(data_root(&cfg), Some(stream.display().to_string()), "{cfg}");
    // config-from also resolves relative path_keys against the repository root
    let from_overlay = h.get("/api/experiments/g/rel/config-from?file=overlays-a/other-stream.yaml").await;
    let other = repo_canon.join("litdata").join("other-stream");
    assert_eq!(data_root(from_overlay["text"].as_str().unwrap()), Some(other.display().to_string()), "{from_overlay}");

    // L4: a job writes {repo}/litdata/nuscenes-trainval-lidar; the training queued after it waits
    let writer = run_job(&h, "toy.stream_write", json!({"n": 1, "secs": 4})).await;
    wait_until("the writer runs", async || h.get(&format!("/api/jobs/{writer}")).await["progress"]["started"].is_f64()).await;
    h.send(Method::POST, "/api/experiments/g/rel/start?validate=0", json!({})).await;
    let mut sys = Value::Null;
    wait_until("the queue waits on resolved streaming_data_root", async || {
        sys = h.get("/api/system").await;
        !sys["queue_waiting"].is_null()
    })
    .await;
    assert_eq!(sys["queue_waiting"]["experiment"], "g/rel");
    assert_eq!(
        sys["queue_waiting"]["reason"].as_str().unwrap(),
        format!("waiting for job {writer} (toy.stream_write) writes {}", stream.display())
    );
    assert_eq!(h.get("/api/experiments/g/rel").await["status"], "queued");

    // L2: check and pre-start hook see that g/rel reads {repo}/litdata/nuscenes-trainval-lidar
    let r = h.send(Method::POST, "/api/job-kinds/toy.stream_write/check", json!({"params": {"n": 2}})).await;
    let blockers: Vec<String> = r["blocked_by"].as_array().unwrap().iter().map(|b| b["reason"].as_str().unwrap().to_string()).collect();
    assert_eq!(
        blockers,
        [
            format!("job {writer} (toy.stream_write) writes {}", stream.display()),
            format!("experiment g/rel reads {}", stream.display()),
        ]
    );
    let second = run_job(&h, "toy.stream_write", json!({"n": 2, "secs": 0})).await;
    wait_until("the second waits for g/rel", async || {
        h.get(&format!("/api/jobs/{second}")).await["progress"]["waiting"]
            .as_str()
            .is_some_and(|w| w.contains("experiment g/rel reads"))
    })
    .await;

    h.wait_done(writer).await;
    let e = h.wait_status("g/rel", &["finished", "failed"], 180).await;
    assert_eq!(e["status"], "finished", "{e}");
    // The training (cwd = worktree, no litdata in worktree) actually opened the repo's stream path
    assert_eq!(std::fs::read_to_string(&seen_root).unwrap(), stream.display().to_string());
    let job = h.wait_job(second).await;
    assert_eq!(job["status"], "done", "{job}");
    assert!(job["started"].as_f64().unwrap() >= e["ended"].as_f64().unwrap(), "{job}\n{e}");
    assert!(h.get("/api/system").await["queue_waiting"].is_null());
}

/// The disk check: a job whose check needs more space than is free (with the reservations and the margin) is refused
/// with the numbers; one that fits runs
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[cfg_attr(windows, ignore = "its fake check prints {repo} into JSON unescaped: a Windows path's backslashes are no JSON")]
async fn disk_check_refuses_a_job() {
    let repo = job_project();
    let big = r#"
[[jobs]]
kind = "toy.big"
argv = ["/bin/sh", "-c", "echo big"]
check = ["/bin/sh", "-c", "echo '{{\"ok\": true, \"writes\": [\"{repo}/big\"], \"disk\": [{{\"path\": \"{repo}/big\", \"bytes\": {param.gb}e9}}]}}'"]
slot = "data"
[[jobs.params]]
name = "gb"
type = "int"

[locks]
disk_margin_gb = 0
"#;
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{big}")).unwrap();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/job-kinds/toy.big/check", json!({"params": {"gb": 1}})).await;
    assert_eq!((r["ok"].as_bool(), r["disk_check"][0]["ok"].as_bool(), r["disk_check"][0]["need"].as_u64()), (Some(true), Some(true), Some(1_000_000_000)), "{r}");
    assert_eq!(r["blocked_by"], json!([]));

    // 100 PB
    let r = h.send(Method::POST, "/api/job-kinds/toy.big/check", json!({"params": {"gb": 100_000_000}})).await;
    assert_eq!(r["ok"], false, "{r}");
    assert!(r["errors"][0].as_str().unwrap().starts_with("not enough disk space: "), "{r}");
    let (status, body) = h.call(Method::POST, "/api/jobs", Some(json!({"kind": "toy.big", "params": {"gb": 100_000_000}})), true).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(body["error"].as_str().unwrap().contains("GB free") && body["disk_check"][0]["ok"] == false, "{body}");
    assert!(h.get("/api/jobs").await.as_array().unwrap().iter().all(|j| j["kind"] != "toy.big"), "a refused job is not queued");

    let id = run_job(&h, "toy.big", json!({"gb": 1})).await;
    h.wait_done(id).await;
}

/// A descriptor `expmgr.dataset/1` like the one point-frustums writes for nuScenes trainval: ten parts, the whole
/// splits, a local copy of parts `local_parts` and a remote one (`remote`: its status)
fn nuscenes_descriptor(stream: &Path, local_parts: &[&str], train_items: u64, remote: &str) -> Value {
    let fp = |n: u64| format!("sha1:{n:040x}");
    let split = |items: u64| json!({"fingerprint": fp(items), "items": items, "bytes": items * 4_000_000, "scenes": items / 40,
        "chunks": {"n": items / 15, "items_min": 8, "items_max": 18, "bytes_mean": 61_570_000}, "objects": [items * 10, items]});
    let mut r2 = json!({"id": "r2", "kind": "s3", "uri": "s3://bucket/nuscenes-trainval-lidar", "profile": "pf-r2-ro", "status": remote,
        "as_of": "2026-12-12T09:00:00Z", "parts": ["1", "2", "3", "4", "5"], "splits": {"train": split(14000)}});
    if remote == "unreachable" {
        r2["error"] = json!("NoCredentialsError: Unable to locate credentials");
    }
    json!({
        "schema": "expmgr.dataset/1", "id": "nuscenes/v1.0-trainval", "family": "nuscenes", "version": "v1.0-trainval",
        "title": "nuScenes v1.0-trainval",
        "generated": {"at": format!("2026-12-12T10:00:{:02}Z", local_parts.len()), "by": "point_frustums.dataloaders.describe", "commit": "abc", "mode": "quick"},
        "taxonomy": {"id": "point-frustums-2", "classes": ["car", "pedestrian"]},
        "splits": {"train": {"scenes": 700, "frames": 28130, "objects": [400000, 150000]}, "val": {"scenes": 150, "frames": 6019}},
        "parts": (1..=10).map(|p| json!({"id": p.to_string(), "label": format!("blobs {p:02}")})).collect::<Vec<_>>(),
        "streams": [{"id": "lidar", "format": "litdata", "config": {"sensors": ["LIDAR_TOP"], "sweeps": 10},
            "locations": [
                {"id": "local", "kind": "local", "uri": stream.display().to_string(), "status": "ok", "as_of": "2026-12-12T10:00:00Z",
                 "parts": local_parts, "part_entries": {"1-3": {"train": {"items": 8617}}, "4": {"train": {"items": 2700}}},
                 "splits": {"train": split(train_items), "val": split(1828)}},
                r2]}],
        "storage": {"volume_free_bytes": 7.8e10},
        "panels": [{"id": "range-train", "kind": "histogram", "title": "Objects by range (train)", "unit": "m", "edges": [0, 10, 1e9],
            "scope": "lidar@local/train", "fingerprint": fp(8617), "series": {"car": [5, 7], "pedestrian": [3, 1]}}],
        "warnings": [],
    })
}

/// The chunk data of descriptor 3a's catalog adds to a descriptor of `nuscenes_descriptor`: the terms, the catalog
/// (`n` train chunks in groups of 112, 3 val chunks) and the chunks per copy: the local one lacks the last train group,
/// r2 lacks the first and holds chunk 5 with another hash (a conflict); r2's notes and compare pass through
fn with_chunks(mut d: Value, n: usize) -> Value {
    let hash = |i: usize| format!("{i:012x}");
    // With the objects per class of the taxonomy (car, pedestrian)
    let entry = |i: usize, group: &str| json!({"name": format!("chunk-0-{i}.bin"), "group": group, "items": 15, "bytes": 61_000_000, "sha256": hash(i), "classes": [20 + i % 7, i % 5]});
    let train: Vec<Value> = (0..n).map(|i| entry(i, &(i / 112 + 1).to_string())).collect();
    let val: Vec<Value> = (0..3).map(|i| entry(i, "1")).collect();
    let held = |entries: &[Value], keep: &dyn Fn(usize) -> bool, other: Option<usize>| -> Value {
        let m = entries.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(i, e)| {
            let h = if Some(i) == other { "ffffffffffff".to_string() } else { e["sha256"].as_str().unwrap().to_string() };
            (e["name"].as_str().unwrap().to_string(), json!(h))
        });
        Value::Object(m.collect())
    };
    let last = (n - 1) / 112;
    let stream = &mut d["streams"][0];
    stream["terms"] = json!({"license": "CC BY-NC-SA 4.0", "restriction": "non-commercial", "url": "https://www.nuscenes.org/terms-of-use"});
    stream["catalog"] = json!({"train": train, "val": val});
    stream["locations"][0]["chunks"] = json!({"train": held(&train, &|i| i / 112 != last, None), "val": held(&val, &|_| true, None)});
    let r2 = &mut stream["locations"][1];
    r2["chunks"] = json!({"train": held(&train, &|i| i / 112 != 0 || i == 5, Some(5))});
    r2["note"] = json!("compared by sha256");
    r2["compare"] = json!({"train": {"same": n - 113, "only_here": 0, "only_local": 111, "conflicts": ["chunk-0-5.bin"]}});
    d
}

/// Descriptors are found by the manifest's paths (relative or absolute), read again when they change; a dataset
/// without parts or totals is shown, an unknown major version is listed with the reason, and the snapshots of the
/// copies that were read are kept as the stream grows
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn datasets_are_read_from_their_descriptors() {
    let repo = project();
    let elsewhere = tempfile::tempdir().unwrap();
    let elsewhere_path = expmgr::files::canonicalize(elsewhere.path()).unwrap();
    std::fs::write(
        repo.path().join("expmgr.toml"),
        format!("{TOY_MANIFEST}\n[datasets]\ndescriptors = [\"litdata/*/dataset.json\", \"{}/*.json\"]\n", fwd(&elsewhere_path)),
    )
    .unwrap();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let stream = root.join("litdata").join("nuscenes-trainval-lidar");
    std::fs::create_dir_all(&stream).unwrap();
    let nuscenes = stream.join("dataset.json");
    std::fs::write(&nuscenes, nuscenes_descriptor(&stream, &["1", "2", "3"], 8617, "unreachable").to_string()).unwrap();
    // Another family: no parts, no totals of the whole splits, a single local copy
    std::fs::create_dir_all(root.join("litdata/kitti")).unwrap();
    let kitti = json!({"schema": "expmgr.dataset/1", "id": "kitti/object", "family": "kitti", "version": "object", "title": "KITTI object",
        "generated": {"at": "2026-12-01T00:00:00Z", "by": "kitti.describe", "mode": "quick"},
        "streams": [{"id": "lidar", "format": "litdata", "locations": [{"id": "local", "kind": "local", "uri": "/data/kitti", "status": "ok",
            "splits": {"train": {"fingerprint": format!("sha1:{}", "b".repeat(40)), "items": 3712}}}]}]});
    std::fs::write(root.join("litdata/kitti/dataset.json"), kitti.to_string()).unwrap();
    let future = elsewhere_path.join("future.json");
    std::fs::write(&future, json!({"schema": "expmgr.dataset/2", "id": "x/y", "everything": "changed"}).to_string()).unwrap();
    let h = harness(repo.path()).await;

    let list = h.get("/api/datasets").await;
    let list = list.as_array().unwrap();
    assert_eq!(list.len(), 3, "{list:?}");
    let by_path = |p: &Path| list.iter().find(|d| d["path"] == p.display().to_string()).unwrap_or_else(|| panic!("{p:?} in {list:?}")).clone();
    let invalid = by_path(&future);
    assert!(invalid["error"].as_str().unwrap().contains("unknown major version 2"), "{invalid}");
    assert!(invalid["id"].is_null());
    let k = by_path(&root.join("litdata").join("kitti").join("dataset.json"));
    assert_eq!((k["id"].as_str(), k["parts"].is_null(), k["splits"].is_null()), (Some("kitti/object"), true, true), "{k}");
    assert_eq!(k["locations"][0]["splits"]["train"]["items"], 3712);
    let n = by_path(&nuscenes);
    assert!(n["error"].is_null(), "{n}");
    assert_eq!(n["parts"].as_array().unwrap().len(), 10);
    let local = &n["locations"][0];
    assert_eq!((local["id"].as_str(), local["parts"].as_array().unwrap().len()), (Some("local"), 3));
    assert_eq!((local["splits"]["train"]["items"].as_u64(), local["splits"]["train"]["frames_total"].as_u64()), (Some(8617), Some(28130)));
    // The remote that could not be read: its last values, the error and when they were read
    let r2 = &n["locations"][1];
    assert_eq!((r2["status"].as_str(), r2["as_of"].as_str()), (Some("unreachable"), Some("2026-12-12T09:00:00Z")));
    assert!(r2["error"].as_str().unwrap().starts_with("NoCredentialsError"));

    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert_eq!(d["descriptor"]["panels"][0]["kind"], "histogram");
    // Snapshots only of what was read now: not of the unreachable remote
    let snaps = d["snapshots"].as_array().unwrap();
    assert_eq!(snaps.len(), 2, "{snaps:?}");
    assert!(snaps.iter().all(|s| s["location"] == "local"));
    let (status, _) = h.call(Method::GET, "/api/datasets/nuscenes/v9", None, true).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // The stream grows (part 4): the changed file is read again on the next request; the old snapshot stays
    std::fs::write(&nuscenes, with_chunks(nuscenes_descriptor(&stream, &["1", "2", "3", "4"], 11317, "ok"), 300).to_string()).unwrap();
    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert_eq!(d["locations"][0]["splits"]["train"]["items"], 11317);
    // The chunk data: the producer's fields of a copy and the stream's terms reach the page; the per-chunk lists are in
    // the descriptor only
    let r2 = &d["locations"][1];
    assert_eq!((&r2["note"], &r2["compare"]["train"]["conflicts"]), (&json!("compared by sha256"), &json!(["chunk-0-5.bin"])), "{r2}");
    assert!(r2.get("chunks").is_none());
    assert_eq!(d["streams"][0]["terms"]["restriction"], "non-commercial");
    assert_eq!(d["descriptor"]["streams"][0]["catalog"]["train"].as_array().unwrap().len(), 300);
    assert_eq!(d["descriptor"]["streams"][0]["locations"][1]["chunks"]["train"]["chunk-0-5.bin"], "ffffffffffff");
    let listed = h.get("/api/datasets").await;
    let listed = listed.as_array().unwrap().iter().find(|x| x["id"] == "nuscenes/v1.0-trainval").unwrap().clone();
    assert_eq!(listed["streams"][0]["terms"]["license"], "CC BY-NC-SA 4.0");
    let train: Vec<(String, Value, Value)> = d["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["split"] == "train" && s["location"] == "local")
        .map(|s| (s["fingerprint"].as_str().unwrap().to_string(), s["items"].clone(), s["parts"].clone()))
        .collect();
    assert_eq!(train.len(), 2, "{train:?}");
    assert_eq!((train[0].1.clone(), train[0].2.clone()), (json!(11317), json!(["1", "2", "3", "4"])), "newest first");
    assert_eq!((train[1].1.clone(), train[1].2.clone()), (json!(8617), json!(["1", "2", "3"])));
    assert!(d["snapshots"].as_array().unwrap().iter().any(|s| s["location"] == "r2"), "the remote was read this time");
    // Unchanged: not read again (the ingestion time stays)
    let ingested = d["ingested"].clone();
    assert_eq!(h.get("/api/datasets/nuscenes/v1.0-trainval").await["ingested"], ingested);

    // A broken rewrite keeps the last valid content with the reason; a removed file too
    std::fs::write(&nuscenes, "{\"schema\": \"expmgr.dataset/1\"").unwrap();
    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert!(d["error"].as_str().unwrap().starts_with("not JSON"), "{d}");
    assert_eq!(d["locations"][0]["splits"]["train"]["items"], 11317);
    std::fs::remove_file(&nuscenes).unwrap();
    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert_eq!(d["error"], "the descriptor file is gone");
}

/// A run's datasets (store meta `datasets`, written by the ExpmgrCallback): the experiment shows them with whether each
/// split is still the current snapshot (also after a restart of the server: nothing is kept but the run's own record),
/// one without the record shows null, and the dataset lists the runs that trained on it
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn runs_show_the_datasets_they_trained_on() {
    let repo = project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}\n[datasets]\ndescriptors = [\"litdata/*/dataset.json\"]\n")).unwrap();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let stream = root.join("litdata").join("nuscenes-trainval-lidar");
    std::fs::create_dir_all(&stream).unwrap();
    std::fs::write(stream.join("dataset.json"), nuscenes_descriptor(&stream, &["1", "2", "3"], 8617, "ok").to_string()).unwrap();
    let fp = |n: u64| format!("sha1:{n:040x}");
    let run = |name: &str, datasets: Option<Value>| {
        let dir = root.join("training_logs").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let conn = rusqlite::Connection::open(dir.join("metrics.db")).unwrap();
        conn.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);").unwrap();
        if let Some(d) = datasets {
            conn.execute("INSERT INTO meta VALUES ('datasets', ?)", [d.to_string()]).unwrap();
        }
        (dir.display().to_string(), dir.join("metrics.db").display().to_string())
    };
    let (on, untracked) = {
        let h = harness(repo.path()).await;
        // And one the project declared by its id alone, which no descriptor describes: it is shown, without a page
        let (d, m) = run("on", Some(json!([{"id": null, "stream": null, "uri": stream, "splits": {"train": fp(8617), "val": fp(1828)}, "weight": 0.5},
                                           {"id": "toy/files", "stream": null, "uri": null, "splits": {"train": "sha256:0"}, "weight": 0.5}])));
        let on = h.app.db().upsert_imported("on", &d, &m).unwrap();
        let (d, m) = run("untracked", None);
        let untracked = h.app.db().upsert_imported("untracked", &d, &m).unwrap();
        let e = h.get(&format!("/api/experiments/{on}")).await;
        assert_eq!((&e["datasets"][0]["id"], &e["datasets"][0]["resolved"]), (&json!("nuscenes/v1.0-trainval"), &json!(true)), "{e}");
        assert_eq!(e["datasets"][0]["current"], json!({"train": true, "val": true}));
        assert_eq!([&e["datasets"][0]["described"], &e["datasets"][1]["described"]], [&json!(true), &json!(false)], "{e}");
        assert_eq!((&e["datasets"][1]["id"], &e["datasets"][1]["current"]), (&json!("toy/files"), &json!({"train": null})), "{e}");
        assert!(h.get(&format!("/api/experiments/{untracked}")).await["datasets"].is_null(), "not recorded");
        (on, untracked)
    };
    // The stream grows while the server is down: the run's train split is no longer the current one
    std::fs::write(stream.join("dataset.json"), nuscenes_descriptor(&stream, &["1", "2", "3", "4"], 11317, "ok").to_string()).unwrap();
    let h = harness(repo.path()).await;
    let e = h.get(&format!("/api/experiments/{on}")).await;
    assert_eq!(e["datasets"][0]["current"], json!({"train": false, "val": true}), "{e}");
    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert_eq!(d["runs"], json!([{"name": on, "stream": "lidar", "splits": {"train": fp(8617), "val": fp(1828)}}]), "{d}");
    assert!(h.get(&format!("/api/experiments/{untracked}")).await["datasets"].is_null());
}

/// The describe command runs as the built-in job datasets.describe (slot meta) on request and after a job that wrote a
/// copy a descriptor names; the descriptors it prints are read at once (also outside `descriptors`); it gets the
/// profile of the remote copy as AWS_PROFILE and, with [env].pass, nothing else of the server's environment; the copy
/// a job writes shows the job
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_runs_on_request_and_after_a_job_wrote_a_dataset() {
    let repo = project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let manifest = r#"
[datasets]
describe = ["/bin/sh", "{repo}/describe.sh"]
describe_full = ["--full"]
[env]
pass = ["AWS_PROFILE"]
[[jobs]]
kind = "toy.build"
slot = "data"
argv = ["/bin/sh", "-c", "touch '{repo}/building'; sleep 2"]
writes = ["{repo}/stream"]
[[jobs]]
kind = "toy.append"
slot = "data"
argv = ["/bin/sh", "-c", "sleep 1"]
writes = ["{repo}/stream"]
[[jobs]]
kind = "toy.other"
argv = ["/bin/sh", "-c", "true"]
writes = ["{repo}/elsewhere"]
"#;
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{manifest}")).unwrap();
    let out = root.join("out").join("nuscenes.json");
    std::fs::write(
        repo.path().join("describe.sh"),
        format!("echo \"$@\" >> {r}/args.txt\nenv > {r}/env.txt\nmkdir -p {r}/out\ncp {r}/next.json {o}\necho describing\necho {o}\n", r = fwd(&root), o = fwd(&out)),
    )
    .unwrap();
    std::fs::write(root.join("next.json"), nuscenes_descriptor(&root.join("stream"), &["1", "2", "3"], 8617, "ok").to_string()).unwrap();
    let h = harness(repo.path()).await;
    let describes = async || h.get("/api/jobs?limit=100").await.as_array().unwrap().iter().filter(|j| j["kind"] == "datasets.describe").cloned().collect::<Vec<_>>();
    let env = || std::fs::read_to_string(root.join("env.txt")).unwrap();

    assert!(h.get("/api/datasets").await.as_array().unwrap().is_empty());
    let id = h.send(Method::POST, "/api/datasets/refresh", json!({})).await["job"].as_i64().unwrap();
    let job = h.wait_job(id).await;
    assert_eq!((job["status"].as_str(), job["slot"].as_str()), (Some("done"), Some("meta")), "{job}");
    let list = h.get("/api/datasets").await;
    assert_eq!((list[0]["path"].as_str(), list[0]["id"].as_str()), (Some(out.to_str().unwrap()), Some("nuscenes/v1.0-trainval")), "{list}");
    assert!(!env().contains("AWS_PROFILE=") && !env().contains("CARGO_MANIFEST_DIR="), "{}", env());

    // Full: the extra arguments; the remote's profile now known
    let id = h.send(Method::POST, "/api/datasets/refresh?full=1", json!({})).await["job"].as_i64().unwrap();
    h.wait_done(id).await;
    assert_eq!(std::fs::read_to_string(root.join("args.txt")).unwrap(), "\n--full\n");
    assert!(env().contains("AWS_PROFILE=pf-r2-ro\n") && !env().contains("CARGO_MANIFEST_DIR="), "{}", env());

    // A build writes the local copy: the page shows it, and a describe follows it
    std::fs::write(root.join("next.json"), nuscenes_descriptor(&root.join("stream"), &["1", "2", "3", "4"], 11317, "ok").to_string()).unwrap();
    let build = run_job(&h, "toy.build", json!({})).await;
    wait_until("the build runs", async || root.join("building").exists()).await;
    // Its process can write that file before the server has recorded the start
    let shown = async || h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    wait_until("the build is recorded as started", async || shown().await["locations"][0]["locks"][0]["started"] == true).await;
    let d = shown().await;
    assert_eq!(d["locations"][0]["locks"], json!([{"job": build, "kind": "toy.build", "started": true}]), "{d}");
    assert_eq!(d["locations"][1]["locks"], json!([]), "the remote is not written");
    h.wait_done(build).await;
    let mut all = vec![];
    wait_until("a describe followed the build", async || {
        all = describes().await;
        all.len() == 3 && all[0]["status"] == "done"
    })
    .await;
    let d = h.get("/api/datasets/nuscenes/v1.0-trainval").await;
    assert_eq!((d["locations"][0]["splits"]["train"]["items"].as_u64(), d["locations"][0]["locks"].clone()), (Some(11317), json!([])));
    // The same job again while it is queued or runs is refused (a second click); one with other parameters is not
    let first = run_job(&h, "toy.build", json!({})).await;
    let (status, body) = h.call(Method::POST, "/api/jobs", Some(json!({"kind": "toy.build", "params": {}})), true).await;
    assert!(status.is_client_error() && body["error"].as_str().unwrap().contains(&format!("job {first} (toy.build)")), "{status} {body}");
    // Two jobs on the same copy in a row: one describe, after the last
    let second = run_job(&h, "toy.append", json!({})).await;
    assert_eq!((h.wait_job(first).await["status"].as_str(), h.wait_job(second).await["status"].as_str()), (Some("done"), Some("done")));
    wait_until("a describe followed the two jobs", async || {
        all = describes().await;
        all.len() == 4 && all[0]["status"] == "done"
    })
    .await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(describes().await.len(), 4, "one describe for both jobs");
    // A job that writes elsewhere is not followed by one
    let other = run_job(&h, "toy.other", json!({})).await;
    h.wait_done(other).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(describes().await.len(), 4);

    // Without [datasets].describe there is nothing to run
    std::fs::write(repo.path().join("expmgr.toml"), TOY_MANIFEST).unwrap();
    h.send(Method::POST, "/api/reload", json!({})).await;
    let (status, body) = h.call(Method::POST, "/api/datasets/refresh", None, true).await;
    assert!(status == StatusCode::BAD_REQUEST && body["error"].as_str().unwrap().contains("[datasets].describe"), "{body}");
}

/// The server goes down after it spawned a training but before it stored the handle: the next server adopts the
/// running training from its log's files instead of putting the experiment back in the queue (where it would be
/// launched a second time into the same run directory)
#[test]
fn a_launch_cut_short_by_a_restart_is_adopted() {
    let repo = project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (run_dir, worktree) = rt1.block_on(async {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "w"})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        let e = h.get("/api/experiments/g/w").await;
        (PathBuf::from(e["run_dir"].as_str().unwrap()), PathBuf::from(e["worktree"].as_str().unwrap()))
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();

    // As if a server had queued it, started preparing and spawned the training, then died before writing the handle
    {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        db.update("g/w", &[("status", "preparing".to_string().into()), ("queued_at", (expmgr::db::now() - 1.0).into())]).unwrap();
    }
    std::fs::create_dir_all(&run_dir).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let spec = ProcSpec {
        argv: [SH, "-c", "sleep 3; exit 7"].map(String::from).into(),
        cwd: worktree,
        log: run_dir.join("run.log"),
        ..Default::default()
    };
    let spawned = rt.block_on(LocalExecutor::new(false).spawn(&spec)).unwrap();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let e = h.wait_status("g/w", &["running", "queued", "failed"], 30).await;
        let process = format!("pid {}", pid_of(&spawned));
        assert_eq!((e["status"].as_str(), e["process"].as_str()), (Some("running"), Some(process.as_str())), "{e}");
        // Watched like any training: it ends with its own exit code, and nothing was launched again
        let e = h.wait_status("g/w", &["failed", "finished", "interrupted"], 30).await;
        assert_eq!((e["status"].as_str(), e["exit_code"].as_i64(), e["process"].as_str()), (Some("failed"), Some(7), Some(process.as_str())), "{e}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// The server goes down while it starts a job: after the spawn, before it stored the handle. The next server adopts
/// the job's process by its log (it was failed before, while it ran on and its locks were released)
#[test]
fn a_job_start_cut_short_by_a_restart_is_adopted() {
    let repo = job_project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let id = rt1.block_on(async {
        let id = run_job(&h, "toy.progress", json!({"n": 5, "secs": 3})).await;
        wait_until("it runs", async || h.get(&format!("/api/jobs/{id}")).await["progress"]["started"].is_f64()).await;
        id
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();
    // As if the handle had never been written: `started` is then still the time of `job_starting`, before the spawn
    rusqlite::Connection::open(&db_path)
        .unwrap()
        .execute("UPDATE jobs SET executor_state = NULL, started = started - 1 WHERE id = ?", [id])
        .unwrap();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let job = h.wait_job(id).await;
        assert_eq!((job["status"].as_str(), &job["result"]), (Some("done"), &json!({"n": 5, "job": id})), "{job}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// Stop escalates SIGINT -> SIGTERM -> SIGKILL by the age of the request, kept in the DB: a server restart between
/// the signals continues the escalation instead of leaving a hung training stopping for good
#[test]
fn stop_escalation_survives_a_restart() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    fake.stubborn.store(true, std::sync::atomic::Ordering::SeqCst);
    let grace = |s: &mut settings::Settings| s.stop_grace = [Duration::from_secs(2), Duration::from_secs(2)];

    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness_tuned(repo.path(), Some(fake.clone()), grace));
    rt1.block_on(async {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "s"})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        h.send(Method::POST, "/api/experiments/g/s/start?validate=0", json!({})).await;
        h.wait_status("g/s", &["running"], 60).await;
        h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
        for _ in 0..50 {
            if !fake.signals.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });
    // The server goes away right after SIGINT, before any escalation
    assert_eq!(*fake.signals.lock().unwrap(), [Signal::Int]);
    drop(h);
    rt1.shutdown_background();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness_tuned(repo.path(), Some(fake.clone()), grace));
    rt2.block_on(async {
        let e = h.wait_status("g/s", &["stopped", "failed", "interrupted"], 30).await;
        assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(i64::from(Signal::Kill.exit_code()))), "{e}");
    });
    let signals = fake.signals.lock().unwrap().clone();
    assert_eq!(signals.last(), Some(&Signal::Kill), "{signals:?}");
    assert!(signals.contains(&Signal::Term), "{signals:?}");
    assert_eq!(signals.iter().filter(|&&s| s == Signal::Kill).count(), 1, "{signals:?}");
    drop(h);
    rt2.shutdown_background();
}

/// A server restart in the middle of a rebase: the next server undoes what git left (the temporary commit of the
/// uncommitted changes) and records the base the branch really has: the old one if the rebase had not run, the new
/// one if it had (before, the worktree kept the temporary commit and the base in the DB could be stale)
#[test]
fn a_rebase_cut_short_by_a_restart_is_finished_or_undone() {
    let repo = project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (wt_x, wt_y, old) = rt1.block_on(async {
        for name in ["x", "y"] {
            let r = h.send(Method::POST, "/api/experiments", json!({"group": "rr", "name": name})).await;
            h.wait_done(r["job"].as_i64().unwrap()).await;
        }
        let get = async |n: &str| h.get(&format!("/api/experiments/rr/{n}")).await;
        let (x, y) = (get("x").await, get("y").await);
        (PathBuf::from(x["worktree"].as_str().unwrap()), PathBuf::from(y["worktree"].as_str().unwrap()), x["base_commit"].as_str().unwrap().to_string())
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();

    std::fs::write(repo.path().join("notes.txt"), "on main\n").unwrap();
    sh(repo.path(), &["git", "add", "notes.txt"]);
    sh(repo.path(), &["git", "commit", "-q", "-m", "a note"]);
    let new = sh(repo.path(), &["git", "rev-parse", "HEAD"]);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let db = expmgr::db::Db::open(&db_path).unwrap();
    for (name, wt) in [("rr/x", &wt_x), ("rr/y", &wt_y)] {
        std::fs::write(wt.join("overlay.yaml"), "trainer:\n  max_epochs: 3\n").unwrap();
        db.set_state(&format!("rebase:{name}"), Some(&json!({"old": old, "new": new, "onto": "main"}))).unwrap();
        rt.block_on(expmgr::git::snapshot(wt, expmgr::git::REBASE_TEMP_MESSAGE)).unwrap();
    }
    // x: the server died before the rebase ran; y: after it ran, before the temporary commit was undone
    let branch = sh(&wt_y, &["git", "symbolic-ref", "--short", "HEAD"]);
    sh(&wt_y, &["git", "rebase", "-q", "--onto", &new, &old, &branch]);
    drop(db);

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        wait_until("recovered", async || {
            h.app.db().state("rebase:rr/x").unwrap().is_none() && h.app.db().state("rebase:rr/y").unwrap().is_none()
        })
        .await;
        let x = h.get("/api/experiments/rr/x").await;
        assert_eq!(x["base_commit"].as_str(), Some(old.as_str()), "{x}");
        let y = h.get("/api/experiments/rr/y").await;
        assert_eq!(y["base_commit"].as_str(), Some(new.as_str()), "{y}");
    });
    for (wt, head) in [(&wt_x, &old), (&wt_y, &new)] {
        assert_eq!(&sh(wt, &["git", "rev-parse", "HEAD"]), head);
        assert_eq!(sh(wt, &["git", "status", "--porcelain", "overlay.yaml"]), "M overlay.yaml", "the change is uncommitted again");
    }
    drop(h);
    rt2.shutdown_background();
}

/// Restart: a stopped training without a checkpoint cannot be resumed; restarting keeps its run aside, makes it an
/// editable draft again with the same branch, and it can be queued and run once more
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_finished_run_without_checkpoint_is_restarted() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    let h = harness_with(repo.path(), Some(fake.clone())).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "r"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
    let e = h.wait_status("g/r", &["running"], 60).await;
    let (run_dir, branch) = (PathBuf::from(e["run_dir"].as_str().unwrap()), e["branch"].clone());
    std::fs::write(run_dir.join("run.log.marker"), "the first run").unwrap();
    h.send(Method::POST, "/api/experiments/g/r/stop", json!({})).await;
    let e = h.wait_status("g/r", &["stopped"], 30).await;
    assert_eq!(e["resumable"], false, "{e}");
    let (status, body) = h.call(Method::POST, "/api/experiments/g/r/resume", None, true).await;
    assert!(status.is_client_error() && body.to_string().contains("restart it"), "{body}");

    let old = h.send(Method::POST, "/api/experiments/g/r/restart", json!({})).await["old_run"].as_str().unwrap().to_string();
    assert!(Path::new(&old).join("run.log.marker").exists() && !run_dir.exists(), "the old run is kept aside: {old}");
    assert!(Path::new(&old).file_name().unwrap().to_string_lossy().starts_with("run.stopped-"), "{old}");
    let e = h.get("/api/experiments/g/r").await;
    assert_eq!((e["status"].as_str(), &e["branch"], &e["snapshot_commit"], &e["exit_code"]), (Some("draft"), &branch, &Value::Null, &Value::Null), "{e}");
    // Editable again, and it runs once more
    let config = h.get("/api/experiments/g/r/config").await.as_str().unwrap().to_string();
    let (status, _) = h.call(Method::PUT, "/api/experiments/g/r/config", Some(Value::String(config)), true).await;
    assert!(status.is_success());
    *fake.ended.lock().unwrap() = None;
    h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
    h.wait_status("g/r", &["running"], 60).await;
    assert_eq!(fake.spawned.lock().unwrap().len(), 2);
    // Only a finished-for-now run can be restarted
    let (status, _) = h.call(Method::POST, "/api/experiments/g/r/restart", None, true).await;
    assert!(status.is_client_error());
}

/// A resume continues the checkpoint with the code it was trained with: after the worktree changed, it is refused
/// (and says to restart or fork); with the code unchanged it runs
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_resume_refuses_changed_code() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    let h = harness_with(repo.path(), Some(fake.clone())).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "c"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/g/c/start?validate=0", json!({})).await;
    let e = h.wait_status("g/c", &["running"], 60).await;
    let (run_dir, worktree) = (PathBuf::from(e["run_dir"].as_str().unwrap()), PathBuf::from(e["worktree"].as_str().unwrap()));
    std::fs::create_dir_all(run_dir.join("checkpoints")).unwrap();
    std::fs::write(run_dir.join("checkpoints/last.ckpt"), "weights").unwrap();
    h.send(Method::POST, "/api/experiments/g/c/stop", json!({})).await;
    h.wait_status("g/c", &["stopped"], 30).await;

    // The code changes in the worktree (as an agent fixing a bug in place would)
    let original = std::fs::read_to_string(worktree.join("overlay.yaml")).unwrap();
    std::fs::write(worktree.join("overlay.yaml"), "trainer:\n  max_epochs: 9\n").unwrap();
    *fake.ended.lock().unwrap() = None;
    h.send(Method::POST, "/api/experiments/g/c/resume", json!({})).await;
    let e = h.wait_status("g/c", &["failed", "running"], 60).await;
    assert_eq!(e["status"], "failed", "{e}");
    assert!(e["error"].as_str().unwrap().contains("code in the worktree changed"), "{e}");
    assert_eq!(fake.spawned.lock().unwrap().len(), 1, "nothing was launched");

    // Back to the run's code: the resume runs
    std::fs::write(worktree.join("overlay.yaml"), original).unwrap();
    h.send(Method::POST, "/api/experiments/g/c/resume", json!({})).await;
    h.wait_status("g/c", &["running"], 60).await;
    assert_eq!(fake.spawned.lock().unwrap().len(), 2);
}

/// B15: a queued experiment was validated with its config; a changed config sends it back to draft (an unchanged save
/// keeps it queued)
#[tokio::test]
async fn editing_a_queued_config_sends_it_back_to_draft() {
    let repo = project();
    let h = harness(repo.path()).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "q"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/q/start?validate=0", json!({})).await;
    assert_eq!(h.get("/api/experiments/g/q").await["status"], "queued");
    let config = h.app.read_config("g/q").unwrap();

    assert_eq!(h.app.write_config("g/q", &config).unwrap().as_str(), "queued", "unchanged");
    assert_eq!(h.app.write_config("g/q", &format!("{config}\n# edited\n")).unwrap().as_str(), "draft");
    let e = h.get("/api/experiments/g/q").await;
    assert_eq!((e["status"].as_str(), &e["queue_pos"]), (Some("draft"), &Value::Null), "{e}");
}

/// The jobs of the Data page under names of the toy's own
const TOY_DATA_JOBS: &str = r#"
[datasets.jobs]
build = "toy.make"
sync = "toy.copy"
remove = "toy.drop"
[[jobs]]
kind = "toy.make"
argv = ["true"]
params = [{ name = "version", type = "enum", choices = ["v1.0-trainval"] }, { name = "parts", type = "multi", choices = ["1", "2", "3"], label = "Which parts" }]
[[jobs]]
kind = "toy.copy"
argv = ["true"]
params = [{ name = "src", type = "string" }, { name = "dst", type = "string" }, { name = "splits", type = "string" }, { name = "chunks", type = "string" }]
[[jobs]]
kind = "toy.drop"
argv = ["true"]
params = [{ name = "location", type = "string" }, { name = "splits", type = "string" }, { name = "chunks", type = "string" }, { name = "allow_last_copy", type = "bool" }]
"#;

/// T6: every page of the web UI on a phone and a desktop viewport, without JavaScript errors or cut off content
/// (`dev/ui_check.py`, headless Chrome), against a server with a finished toy run. Needs Chrome, hence opt-in:
/// `cargo test --test lifecycle -- --ignored web_pages` (CI runs it)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn web_pages_have_no_errors() {
    let repo = project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_DATA_JOBS}")).unwrap();
    let h = harness(repo.path()).await;
    // A group with a baseline of 3 epochs: a run stopped early, a longer one and one without a common epoch
    let base = imported_run(&h, "cmp", "base", 10, &[(0, 0.1), (1, 0.2), (2, 0.3)]);
    imported_run(&h, "cmp", "short", 10, &[(0, 0.15)]);
    imported_run(&h, "cmp", "long", 10, &[(0, 0.1), (1, 0.2), (2, 0.25), (3, 0.5)]);
    imported_run(&h, "cmp", "apart", 10, &[(7, 0.9)]);
    h.send(Method::PATCH, "/api/groups/cmp", json!({"baseline": base})).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a", "config_files": ["overlay.yaml"]})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let r = h.send(Method::POST, "/api/experiments/g/a/start", json!({})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert_eq!(h.wait_status("g/a", &["finished", "failed"], 180).await["status"], "finished");
    // A draft next to it (another set of buttons and tabs)
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "b", "from": "g/a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    // Preparations that go on, with more names than fit into the header, and one that failed, each with the log of an
    // earlier run
    for (name, status, build) in [
        ("p", "preparing", "== build the extension"),
        ("f", "failed", "== push\nfailed: no route to the host"),
        ("decoder-6-layers-focal-heatmap-warmup-20ep", "preparing", "== build the extension"),
        ("decoder-6-layers-gaussian-heatmap-warmup-20ep", "preparing", "== build the extension"),
    ] {
        let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name, "from": "g/a"})).await;
        h.wait_done(r["job"].as_i64().unwrap()).await;
        let run = h.app.settings.experiment_dir(&format!("g/{name}")).join("run");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join("run.log"), "an earlier run").unwrap();
        // A coarse file clock must not give both logs one time
        tokio::time::sleep(Duration::from_millis(50)).await;
        std::fs::write(run.join("build.log"), build).unwrap();
        rusqlite::Connection::open(h.app.settings.db_path())
            .unwrap()
            .execute("UPDATE experiments SET status = ? WHERE name = ?", [status, &format!("g/{name}")])
            .unwrap();
    }
    // The project gets its analysis now: the worktrees of a and b lack it
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_DATA_JOBS}{TOY_MODULE_ANALYSIS}")).unwrap();
    std::fs::write(repo.path().join("toy_project/analysis.py"), "").unwrap();
    h.send(Method::POST, "/api/reload", json!({})).await;
    // Two ledgers for the duel: B numbers its classes differently and has one A lacks
    let run = h.get("/api/experiments/g/a").await["run_dir"].as_str().unwrap().to_string();
    duel_ledger(&Path::new(&run).join("ledgers/a.db"), &["car", "bus"], &[(0, 1.0, 2.0), (1, 5.0, 5.0)]);
    duel_ledger(&Path::new(&run).join("ledgers/b.db"), &["bus", "car", "bicycle"], &[(1, 1.0, 2.0), (0, 5.0, 5.0), (2, 9.0, 9.0)]);
    // b.db, the newer one and so run A of the page, has levels; a.db is from the same code and a model without levels
    let levels = |file: &str, sql: &str| rusqlite::Connection::open(Path::new(&run).join(file)).unwrap().execute_batch(sql).unwrap();
    levels("ledgers/a.db", "ALTER TABLE dets ADD COLUMN level INTEGER; INSERT INTO meta VALUES ('levels', 'null');");
    levels("ledgers/b.db", r#"ALTER TABLE dets ADD COLUMN level INTEGER; UPDATE dets SET level = min(k, 1);
        UPDATE meta SET value = '2.0' WHERE key = 'created';
        INSERT INTO meta VALUES ('levels', '{"names": ["l0", "<b>l1</b>"], "rule": "the toy head"}');"#);
    // A frame with two named channels and an annotated region (a front-camera dataset): 4 points (x, y, z, intensity,
    // timestamp as from expmgr.pointcloud.encode_points), a target inside the region and a detection outside it
    let corners = |x: i64| json!((0..8).flat_map(|i| [x + [0, 100, 100, 0][i % 4], [0, 0, 100, 100][i % 4], (i / 4) as i64 * 100]).collect::<Vec<_>>());
    let boxes = json!({"gt": [{"c": 0, "k": corners(1000)}], "det": [{"c": 0, "s": 0.9, "k": corners(-1000)}]});
    let meta = json!({"classes": ["car"], "channels": ["intensity", "timestamp"], "dataset": "toy/front",
                      "region": {"kind": "azimuth_range", "min_deg": -40, "max_deg": 40}});
    let points = hex("789c7bc1cc000427b85e307f616460304a91f803e2579c606078c16cc420f70b008b7a08bd");
    rusqlite::Connection::open(Path::new(&run).join("metrics.db")).unwrap().execute(
        "INSERT INTO pointclouds (tag, step, epoch, wall_time, source, sample, n_points, meta, points, boxes) VALUES ('val/0', 1, 0, 0, 'val', 's', 4, ?, ?, ?)",
        rusqlite::params![meta.to_string(), points, boxes.to_string()],
    ).unwrap();

    // Two copies of the run, the group's baseline trained in another environment and one from before the record; the
    // run itself changed it on a resume. In the lists right after the run (created microseconds before it), so that the Compare
    // page takes the three
    let a = h.get("/api/experiments/g/a").await;
    let env = json!({"python": "3.9.1", "platform": "Plan9 mips", "lock_sha256": null, "key_packages": [], "packages": {"<b>old</b>": "1.0"}});
    for (i, (name, env)) in [("g-other", Some(env)), ("g-unrecorded", None)].into_iter().enumerate() {
        let dir = repo.path().join("training_logs").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let store = dir.join("metrics.db");
        std::fs::copy(Path::new(&run).join("metrics.db"), &store).unwrap();
        let conn = rusqlite::Connection::open(&store).unwrap();
        conn.execute("DELETE FROM meta WHERE key = 'environment'", []).unwrap();
        if let Some(env) = env {
            conn.execute("INSERT INTO meta VALUES ('environment', ?)", [env.to_string()]).unwrap();
            let edited = conn.execute("UPDATE meta SET value = replace(value, 'max_epochs: 2', 'max_epochs: <b>7</b>') WHERE key = 'config'", []);
            assert_eq!(edited.unwrap(), 1);
        } else {
            conn.execute("DELETE FROM events WHERE kind = 'fit_start'", []).unwrap();
        }
        let id = h.app.db().upsert_imported(name, &dir.display().to_string(), &store.display().to_string()).unwrap();
        h.app.db().update(&id, &[("created", (a["created"].as_f64().unwrap() - 1e-6 * (i + 1) as f64).into())]).unwrap();
    }
    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": "g/g-other"})).await;
    // With a record of a form this page does not know, which must not break it
    let resumes = json!([{"time": 2.0}, null, {"changes": []}, {"time": 1.0, "changes": [{"name": "toy-package", "from": "1.0", "to": "1.1"}]}]);
    rusqlite::Connection::open(Path::new(&run).join("metrics.db")).unwrap()
        .execute("INSERT INTO meta VALUES ('environment_changes', ?)", [resumes.to_string()]).unwrap();

    // A dataset with the chunk view at its full size (1,115 train chunks per copy)
    let stream = repo.path().join("litdata/nuscenes-trainval-lidar");
    std::fs::create_dir_all(&stream).unwrap();
    let descriptor = with_chunks(nuscenes_descriptor(&stream, &["1", "2", "3"], 8617, "ok"), 1115);
    std::fs::write(stream.join("dataset.json"), descriptor.to_string()).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = api::router(h.app.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, service).await.unwrap() });

    let out = tempfile::tempdir().unwrap();
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("dev/ui_check.py");
    let token = h.token.trim().to_string();
    let run = tokio::process::Command::new("python3")
        .arg(&script)
        .args([url.as_str(), token.as_str(), out.path().to_str().unwrap(), "g/a"])
        .output()
        .await
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "ui_check failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    assert!(std::fs::read_dir(out.path()).unwrap().count() >= 20, "screenshots missing:\n{stdout}");
    // On both devices a scroll that starts on a chart leaves its tooltip closed, a held or sideways finger opens it
    assert_eq!(stdout.matches("chart touch: ok").count(), 2, "{stdout}");
    // A click on a legend entry fades the other curves for 3 s, on the Metrics tab and on Compare
    assert_eq!(stdout.matches("legend fade: ok").count(), 4, "{stdout}");
    // The charts over the time trained, on both pages; Compare says which run records no launch
    let note = "No launch recorded, time since the first logged point with any pauses: g/g-unrecorded";
    assert_eq!(stdout.matches("time view: ok, note: ").count(), 4, "{stdout}");
    assert_eq!(stdout.matches(&format!("time view: ok, note: {note}")).count(), 2, "{stdout}");
    assert_eq!(stdout.matches("time view: kept").count(), 2, "{stdout}");
    // The history's differences to the baseline: at the epoch both runs have, which is shown (the line is JSON: the
    // arrows are escaped)
    let differences: Vec<&str> = stdout.lines().filter(|l| l.contains("differences: ")).collect();
    assert_eq!(differences.len(), 2, "{stdout}");
    for l in differences {
        for shown in ["\\u25b20.0500 @ep 1 better", "\\u25bc0.0500 @ep 3 worse", "n/a"] {
            assert!(l.contains(shown), "{shown} missing: {l}");
        }
    }
    // The environments: Compare names the run that differs from the first one and the one without a record, a run's page
    // its own, the difference to the baseline and what changed on a resume; package names are escaped
    for (page, shown) in [
        ("compare", ["differs from g/a: g/g-other", "Plan9 mips", "<b>old</b> 1.0 added", "not recorded: g/g-unrecorded"]),
        ("overview", ["installed", "Against baseline", "python 3.9.1", "toy-package 1.0"]),
    ] {
        let lines: Vec<String> = stdout.lines().filter(|l| l.contains(&format!("environment on {page}: "))).map(|l| l.replace("\\n", " ")).collect();
        assert_eq!(lines.len(), 2, "{stdout}");
        for l in lines {
            assert!(shown.iter().all(|s| l.contains(s)), "{shown:?}: {l}");
        }
    }
    // The header names every active experiment and moves (with reduced motion it scrolls); the click's target shows them
    // and takes another run. The Config tab has the key that differs, its values escaped, and none that all share
    assert_eq!(stdout.matches("ticker: moves").count() + stdout.matches("ticker: scrolls").count(), 2, "{stdout}");
    assert_eq!(stdout.matches("running view: Overview, 3 running").count(), 2, "{stdout}");
    let configs: Vec<&str> = stdout.lines().filter(|l| l.contains("config table: ")).collect();
    assert_eq!(configs.len(), 2, "{stdout}");
    for l in configs {
        assert!(l.contains("trainer.max_epochs") && l.contains("<b>7</b>") && !l.contains("seed_everything"), "{l}");
    }
    // The Log tab: the preparation's log while it goes on and after it failed, a log chosen by hand over a refresh, and
    // a finished run's own log (built from the cache: no switch)
    for shown in [
        "log-preparing: Preparation | Preparing: the output of a step appears when the step ends. | == build the extension",
        "log-chosen: Training | The log of an earlier run, not of the latest attempt. | an earlier run",
        "log-failed: Preparation | The preparation before the training: the extension's build, the host's setup. | == push\\nfailed: no route",
    ] {
        assert_eq!(stdout.matches(shown).count(), 2, "{shown}\n{stdout}");
    }
    // The duel matched the classes by name: car and bus are joined, the bicycle of one ledger is named and left out
    // (either ledger may be A)
    let duel = stdout.lines().find(|l| l.contains("duel warnings")).unwrap_or_default();
    assert!(duel.contains(": bicycle") && !duel.contains("same frames"), "{stdout}");
    // The level each prediction comes from, for the ledger that has levels (the names are text, not HTML) and the classes
    // both have; a click on a cell filters the page to its class and distance, a second one clears it. No card at all in
    // the duel of two ledgers without levels
    let levels: Vec<_> = stdout.lines().filter(|l| l.contains("duel levels: ")).collect();
    let shown = |l: &&&str| l.contains("the toy head") && l.contains("<b>l1</b>") && l.contains("names no levels")
        && l.contains(" m: l0 100 %, <b>l1</b> 0 % (n = 1)") && !l.contains("bicycle")
        && l.contains("filter: car \\u00b7 0\\u201310 m clear") && l.contains("in place | then all objects");
    let none = levels.iter().filter(|l| l.contains("duel levels: none")).count();
    assert!(levels.len() == 4 && levels.iter().filter(shown).count() == 2 && none == 2, "{stdout}");
    // The frame's dataset and annotated region are shown (the line is JSON: the degree signs are escaped)
    let shown = |l: &str| l.contains("pc info") && l.contains("toy/front") && l.contains("azimuth -40") && l.contains("not evaluated");
    assert!(stdout.lines().any(shown), "{stdout}");
    // Where the own code lacks the analysis, the render card and the Duel's build form say so and wait for a choice
    let choice = |l: &str| l.contains("module toy_project.analysis") && l.contains("main checkout (suggested)") && l.contains("asked\\\":true") && l.contains("ready\\\":true");
    assert_eq!(stdout.lines().filter(|l| l.contains("code choice: ") && choice(l)).count(), 4, "{stdout}");
    // The groups card: ten groups of one part each, all parts built; group 1 is held by the local copy, r2 holds one
    // of its 115 chunks (112 train, 3 val: a train chunk), the local copy lacks the train chunks of group 10. Per copy
    // the counts it holds per split
    let groups = stdout.lines().find(|l| l.contains("\"groups: ")).unwrap_or_default();
    let row = "local all \\u00b7 all r2 1/112 \\u00b7 none";
    assert!(groups.contains("1 part 1") && groups.contains(row) && groups.contains("is built"), "{groups}");
    // A click on the val underline of group 1 selects its 3 val chunks (and marks the card's val entry: they are the
    // only val chunks); the pane offers to remove them from the local copy
    let split = stdout.lines().find(|l| l.contains("split selected: ")).unwrap_or_default();
    assert!(split.contains("split selected: 3 chunks") && split.contains("remove from") && split.contains("marked 1"), "{split}\n{stdout}");
    // A click on a group opens its chunks over the page (a box per chunk and copy); Select all there opens the pane with
    // their objects per class and the copies to sync them to (r2 lacks all but one) and remove them from
    assert!(stdout.lines().any(|l| l.contains("group open: 230 chunk boxes")), "{stdout}");
    // In the open group the legend selects that group's split only (group 1: 3 val chunks)
    assert!(stdout.lines().any(|l| l.contains("overlay legend: 3 chunks")), "{stdout}");
    let pane = |l: &str| l.contains("group selected: ") && l.contains("115 chunks") && l.contains("objects per class");
    assert!(stdout.lines().any(|l| pane(l) && l.contains("sync to") && l.contains("remove from")), "{stdout}");
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// A ledger (schema expmgr.ledger/3) of one frame: one object per (class, x, y), each found by a detection
fn duel_ledger(path: &Path, classes: &[&str], objects: &[(i64, f64, f64)]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let conn = rusqlite::Connection::open(path).unwrap();
    conn.execute_batch(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
         CREATE TABLE frames (idx INTEGER PRIMARY KEY, sample TEXT, scene TEXT, n_points INTEGER, points BLOB);
         CREATE TABLE objects (frame INTEGER, k INTEGER, cls INTEGER, x REAL, y REAL, z REAL, w REAL, l REAL, h REAL,
             yaw REAL, npts INTEGER, score REAL, dist REAL, det INTEGER, score_ghost REAL, score_solo REAL, score_void REAL);
         CREATE TABLE dets (frame INTEGER, k INTEGER, cls INTEGER, score REAL, x REAL, y REAL, z REAL, w REAL, l REAL,
             h REAL, yaw REAL, obj INTEGER);
         INSERT INTO frames VALUES (0, 'tok', 'scene-1', 0, x'');",
    )
    .unwrap();
    let evaluation = json!({"rule": "center_distance", "params": {"max_distance_m": 2.0}, "label": "centre distance < 2 m",
                            "classes": classes, "region": null});
    let meta = json!({"schema": "expmgr.ledger/3", "experiment": "g/a", "model": "Toy", "ckpt": "last.ckpt", "epoch": 0,
                      "step": 1, "split": "val", "frames": 1, "classes": classes, "probes": false, "created": 1.0,
                      "dataset": {"id": "toy/v1", "stream": null, "fingerprint": "sha1:0"}, "evaluation": evaluation});
    for (k, v) in meta.as_object().unwrap() {
        conn.execute("INSERT INTO meta VALUES (?, ?)", rusqlite::params![k, v.to_string()]).unwrap();
    }
    for (k, (cls, x, y)) in objects.iter().enumerate() {
        conn.execute("INSERT INTO objects VALUES (0, ?1, ?2, ?3, ?4, 0, 1, 2, 1, 0, 10, 0.9, 0.1, ?1, NULL, NULL, NULL)",
                     rusqlite::params![k as i64, cls, x, y]).unwrap();
        conn.execute("INSERT INTO dets VALUES (0, ?1, ?2, 0.9, ?3, ?4, 0, 1, 2, 1, 0, ?1)", rusqlite::params![k as i64, cls, x, y])
            .unwrap();
    }
}

/// A project without torch or Lightning: a numpy loop (python/tests/numpy_loop.py) run by the `argv` adapter, with
/// directory checkpoints that are complete once their marker exists and a resume by step
const NUMPY_MANIFEST: &str = r#"
[project]
name = "numpy-toy"
[train]
base_config = "toy.json"
[build]
key_paths = []
[adapter]
kind = "argv"
train = ["{python}", "-P", "loop.py", "--config", "{config}"]
resume_args = ["--resume-step", "{step}"]
stop_signal = "TERM"
[adapter.checkpoints]
pattern = "step_*"
directory = true
complete = "COMMITTED"
step_after = "step_"
newest = "step"
"#;

/// The numpy loop is launched, checkpointed, stopped (with the adapter's signal) and resumed from its newest complete
/// checkpoint (an incomplete newer one is skipped), and finishes by its exit code, every step logged once
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn argv_adapter_runs_a_numpy_loop() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    std::fs::write(p.join(".gitignore"), "training_logs/\n__pycache__/\n").unwrap();
    std::fs::write(p.join("expmgr.toml"), NUMPY_MANIFEST).unwrap();
    std::fs::write(p.join("loop.py"), include_str!("../python/tests/numpy_loop.py")).unwrap();
    std::fs::write(p.join("toy.json"), r#"{"steps": 60, "every": 10, "lr": 0.1, "sleep": 0.1}"#).unwrap();
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        // In the repository's config, not per command: expmgr's own commits (the start snapshot) need it too, and a CI
        // runner has no global identity
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "config", "core.autocrlf", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(p, &args);
    }
    let h = harness(p).await;
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "n", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    // Stored as given (the response is the file's text, here JSON)
    assert_eq!(h.get("/api/experiments/n/a/config").await["every"], 10);
    // Without a resolver nothing combines configs
    let (status, body) = h.call(Method::POST, "/api/experiments", Some(json!({"group": "n", "name": "b", "config_files": ["toy.json"]})), true).await;
    let refused = if status.is_success() { h.wait_job(body["job"].as_i64().unwrap()).await.to_string() } else { body.to_string() };
    assert!(refused.contains("no config resolver"), "{refused}");

    h.send(Method::POST, "/api/experiments/n/a/start?validate=1", json!({})).await;
    let e = h.wait_status("n/a", &["running", "failed"], 60).await;
    assert_eq!(e["status"], "running", "{e}");
    let run_dir = PathBuf::from(e["run_dir"].as_str().unwrap());
    // Listed as incomplete until its commit marker is written
    wait_until("a complete checkpoint", async || h.get("/api/experiments/n/a/checkpoints").await[0]["complete"] == true).await;
    let ckpts = h.get("/api/experiments/n/a/checkpoints").await;
    assert_eq!((&ckpts[0]["path"], &ckpts[0]["step"], &ckpts[0]["complete"]), (&json!("ckpt/step_10"), &json!(10), &json!(true)), "{ckpts}");

    assert!(h.send(Method::POST, "/api/experiments/n/a/stop", json!({})).await.to_string().contains("SIGTERM"));
    let e = h.wait_status("n/a", &["stopped", "failed", "finished"], 30).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(0)), "{e}");
    let events = h.get("/api/experiments/n/a/events").await;
    let stopped = events.as_array().unwrap().iter().find(|x| x["kind"] == "stopped").unwrap_or_else(|| panic!("{events}"));
    // The adapter's stop signal; on Windows a console break, which Python sees as SIGBREAK (21)
    let received = if cfg!(windows) { 21 } else { Signal::Term.number() };
    assert_eq!(stopped["data"]["signal"], received, "the adapter's stop signal");
    let at = stopped["step"].as_i64().unwrap();
    // A newer checkpoint still being written (no marker) is not resumed from
    std::fs::create_dir_all(run_dir.join("ckpt/step_999")).unwrap();
    std::fs::write(run_dir.join("ckpt/step_999/weights.npy"), "partial").unwrap();

    let resumed = h.send(Method::POST, "/api/experiments/n/a/resume", json!({})).await;
    assert_eq!(resumed["checkpoint"], format!("ckpt/step_{at}"), "{resumed}");
    let e = h.wait_status("n/a", &["finished", "failed", "interrupted"], 60).await;
    assert_eq!(e["status"], "finished", "{e}");
    let events = h.get("/api/experiments/n/a/events").await;
    assert!(events.as_array().unwrap().iter().any(|x| x["kind"] == "resume" && x["step"] == at), "{events}");
    let scalars = h.get("/api/experiments/n/a/scalars?tags=loss").await;
    let steps: Vec<i64> = scalars["loss"].as_array().unwrap().iter().map(|p| p[0].as_i64().unwrap()).collect();
    assert_eq!(steps, (1..=60).collect::<Vec<_>>(), "every step once");
}

/// A launch cut short by a reboot (spawn wrote `.waiter`, then machine died before handle was stored): the next server
/// adopts it, polls it as gone/interrupted, and holds the queue so later queued experiments do not start ahead of it
#[test]
fn a_launch_cut_short_by_a_reboot_holds_the_queue() {
    let repo = project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (run_dir, worktree) = rt1.block_on(async {
        for name in ["w", "q"] {
            let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name})).await;
            h.wait_done(r["job"].as_i64().unwrap()).await;
        }
        let e = h.get("/api/experiments/g/w").await;
        (PathBuf::from(e["run_dir"].as_str().unwrap()), PathBuf::from(e["worktree"].as_str().unwrap()))
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();

    // g/w was Preparing and spawned its process, g/q was waiting in the queue
    {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        db.update("g/w", &[("status", "preparing".to_string().into()), ("queued_at", (expmgr::db::now() - 1.0).into())]).unwrap();
        db.enqueue("g/q").unwrap();
    }
    std::fs::create_dir_all(&run_dir).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let spec = ProcSpec {
        argv: [SH, "-c", "sleep 30"].map(String::from).into(),
        cwd: worktree,
        log: run_dir.join("run.log"),
        ..Default::default()
    };
    let spawned = rt.block_on(LocalExecutor::new(false).spawn(&spec)).unwrap();
    // Machine reboot / hard crash before handle was persisted: waiter dies without writing `.exit`
    kill_hard(pid_of(&spawned), &spec.log);
    for _ in 0..100 {
        if !expmgr::procs::alive(pid_of(&spawned)) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!run_dir.join("run.log.exit").exists());

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let w = h.wait_status("g/w", &["interrupted", "failed", "finished"], 30).await;
        assert_eq!(w["status"], "interrupted", "{w}");
        let sys = h.get("/api/system").await;
        assert_eq!(sys["queue_hold"]["reason"], "interrupted", "{sys}");
        assert_eq!(sys["queue_hold"]["experiments"], json!(["g/w"]), "{sys}");
        // Because the queue is held, g/q must not have started
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(h.get("/api/experiments/g/q").await["status"], "queued");
    });
    drop(h);
    rt2.shutdown_background();
}

/// Two pending jobs in different slots (or without a slot) whose reads/writes overlap must serialize in order rather
/// than both entering `job_starting` and livelocking on each other
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overlapping_jobs_across_slots_serialize_without_livelock() {
    let repo = job_project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let shared = root.join("shared_data");
    let marker = root.join("writer_done");
    let mut s = settings::Settings::new(repo.path()).unwrap();
    s.block_on_external = false;
    s.caffeinate = false;
    s.tick = Duration::from_millis(100);
    let app = App::new(s).unwrap();

    // Submit both BEFORE the job runner ticks so both are pending in the same `jobs_tick`
    let writer_spec = expmgr::jobs::JobSpec {
        kind: "toy.writer".into(),
        slot: Some("data".into()),
        argv: vec![SH.into(), "-c".into(), format!("sleep 0.3; touch {}", fwd(&marker))],
        cwd: root.clone(),
        writes: vec![shared.display().to_string()],
        kill_after_s: 2,
        ..Default::default()
    };
    let reader_spec = expmgr::jobs::JobSpec {
        kind: "toy.reader".into(),
        slot: Some("analysis".into()),
        argv: vec![SH.into(), "-c".into(), format!("test -f {}", fwd(&marker))],
        cwd: root.clone(),
        reads: vec![shared.display().to_string()],
        kill_after_s: 2,
        ..Default::default()
    };
    let writer_id = app.submit_job(writer_spec).unwrap();
    let reader_id = app.submit_job(reader_spec).unwrap();

    // A single tick must reserve ONLY the writer, never both overlapping jobs at once
    app.jobs_tick().await.unwrap();
    let probe = app
        .check_with_locks(expmgr::jobs::CheckResult {
            ok: true,
            writes: vec![shared.display().to_string()],
            ..Default::default()
        })
        .unwrap();
    let holders: Vec<i64> = probe["blocked_by"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|b| b["job"].as_array().and_then(|j| j[0].as_i64()))
        .collect();
    assert_eq!(holders, vec![writer_id], "only the older overlapping job should be active/starting: {probe}");

    let ticker = app.clone();
    let tick_loop = tokio::spawn(async move {
        loop {
            let _ = ticker.jobs_tick().await;
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
    });
    let wait_done = |id: i64| {
        let app = app.clone();
        async move {
            for _ in 0..100 {
                let j = app.db().job(id).unwrap().unwrap();
                if j.status != "running" {
                    return j;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            panic!("job {id} livelocked / did not finish");
        }
    };
    let w = wait_done(writer_id).await;
    let r = wait_done(reader_id).await;
    assert_eq!(w.status, "done", "writer: {}", w.log);
    assert_eq!(r.status, "done", "reader must run after writer finished: {}", r.log);
    assert!(r.started.unwrap() >= w.ended.unwrap() - 0.1, "reader started before writer ended: w={w:?} r={r:?}");

    // Also with `slot: None` (unslotted jobs)
    let marker2 = root.join("writer2_done");
    let a = app
        .submit_job(expmgr::jobs::JobSpec {
            kind: "toy.w2".into(),
            slot: None,
            argv: vec![SH.into(), "-c".into(), format!("sleep 0.2; touch {}", fwd(&marker2))],
            cwd: root.clone(),
            writes: vec![shared.display().to_string()],
            kill_after_s: 2,
            ..Default::default()
        })
        .unwrap();
    let b = app
        .submit_job(expmgr::jobs::JobSpec {
            kind: "toy.r2".into(),
            slot: None,
            argv: vec![SH.into(), "-c".into(), format!("test -f {}", fwd(&marker2))],
            cwd: root.clone(),
            reads: vec![shared.display().to_string()],
            kill_after_s: 2,
            ..Default::default()
        })
        .unwrap();
    let a = wait_done(a).await;
    let b = wait_done(b).await;
    tick_loop.abort();
    assert_eq!((a.status.as_str(), b.status.as_str()), ("done", "done"), "a={} b={}", a.log, b.log);
}

/// Two pending jobs in different slots whose combined disk need exceeds free space (while each fits alone) serialize
/// instead of permanently failing; a single job exceeding total free space still fails immediately
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disk_reservations_serialize_pending_jobs_instead_of_failing() {
    let repo = job_project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}\n[locks]\ndisk_margin_gb = 0\n")).unwrap();
    let mut s = settings::Settings::new(repo.path()).unwrap();
    s.block_on_external = false;
    s.caffeinate = false;
    s.tick = Duration::from_millis(100);
    let app = App::new(s).unwrap();

    let free = expmgr::procs::disk_free_bytes(&root).unwrap();
    assert!(free > 4 << 30, "the test needs some free space");
    let sixty = free / 2 + (1 << 30);
    let over = free.saturating_add(10 << 30);

    let disk_job = |slot: &str, name: &str, bytes: u64, cmd: &str| expmgr::jobs::JobSpec {
        kind: format!("toy.{name}"),
        slot: Some(slot.into()),
        argv: vec![SH.into(), "-c".into(), cmd.into()],
        cwd: root.clone(),
        writes: vec![root.join(name).display().to_string()],
        disk: vec![expmgr::jobs::DiskNeed { path: root.join(name).display().to_string(), bytes }],
        kill_after_s: 2,
        ..Default::default()
    };

    // Submit both before `job_runner` starts so both are pending on the same tick
    let first = app.submit_job(disk_job("data", "d1", sixty, "sleep 0.3; echo first")).unwrap();
    let second = app.submit_job(disk_job("analysis", "d2", sixty, "echo second")).unwrap();
    tokio::spawn(app.clone().job_runner());

    let wait_done = |id: i64| {
        let app = app.clone();
        async move {
            for _ in 0..100 {
                let j = app.db().job(id).unwrap().unwrap();
                if j.status != "running" {
                    return j;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            panic!("job {id} did not finish");
        }
    };
    let j1 = wait_done(first).await;
    let j2 = wait_done(second).await;
    assert_eq!(j1.status, "done", "first failed: {}", j1.log);
    assert_eq!(j2.status, "done", "second failed instead of waiting: {}", j2.log);
    assert!(j2.started.unwrap() >= j1.ended.unwrap() - 0.1, "second overlapped first: j1={j1:?} j2={j2:?}");

    // A single job exceeding total free space with reserved == 0 fails immediately
    let impossible = app.submit_job(disk_job("data", "huge", over, "echo never")).unwrap();
    let j3 = wait_done(impossible).await;
    assert_eq!(j3.status, "failed", "{j3:?}");
    assert!(j3.log.contains("not enough disk space"), "{}", j3.log);
}

/// An executor that inspects `App` state inside `spawn()`, before `job_started()` persists the handle
struct SpawnProbeExecutor {
    on_spawn: std::sync::Mutex<Option<Box<dyn Fn(&ProcSpec) + Send>>>,
}

impl Executor for SpawnProbeExecutor {
    fn id(&self) -> &str {
        "local"
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, anyhow::Result<Handle>> {
        if let Some(cb) = self.on_spawn.lock().unwrap().as_ref() {
            cb(p);
        }
        let log = p.log.display().to_string();
        Box::pin(async move {
            Handle::new("local", 1.0, json!({"pid": 4242, "log": log}))
        })
    }

    fn poll<'a>(&'a self, _h: &'a Handle) -> BoxFuture<'a, Poll> {
        Box::pin(async { Poll::single(RunState::Gone { exit: Some(0) }) })
    }

    fn sync<'a>(&'a self, _h: &'a Handle, _dir: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn fetch<'a>(&'a self, _h: &'a Handle, rel: &'a str, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<PathBuf>> {
        Box::pin(async move { Ok(dir.join(rel)) })
    }

    fn signal<'a>(&'a self, _h: &'a Handle, _sig: Signal) -> BoxFuture<'a, anyhow::Result<bool>> {
        Box::pin(async { Ok(true) })
    }

    fn checkpoints<'a>(&'a self, _h: &'a Handle, _rule: &'a expmgr::adapter::Checkpoints) -> BoxFuture<'a, anyhow::Result<Vec<Ckpt>>> {
        Box::pin(async { Ok(vec![]) })
    }
}

/// Pre-start `check` updating `writes`/`reads`/`disk` must be persisted and visible to `active_jobs` and `queue_gate`
/// BEFORE `executor.spawn()` runs
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pre_start_check_spec_update_is_visible_before_spawn() {
    let repo = job_project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let late_write = root.join("late_write");
    let late_read = root.join("late_read");
    let counter = root.join("check_count");
    let check_script = root.join("dynamic_check.sh");
    std::fs::write(
        &check_script,
        format!(
            "#!/bin/sh\nif [ ! -f {c} ]; then\n  touch {c}\n  echo '{{\"ok\": true, \"writes\": [\"{r}/initial\"]}}'\nelse\n  echo '{{\"ok\": true, \"writes\": [\"{lw}\"], \"reads\": [\"{lr}\"], \"disk\": [{{\"path\": \"{lw}\", \"bytes\": 123456}}]}}'\nfi\n",
            c = fwd(&counter),
            r = fwd(&root),
            lw = fwd(&late_write),
            lr = fwd(&late_read),
        ),
    )
    .unwrap();
    std::fs::write(repo.path().join(".local.yaml"), format!("data_root: {}\n", late_write.display())).unwrap();
    let manifest = format!(
        "{TOY_MANIFEST}{TOY_JOBS}\n[[jobs]]\nkind = \"toy.dynamic\"\nargv = [\"/bin/sh\", \"-c\", \"echo ok\"]\ncheck = [\"/bin/sh\", \"{}\"]\n",
        fwd(&check_script)
    );
    std::fs::write(repo.path().join("expmgr.toml"), manifest).unwrap();

    let probe = Arc::new(SpawnProbeExecutor { on_spawn: std::sync::Mutex::new(None) });
    let h = harness_with(repo.path(), Some(probe.clone())).await;

    // Create a draft experiment that reads `late_write` (draft so it does NOT block `toy.dynamic` from starting,
    // allowing us to inspect `queue_gate(&exp)` right at the moment `spawn()` is called)
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "e"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let exp = h.app.get("g/e").unwrap();

    let observed = Arc::new(std::sync::Mutex::new(None));
    let (app_ref, obs_ref, lw_str, lr_str) = (h.app.clone(), observed.clone(), late_write.display().to_string(), late_read.display().to_string());
    *probe.on_spawn.lock().unwrap() = Some(Box::new(move |_p| {
        // Check what concurrent gate checks see while `spawn()` is running (before `job_started()` persists handle):
        // a concurrent writer to `late_read` must be blocked, and `disk_check` must include the 123456 reservation
        let check = app_ref
            .check_with_locks(expmgr::jobs::CheckResult {
                ok: true,
                writes: vec![lr_str.clone()],
                disk: vec![expmgr::jobs::DiskNeed { path: lw_str.clone(), bytes: 1000 }],
                ..Default::default()
            })
            .unwrap();
        let qg = app_ref.queue_gate(&exp);
        *obs_ref.lock().unwrap() = Some((check, qg));
    }));

    let id = run_job(&h, "toy.dynamic", json!({})).await;
    let job = h.wait_job(id).await;
    assert_eq!(job["status"], "done", "{job}");

    let (check, qg) = observed.lock().unwrap().take().expect("spawn was called");
    let blockers = check["blocked_by"].as_array().unwrap();
    assert!(
        blockers.iter().any(|b| b["reason"].as_str().is_some_and(|r| r.contains("late_read"))),
        "pre-start check reads must block concurrent writers before spawn: {check}"
    );
    assert_eq!(
        check["disk_check"][0]["reserved"].as_u64(),
        Some(123456),
        "pre-start check disk reservation must be visible before spawn: {check}"
    );
    assert!(qg.as_deref().is_some_and(|w| w.contains("late_write")), "queue_gate saw stale spec: {qg:?}");
}

/// Two jobs in different slots whose initial specs are disjoint both enter `start_job` concurrently, and both
/// pre-start checks expand to write the same shared location: `gate_and_reserve` serializes them without double-start
/// or livelock
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_dynamic_checks_expanding_to_overlap_serialize() {
    let repo = job_project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let shared = root.join("shared_out");
    let active_lock = root.join("running.lock");
    let check_script = root.join("expand_check.sh");
    // 1st call per tag (at submission): disjoint writes; subsequent calls (pre-start): both write `shared`
    std::fs::write(
        &check_script,
        format!(
            "#!/bin/sh\ntag=\"$1\"\nif [ ! -f {r}/seen_$tag ]; then\n  touch {r}/seen_$tag\n  echo '{{\"ok\": true, \"writes\": [\"{r}/init_'\"$tag\"'\"]}}'\nelse\n  sleep 0.15\n  echo '{{\"ok\": true, \"writes\": [\"{s}\"]}}'\nfi\n",
            r = fwd(&root),
            s = fwd(&shared),
        ),
    )
    .unwrap();
    let manifest = format!(
        "{TOY_MANIFEST}{TOY_JOBS}\n\
         [[jobs]]\nkind = \"toy.exp1\"\nslot = \"data\"\nargv = [\"/bin/sh\", \"-c\", \"mkdir {l} && sleep 0.3 && rmdir {l}\"]\ncheck = [\"/bin/sh\", \"{c}\", \"one\"]\n\
         [[jobs]]\nkind = \"toy.exp2\"\nslot = \"analysis\"\nargv = [\"/bin/sh\", \"-c\", \"mkdir {l} && sleep 0.3 && rmdir {l}\"]\ncheck = [\"/bin/sh\", \"{c}\", \"two\"]\n",
        l = fwd(&active_lock),
        c = fwd(&check_script),
    );
    std::fs::write(repo.path().join("expmgr.toml"), manifest).unwrap();
    let h = harness(repo.path()).await;

    let (id1, id2) = tokio::join!(run_job(&h, "toy.exp1", json!({})), run_job(&h, "toy.exp2", json!({})));
    let (j1, j2) = tokio::join!(h.wait_job(id1), h.wait_job(id2));
    // `mkdir running.lock` fails if both processes ever overlap
    assert_eq!(j1["status"], "done", "j1 failed (concurrent overlap?): {j1}");
    assert_eq!(j2["status"], "done", "j2 failed (concurrent overlap?): {j2}");
}

/// Restarting the server around the new `job_update_spec` write:
/// - After `job_update_spec` before `job_starting`: next server starts the pending job with its refreshed spec
/// - After `spawn()` before `job_started()` with a check-refreshed spec: next server adopts the running process and
///   keeps the refreshed `writes`
#[test]
fn a_job_with_refreshed_check_spec_survives_a_restart() {
    let repo = job_project();
    let root = expmgr::files::canonicalize(repo.path()).unwrap();
    let refreshed_write = root.join("refreshed_target");
    let counter = root.join("restart_check_count");
    let check_script = root.join("restart_check.sh");
    std::fs::write(
        &check_script,
        format!(
            "#!/bin/sh\nif [ ! -f {c} ]; then\n  touch {c}\n  echo '{{\"ok\": true, \"writes\": [\"{r}/initial\"]}}'\nelse\n  echo '{{\"ok\": true, \"writes\": [\"{rw}\"], \"argv\": [\"/bin/sh\", \"-c\", \"sleep 2; echo ok\"]}}'\nfi\n",
            c = fwd(&counter),
            r = fwd(&root),
            rw = fwd(&refreshed_write),
        ),
    )
    .unwrap();
    let manifest = format!(
        "{TOY_MANIFEST}{TOY_JOBS}\n[[jobs]]\nkind = \"toy.rchk\"\nslot = \"data\"\nargv = [\"/bin/sh\", \"-c\", \"echo init\"]\ncheck = [\"/bin/sh\", \"{}\"]\n",
        fwd(&check_script)
    );
    std::fs::write(repo.path().join("expmgr.toml"), manifest).unwrap();

    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness(repo.path()));
    let (adopted_id, pending_id) = rt1.block_on(async {
        let adopted_id = run_job(&h, "toy.rchk", json!({})).await;
        wait_until("adopted_id runs", async || h.get(&format!("/api/jobs/{adopted_id}")).await["progress"]["started"].is_f64()).await;
        // Pending job with its spec already updated via `job_update_spec` before `job_starting`
        let pending_id = h
            .app
            .submit_job(expmgr::jobs::JobSpec {
                kind: "toy.pending_refreshed".into(),
                slot: Some("data".into()),
                argv: vec![SH.into(), "-c".into(), "echo pending_ok".into()],
                cwd: root.clone(),
                writes: vec![root.join("initial_pending").display().to_string()],
                kill_after_s: 2,
                ..Default::default()
            })
            .unwrap();
        let mut pspec = App::job_spec(&h.app.db().job(pending_id).unwrap().unwrap()).unwrap();
        pspec.writes = vec![refreshed_write.display().to_string()];
        h.app.db().job_update_spec(pending_id, &serde_json::to_value(&pspec).unwrap()).unwrap();
        (adopted_id, pending_id)
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt1.shutdown_background();

    // Simulate crash between `spawn()` and `job_started()` for `adopted_id` (spec already persisted before spawn)
    rusqlite::Connection::open(&db_path)
        .unwrap()
        .execute("UPDATE jobs SET executor_state = NULL, started = started - 1 WHERE id = ?", [adopted_id])
        .unwrap();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness(repo.path()));
    rt2.block_on(async {
        let j1 = h.wait_job(adopted_id).await;
        assert_eq!(j1["status"], "done", "{j1}");
        // As the check printed it
        assert_eq!(j1["spec"]["writes"], json!([fwd(&refreshed_write)]), "{j1}");
        let j2 = h.wait_job(pending_id).await;
        assert_eq!(j2["status"], "done", "{j2}");
        assert_eq!(j2["spec"]["writes"], json!([refreshed_write.display().to_string()]), "{j2}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// Creating an experiment refuses config_files outside the repository before creating a worktree, branch or DB row,
/// while allowing a valid path inside the repository (path edge cases live in `repo_config_file` unit tests).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn create_refuses_config_files_outside_repository() {
    let repo = project();
    let h = harness(repo.path()).await;

    let (status, body) = h
        .call(Method::POST, "/api/experiments", Some(json!({"group": "sec", "name": "bad", "config_files": [OUTSIDE_FILE]})), true)
        .await;
    assert!(status.is_client_error(), "expected 4xx, got {status}: {body}");
    assert!(body.to_string().contains("outside the repository"), "unexpected error body: {body}");
    assert!(!h.app.settings.experiment_dir("sec/bad").exists(), "experiment dir must not be created");
    assert_eq!(sh(repo.path(), &["git", "branch", "--list", "exp/sec/bad"]), "", "branch must not be created");
    let (get_status, _) = h.call(Method::GET, "/api/experiments/sec/bad", None, true).await;
    assert_eq!(get_status, StatusCode::NOT_FOUND, "experiment must not be registered");

    let r = h.send(Method::POST, "/api/experiments", json!({"group": "sec", "name": "ok", "config_files": ["overlay.yaml"]})).await;
    let job = h.wait_job(r["job"].as_i64().unwrap()).await;
    assert_eq!(job["status"], "done", "{job}");
    let cfg = h.get("/api/experiments/sec/ok/config").await;
    assert!(cfg.as_str().unwrap().contains("max_epochs: 2"), "{cfg}");
}

/// Stop arriving during `Preparing` after the pre-spawn check (while spawn is in flight) must not be wiped out when
/// `launch()` persists the new handle: the newly spawned training is stopped immediately
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_during_spawn_stops_the_new_training() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    *fake.spawn_gate.lock().unwrap() = Some((entered_tx, release_rx));
    let h = harness_with(repo.path(), Some(fake.clone())).await;

    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/g/a/start?validate=0", json!({})).await;

    // Wait until launch() is inside executor.spawn() (past the pre-spawn stop_requested check)
    tokio::time::timeout(Duration::from_secs(30), entered_rx).await.expect("spawn was never reached").unwrap();
    assert_eq!(h.get("/api/experiments/g/a").await["status"], "preparing");
    let res = h.send(Method::POST, "/api/experiments/g/a/stop", json!({})).await;
    assert_eq!(res["result"], "stopping the preparation", "{res}");
    // Let spawn finish and persist the handle
    let _ = release_tx.send(());

    let e = h.wait_status("g/a", &["stopped"], 10).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(130)), "{e}");
    assert_eq!(*fake.signals.lock().unwrap(), [Signal::Int]);
}

/// Repeated Stop clicks on a stubborn training escalate SIGINT -> SIGTERM -> SIGKILL via explicit `stop_stage`
/// (never shifting `stop_requested_at` backwards), return the matching signal message, and survive a restart
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_stop_escalates_sigint_sigterm_sigkill() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    fake.stubborn.store(true, std::sync::atomic::Ordering::SeqCst);
    // Long grace periods so only explicit Stop clicks trigger escalation during the test
    let h = harness_tuned(repo.path(), Some(fake.clone()), |s| {
        s.stop_grace = [Duration::from_secs(60), Duration::from_secs(60)];
    })
    .await;

    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "s"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/experiments/g/s/start?validate=0", json!({})).await;
    h.wait_status("g/s", &["running"], 30).await;

    // 1st Stop: stage 0 (SIGINT)
    let r1 = h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
    assert_eq!(r1["result"], "stopping (SIGINT)", "{r1}");
    let s1 = h.app.get("g/s").unwrap();
    assert_eq!(s1.stop_stage, 0);
    wait_until("SIGINT sent", async || fake.signals.lock().unwrap().as_slice() == [Signal::Int]).await;

    // 2nd Stop: stage 1 (SIGTERM), timestamp recorded at the transition (not shifted backwards)
    let r2 = h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
    assert_eq!(r2["result"], "stopping (SIGTERM)", "{r2}");
    let s2 = h.app.get("g/s").unwrap();
    assert_eq!(s2.stop_stage, 1);
    assert!(s2.stop_requested_at.unwrap() >= s1.stop_requested_at.unwrap());
    wait_until("SIGTERM sent", async || fake.signals.lock().unwrap().as_slice() == [Signal::Int, Signal::Term]).await;

    // 3rd Stop (immediately, no sleep needed): stage 2 (SIGKILL)
    let r3 = h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
    assert_eq!(r3["result"], "stopping (SIGKILL)", "{r3}");
    let s3 = h.app.get("g/s").unwrap();
    assert_eq!(s3.stop_stage, 2);
    let e = h.wait_status("g/s", &["stopped"], 10).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(i64::from(Signal::Kill.exit_code()))), "{e}");
    assert_eq!(*fake.signals.lock().unwrap(), [Signal::Int, Signal::Term, Signal::Kill]);
}

/// Deleting a queued experiment is refused (so delete cannot race with tick() launching it), and a panic inside
/// launch() still releases the busy mark via its RAII guard
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_refuses_queued_experiment_and_launch_panic_releases_busy() {
    let repo = project();
    let fake = Arc::new(FakeExecutor::default());
    let h = harness_with(repo.path(), Some(fake.clone())).await;

    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "q"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/q/start?validate=0", json!({})).await;
    assert_eq!(h.get("/api/experiments/g/q").await["status"], "queued");

    // Queued experiments must be stopped/unqueued before deletion
    let (status, body) = h.call(Method::DELETE, "/api/experiments/g/q", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("queued"), "{body}");
    assert_eq!(h.get("/api/experiments/g/q").await["status"], "queued");

    // A panic in launch() must still drop the busy mark so the experiment is not permanently stuck busy
    fake.panic_on_spawn.store(true, std::sync::atomic::Ordering::SeqCst);
    h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
    wait_until("preparing reached", async || h.get("/api/experiments/g/q").await["status"] == "preparing").await;
    wait_until("busy cleared after panic", async || !h.app.is_busy("g/q")).await;
}

/// A second executor, for a machine elsewhere: its processes, checkpoints and files exist only in what it reports, so
/// a test passes only if the core reaches them through it (never through a local path)
#[derive(Default)]
struct ElsewhereExecutor {
    calls: std::sync::Mutex<Vec<String>>,
    /// The exit code once its runs ended (all of them)
    ended: std::sync::Mutex<Option<i32>>,
    /// Its host does not answer a sync
    sync_fails: std::sync::atomic::AtomicBool,
    /// Its listing of checkpoints takes this long
    list_delay: std::sync::Mutex<Duration>,
    /// Its next listing of checkpoints panics
    list_panics: std::sync::atomic::AtomicBool,
}

impl ElsewhereExecutor {
    fn called(&self, what: &str) -> usize {
        self.calls.lock().unwrap().iter().filter(|c| c.starts_with(what)).count()
    }
}

impl Executor for ElsewhereExecutor {
    fn id(&self) -> &str {
        "elsewhere"
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, anyhow::Result<Handle>> {
        self.calls.lock().unwrap().push(format!("spawn {}", p.argv.join(" ")));
        Box::pin(async { Handle::new("elsewhere", 1.0, json!({"slurm_job": 77})) })
    }

    fn poll<'a>(&'a self, _h: &'a Handle) -> BoxFuture<'a, Poll> {
        self.calls.lock().unwrap().push("poll".into());
        let state = self.ended.lock().unwrap().map_or(RunState::Alive, |code| RunState::Gone { exit: Some(code) });
        // Two nodes
        Box::pin(async move { Poll { members: vec![state.clone(), state.clone()], state } })
    }

    fn signal<'a>(&'a self, _h: &'a Handle, sig: Signal) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.calls.lock().unwrap().push(format!("signal {sig}"));
        if sig == Signal::Int {
            *self.ended.lock().unwrap() = Some(130);
        }
        Box::pin(async { Ok(true) })
    }

    fn sync<'a>(&'a self, _h: &'a Handle, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        self.calls.lock().unwrap().push(format!("sync {}", dir.display()));
        let fails = self.sync_fails.load(std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move { if fails { anyhow::bail!("host far does not answer") } else { Ok(()) } })
    }

    fn checkpoints<'a>(&'a self, _h: &'a Handle, _rule: &'a expmgr::adapter::Checkpoints) -> BoxFuture<'a, anyhow::Result<Vec<Ckpt>>> {
        self.calls.lock().unwrap().push("checkpoints".into());
        if self.list_panics.swap(false, std::sync::atomic::Ordering::SeqCst) {
            panic!("injected listing panic");
        }
        let delay = *self.list_delay.lock().unwrap();
        // A directory entry (Orbax-like), on the other machine only
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Ok(vec![Ckpt { rel: "remote/5".into(), bytes: 9, mtime: 2.0, step: Some(5), complete: true }])
        })
    }

    fn fetch<'a>(&'a self, _h: &'a Handle, rel: &'a str, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<PathBuf>> {
        self.calls.lock().unwrap().push(format!("fetch {rel}"));
        Box::pin(async move {
            std::fs::create_dir_all(dir.join(rel))?;
            Ok(dir.join(rel))
        })
    }
}

/// The job of the toy project that runs elsewhere
const ELSEWHERE_JOB: &str = r#"
[[jobs]]
kind = "toy.far"
executor = "elsewhere"
argv = ["/bin/sh", "-c", "echo far"]
"#;

/// Create `g/<name>` and place it on `executor`
async fn placed(h: &Harness, name: &str, executor: &str) {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name})).await;
    assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
    h.app.db().update(&format!("g/{name}"), &[("executor", executor.to_string().into())]).unwrap();
}

/// A training placed on a second executor is launched, polled, synced, listed, fetched from and stopped through that
/// executor, never as a local process or a local checkpoint file; a checkpoint job takes the adapter's entry (a
/// directory, no `.ckpt`) and refuses anything else; a run whose executor this server lacks is reported, not finalized
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_executor_is_polled_signalled_and_listed() {
    let repo = job_project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{TOY_ANALYSIS}")).unwrap();
    let far = Arc::new(ElsewhereExecutor::default());
    let h = harness_with(repo.path(), Some(far.clone())).await;
    placed(&h, "r", "elsewhere").await;
    h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
    let e = h.wait_status("g/r", &["running"], 60).await;
    assert_eq!((e["executor"].as_str(), e["process"].as_str(), e["alive"].as_bool()), (Some("elsewhere"), Some("elsewhere"), Some(true)), "{e}");
    assert_eq!(e["executor_state"], json!({"executor": "elsewhere", "started": 1.0, "slurm_job": 77}));
    wait_until("polled and synced", async || far.called("poll") > 0 && far.called("sync") > 0).await;

    // The tick lists after its sync: until then a read may get the empty listing from before the launch
    wait_until("listed", async || h.get("/api/experiments/g/r/checkpoints").await != json!([])).await;
    let ckpts = h.get("/api/experiments/g/r/checkpoints").await;
    let listed = json!([{"path": "remote/5", "bytes": 9, "modified": 2.0, "step": 5, "complete": true, "where": "local", "pulling": false}]);
    assert_eq!(ckpts, listed);
    let (status, body) = h.call(Method::POST, "/api/experiments/g/r/render", Some(json!({"ckpt": "run.log", "indices": "1"})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("not a checkpoint of g/r"), "{body}");
    for outside in ["../g/other/run.log", "/etc/passwd"] {
        let (status, body) = h.call(Method::POST, "/api/experiments/g/r/render", Some(json!({"ckpt": outside, "indices": "1"})), true).await;
        assert!(status == StatusCode::BAD_REQUEST, "{outside}: {status} {body}");
    }
    assert_eq!(far.called("fetch"), 0, "refused before anything is fetched");
    let id = h.send(Method::POST, "/api/experiments/g/r/render", json!({"ckpt": "remote/5", "indices": "1"})).await["job"].as_i64().unwrap();
    assert_eq!(h.wait_job(id).await["status"], "done");
    assert_eq!(far.called("fetch remote/5"), 1);

    h.send(Method::POST, "/api/experiments/g/r/stop", json!({})).await;
    let e = h.wait_status("g/r", &["stopped", "failed", "interrupted"], 30).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), Some(130)), "{e}");
    assert_eq!(far.called("signal"), 1);
    assert_eq!(h.get("/api/experiments/g/r").await["resumable"], true, "by the executor's entries");

    // An executor this server does not have: the run stays as it is, with the reason
    placed(&h, "u", "nowhere").await;
    h.app.db().update("g/u", &[("status", "running".to_string().into()), ("executor_state", json!({"executor": "nowhere", "started": 1.0}).to_string().into())]).unwrap();
    wait_until("reported", async || h.get("/api/experiments/g/u").await["error"].as_str().is_some_and(|e| e.contains("no executor \"nowhere\""))).await;
    let e = h.get("/api/experiments/g/u").await;
    assert_eq!((e["status"].as_str(), &e["alive"]), (Some("running"), &Value::Null), "{e}");
    let (status, body) = h.call(Method::GET, "/api/experiments/g/u/checkpoints", None, true).await;
    assert!(!status.is_success() && body.to_string().contains("expmgr host add nowhere"), "{body}");
}

/// A refused start places nothing: `?on=` writes the executor only once the start's own checks passed, so the run
/// stays where it was
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_start_places_nothing() {
    let repo = job_project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{TOY_ANALYSIS}")).unwrap();
    let h = harness_with(repo.path(), Some(Arc::new(ElsewhereExecutor::default()))).await;
    placed(&h, "f", "local").await;
    // Failed during creation: an error without its config
    let e = h.app.get("g/f").unwrap();
    std::fs::remove_file(h.app.config_path(&e).unwrap()).unwrap();
    h.app.db().update("g/f", &[("status", "error".to_string().into())]).unwrap();
    let (status, v) = h.call(Method::POST, "/api/experiments/g/f/start?validate=0&on=elsewhere", None, true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("failed during creation"), "{v}");
    assert_eq!(h.get("/api/experiments/g/f").await["executor"], "local", "a refused start changes nothing");
}

/// After a server restart, a training and a job on a second executor are polled again through the registry (by the
/// executor id stored with them) and finish with what that executor reports
#[test]
fn runs_on_a_second_executor_are_polled_after_a_restart() {
    let repo = job_project();
    std::fs::write(repo.path().join("expmgr.toml"), format!("{TOY_MANIFEST}{TOY_JOBS}{ELSEWHERE_JOB}")).unwrap();
    let far = Arc::new(ElsewhereExecutor::default());
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness_with(repo.path(), Some(far.clone())));
    let job = rt1.block_on(async {
        placed(&h, "r", "elsewhere").await;
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
        h.wait_status("g/r", &["running"], 60).await;
        let job = run_job(&h, "toy.far", json!({})).await;
        wait_until("the job runs", async || h.get(&format!("/api/jobs/{job}")).await["progress"]["started"].is_f64()).await;
        job
    });
    drop(h);
    rt1.shutdown_background();
    assert_eq!(far.called("spawn"), 2, "{:?}", far.calls.lock().unwrap());

    // Both end while no server runs
    *far.ended.lock().unwrap() = Some(0);
    far.calls.lock().unwrap().clear();
    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness_with(repo.path(), Some(far.clone())));
    rt2.block_on(async {
        let e = h.wait_status("g/r", &["finished", "failed", "interrupted"], 30).await;
        assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("finished"), Some(0)), "{e}");
        assert_eq!(h.wait_job(job).await["status"], "done");
    });
    assert_eq!(far.called("spawn"), 0, "nothing started again");
    assert!(far.called("poll") >= 2 && far.called("sync") >= 2, "{:?}", far.calls.lock().unwrap());
    let job_dir = format!("sync {}", h.app.settings.state.join("jobs").join(job.to_string()).display());
    assert!(far.calls.lock().unwrap().contains(&job_dir), "a job syncs into its own directory: {:?}", far.calls.lock().unwrap());
    drop(h);
    rt2.shutdown_background();
}

/// Reads never wait on an executor's listing of checkpoints: with a host that takes 30 s to list them, the experiment
/// page and /system answer within the short wait, from the listing the tick made, with its age (no TTL here, so that
/// every read asks the executor)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_checkpoint_listing_does_not_delay_reads() {
    let repo = job_project();
    let far = Arc::new(ElsewhereExecutor::default());
    let h = harness_tuned(repo.path(), Some(far.clone()), |s| s.listing_ttl = Duration::ZERO).await;
    placed(&h, "r", "elsewhere").await;
    h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
    h.wait_status("g/r", &["running"], 60).await;
    wait_until("listed by the tick", async || far.called("checkpoints") > 0).await;
    *far.ended.lock().unwrap() = Some(1);
    h.wait_status("g/r", &["failed", "interrupted", "finished"], 30).await;
    h.app.db().update("g/r", &[("status", "interrupted".to_string().into())]).unwrap();
    *far.list_delay.lock().unwrap() = Duration::from_secs(30);

    let t = std::time::Instant::now();
    let (e, system) = tokio::join!(h.get("/api/experiments/g/r"), h.get("/api/system"));
    assert!(t.elapsed() < Duration::from_secs(8), "waited {:?}", t.elapsed());
    assert_eq!(e["resumable"], true, "from the cached listing: {e}");
    assert!(e["checkpoints_listed_at"].is_f64(), "with its age: {e}");
    let interrupted = &system["interrupted"][0];
    assert_eq!((interrupted["name"].as_str(), interrupted["checkpoint"].as_str()), (Some("g/r"), Some("remote/5")), "{system}");
    let t = std::time::Instant::now();
    assert_eq!(h.get("/api/experiments/g/r/checkpoints").await[0]["path"], "remote/5");
    assert!(t.elapsed() < Duration::from_secs(8), "waited {:?}", t.elapsed());
}

/// An ended run whose final sync fails is not finalized on its stale files: it stays running as "finishing" across a
/// server restart (the first failure is kept, so the bound holds), finishes once a sync succeeds, and past the bound
/// finishes with the files at hand and says so
#[test]
fn a_failed_final_sync_holds_the_finalize_across_a_restart() {
    let repo = job_project();
    let far = Arc::new(ElsewhereExecutor::default());
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(harness_with(repo.path(), Some(far.clone())));
    let since = rt1.block_on(async {
        placed(&h, "r", "elsewhere").await;
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0", json!({})).await;
        h.wait_status("g/r", &["running"], 60).await;
        far.sync_fails.store(true, std::sync::atomic::Ordering::SeqCst);
        *far.ended.lock().unwrap() = Some(0);
        let finishing = async || h.get("/api/experiments/g/r").await["error"].as_str().is_some_and(|e| e.starts_with("finishing: final sync failed"));
        wait_until("finishing", finishing).await;
        assert_eq!(h.get("/api/experiments/g/r").await["status"], "running");
        h.app.db().state("final_sync:g/r").unwrap().unwrap()["since"].as_f64().unwrap()
    });
    drop(h);
    rt1.shutdown_background();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(harness_with(repo.path(), Some(far.clone())));
    rt2.block_on(async {
        far.calls.lock().unwrap().clear();
        wait_until("synced again", async || far.called("sync") >= 2).await;
        let e = h.get("/api/experiments/g/r").await;
        assert_eq!(e["status"], "running", "still not finalized after the restart: {e}");
        assert_eq!(h.app.db().state("final_sync:g/r").unwrap().unwrap()["since"].as_f64(), Some(since), "the bound holds");

        far.sync_fails.store(false, std::sync::atomic::Ordering::SeqCst);
        let e = h.wait_status("g/r", &["finished", "failed", "interrupted"], 30).await;
        assert_eq!((e["status"].as_str(), e["exit_code"].as_i64(), &e["error"]), (Some("finished"), Some(0), &Value::Null), "{e}");
        assert!(h.app.db().state("final_sync:g/r").unwrap().is_none());

        // Past the bound: finished with what is there, and the record says why
        far.sync_fails.store(true, std::sync::atomic::Ordering::SeqCst);
        placed(&h, "b", "elsewhere").await;
        h.send(Method::POST, "/api/experiments/g/b/start?validate=0", json!({})).await;
        wait_until("b finishing", async || h.app.db().state("final_sync:g/b").unwrap().is_some()).await;
        let long_ago = json!({"since": expmgr::db::now() - 601.0, "error": "host far does not answer"});
        h.app.db().set_state("final_sync:g/b", Some(&long_ago)).unwrap();
        let e = h.wait_status("g/b", &["finished", "failed", "interrupted"], 30).await;
        assert_eq!(e["status"], "finished", "{e}");
        assert!(e["error"].as_str().is_some_and(|m| m.contains("final sync failed for 10 min")), "{e}");
    });
    drop(h);
    rt2.shutdown_background();
}

/// An ended run that is not polled (interrupted, placed elsewhere), as a restart leaves it
async fn interrupted_elsewhere(h: &Harness, name: &str) {
    placed(h, name, "elsewhere").await;
    let handle = json!({"executor": "elsewhere", "started": 1.0}).to_string();
    h.app.db().update(&format!("g/{name}"), &[("status", "interrupted".to_string().into()), ("executor_state", handle.into())]).unwrap();
}

/// An ended run's listing is cached for the TTL: repeated reads of /system ask its executor once
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ended_runs_listing_is_cached_within_its_ttl() {
    let repo = job_project();
    let far = Arc::new(ElsewhereExecutor::default());
    let h = harness_with(repo.path(), Some(far.clone())).await;
    interrupted_elsewhere(&h, "i").await;
    for _ in 0..3 {
        let system = h.get("/api/system").await;
        assert_eq!(system["interrupted"][0]["checkpoint"], "remote/5", "{system}");
    }
    assert_eq!(h.get("/api/experiments/g/i").await["resumable"], true);
    assert_eq!(far.called("checkpoints"), 1, "{:?}", far.calls.lock().unwrap());
}

/// A listing that panics does not stop the run from being listed again by the next read
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_panicking_listing_is_listed_again() {
    let repo = job_project();
    let far = Arc::new(ElsewhereExecutor::default());
    let h = harness_with(repo.path(), Some(far.clone())).await;
    interrupted_elsewhere(&h, "p").await;
    far.list_panics.store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(h.get("/api/experiments/g/p/checkpoints").await, json!([]), "nothing listed yet");
    assert_eq!(h.get("/api/experiments/g/p/checkpoints").await[0]["path"], "remote/5");
    assert_eq!(far.called("checkpoints"), 2);
}
