//! End-to-end: a throwaway project repository with a toy Lightning model, the real Python side (launcher, logger,
//! callback) and the HTTP API. Covers create (overlay, fork), config edit and validation, start, the queue, the run,
//! metrics/progress, the snapshot commit, stop, unqueue and delete.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use expmgr::{api, app::App, settings};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const TOY: &str = include_str!("../python/tests/toy.py");

fn sh(dir: &Path, args: &[&str]) -> String {
    let out = std::process::Command::new(args[0]).args(&args[1..]).current_dir(dir).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    std::fs::create_dir_all(p.join("point_frustums")).unwrap();
    std::fs::create_dir_all(p.join("configs")).unwrap();
    std::fs::write(p.join(".gitignore"), "training_logs/\n*.so\n__pycache__/\n").unwrap();
    std::fs::write(p.join("point_frustums/__init__.py"), "").unwrap();
    std::fs::write(
        p.join("point_frustums/__main__.py"),
        "from pytorch_lightning.cli import LightningCLI\nLightningCLI(parser_kwargs={'parser_mode': 'omegaconf'})\n",
    )
    .unwrap();
    std::fs::write(p.join("toy.py"), TOY).unwrap();
    std::fs::write(
        p.join("configs/point_frustums.yaml"),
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
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(p, &args);
    }
    dir
}

struct Harness {
    app: Arc<App>,
    router: axum::Router,
    token: String,
}

impl Harness {
    async fn call(&self, method: Method, path: &str, body: Option<Value>, auth: bool) -> (StatusCode, Value) {
        let mut req = Request::builder().method(method).uri(path);
        if auth {
            req = req.header("Authorization", format!("Bearer {}", self.token));
        }
        let req = match body {
            Some(Value::String(text)) => req.header("Content-Type", "text/plain").body(Body::from(text)).unwrap(),
            Some(b) => req.header("Content-Type", "application/json").body(Body::from(b.to_string())).unwrap(),
            None => req.body(Body::empty()).unwrap(),
        };
        let res = self.router.clone().oneshot(req).await.unwrap();
        let status = res.status();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let value = serde_json::from_slice(&bytes).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into()));
        (status, value)
    }

    async fn get(&self, path: &str) -> Value {
        let (status, v) = self.call(Method::GET, path, None, true).await;
        assert!(status.is_success(), "GET {path}: {status} {v}");
        v
    }

    async fn send(&self, method: Method, path: &str, body: Value) -> Value {
        let (status, v) = self.call(method.clone(), path, Some(body), true).await;
        assert!(status.is_success(), "{method} {path}: {status} {v}");
        v
    }

    async fn wait_job(&self, id: i64) -> Value {
        for _ in 0..600 {
            let job = self.get(&format!("/api/jobs/{id}")).await;
            if job["status"] != "running" {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        panic!("job {id} did not finish");
    }

    async fn wait_status(&self, name: &str, wanted: &[&str], secs: u64) -> Value {
        let mut last = Value::Null;
        for _ in 0..secs * 5 {
            last = self.get(&format!("/api/experiments/{name}")).await;
            if wanted.contains(&last["status"].as_str().unwrap_or("")) {
                return last;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let log = self.get(&format!("/api/experiments/{name}/log")).await;
        panic!("{name}: status {} not in {wanted:?}\n{last}\n{}", last["status"], log["text"]);
    }
}

async fn harness(repo: &Path) -> Harness {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let python = std::env::var("EXPMGR_TEST_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|_| settings::main_checkout(&manifest).unwrap().join(".venv/bin/python"));
    let mut s = settings::Settings::new(repo).unwrap();
    s.python = python;
    s.pylib = manifest.join("python");
    s.block_on_external = false; // real trainings may run on this machine
    s.caffeinate = false;
    s.tick = Duration::from_millis(300);
    s.reimport_every = Duration::from_secs(3600);
    let app = App::new(s).unwrap();
    tokio::spawn(app.clone().scheduler());
    let token = std::fs::read_to_string(app.settings.cli_key_path()).unwrap();
    Harness { router: api::router(app.clone()), app, token }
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
    assert!(a["summary"]["nds"]["last"].as_f64().is_some());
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
    assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
    let b = h.get("/api/experiments/g/b").await;
    assert_eq!(b["base_commit"].as_str(), Some(snapshot.as_str()));
    let b_config = h.get("/api/experiments/g/b/config").await;
    assert!(b_config.as_str().unwrap().contains("log_every_n_steps: 1"));
    assert!(b_config.as_str().unwrap().contains(b["run_dir"].as_str().unwrap()));
    let diff = h.get("/api/experiments/g/b/diff").await;
    assert!(diff["config"].as_str().unwrap().contains("experiments/g/b/run"));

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
        assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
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
    let pid = c_now["pid"].as_i64().unwrap();
    // Detached: not a descendant of the server (survives it, however it is stopped)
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
    assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
    // A leftover branch without commits of its own (e.g. from an older version) is reused
    let (status, _) = h.call(Method::DELETE, "/api/experiments/g/b", None, true).await;
    assert_eq!(status, StatusCode::OK);
    sh(repo.path(), &["git", "branch", "exp/g/b", "main"]);
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "b", "parent": "g/a"})).await;
    assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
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
    assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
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
            assert_eq!(h.wait_job(r["job"].as_i64().unwrap()).await["status"], "done");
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
        (r["pid"].as_i64().unwrap(), PathBuf::from(r["run_dir"].as_str().unwrap()))
    });
    // The crash: server and training gone at once (nothing records an end)
    drop(h);
    rt1.shutdown_background();
    expmgr::procs::signal_tree(pid, libc::SIGKILL);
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
