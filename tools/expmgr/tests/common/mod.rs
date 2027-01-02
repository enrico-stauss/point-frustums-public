//! The test server of the end-to-end tests: an App with its scheduler on a project repository, called through the
//! HTTP router with the CLI key
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use expmgr::executor::Executor;
use expmgr::{api, app::App, settings};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

/// On Windows the manifest and the check scripts of the repository root name `sh`, not `/bin/sh`
pub fn portable_shell(repo: &Path) {
    if cfg!(windows) {
        for entry in std::fs::read_dir(repo).unwrap().flatten() {
            let path = entry.path();
            if path.file_name().is_some_and(|n| n == "expmgr.toml") || path.extension().is_some_and(|x| x == "sh") {
                let text = std::fs::read_to_string(&path).unwrap();
                std::fs::write(&path, text.replace("\"/bin/sh\"", "\"sh\"")).unwrap();
            }
        }
    }
}

pub fn sh(dir: &Path, args: &[&str]) -> String {
    let out = std::process::Command::new(args[0]).args(&args[1..]).current_dir(dir).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// Make the directory a repository with everything in it committed. The identity is in the repository's config, not per
/// command: expmgr's own commits (the start snapshot) need it too, and a CI runner has no global one
pub fn git_init(repo: &Path) {
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "config", "core.autocrlf", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(repo, &args);
    }
}

/// The manifest of the Lightning toy (python/tests/toy.py): its own module, base config and overlay directories, a linked
/// machine-local file, no extension to build, its own key metrics
pub const TOY_MANIFEST: &str = r#"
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

pub fn project() -> tempfile::TempDir {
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
    std::fs::write(p.join("toy.py"), include_str!("../../python/tests/toy.py")).unwrap();
    std::fs::write(
        p.join("configs/toy.yaml"),
        "seed_everything: 0\ntrainer:\n  accelerator: cpu\n  max_epochs: 1\n  log_every_n_steps: 2\n  enable_progress_bar: false\n  \
         enable_model_summary: false\n  default_root_dir: /tmp/expmgr-should-be-rewritten\n  logger:\n  - class_path: pytorch_lightning.loggers.TensorBoardLogger\n    \
         init_args:\n      save_dir: /tmp/expmgr-should-be-rewritten\nmodel:\n  class_path: toy.ToyModel\ndata:\n  class_path: toy.ToyData\n",
    )
    .unwrap();
    std::fs::write(p.join("overlay.yaml"), "trainer:\n  max_epochs: 2\n").unwrap();
    git_init(p);
    dir
}

/// A project without torch or Lightning: a numpy loop (python/tests/numpy_loop.py) run by the `argv` adapter, with
/// directory checkpoints that are complete once their marker exists and a resume by checkpoint and step
pub const NUMPY_MANIFEST: &str = r#"
[project]
name = "numpy-toy"
[train]
base_config = "toy.json"
[build]
key_paths = []
[[summary]]
key = "loss"
tag = "loss"
better = "min"
[adapter]
kind = "argv"
train = ["{python}", "-P", "loop.py", "--config", "{config}"]
resume_args = ["--resume-step", "{step}"]
resume_env = { EXPMGR_RESUME = "{ckpt}" }
stop_signal = "TERM"
[adapter.checkpoints]
pattern = "step_*"
directory = true
complete = "COMMITTED"
step_after = "step_"
newest = "step"
"#;

/// NUMPY_MANIFEST with a command that checks a config
pub fn numpy_manifest_checked() -> String {
    NUMPY_MANIFEST.replace("[adapter]\n", "[adapter]\nvalidate = [\"{python}\", \"-P\", \"loop.py\", \"--config\", \"{config}\", \"--check\"]\n")
}

pub fn numpy_project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    std::fs::write(p.join(".gitignore"), "training_logs/\n__pycache__/\n").unwrap();
    std::fs::write(p.join("expmgr.toml"), NUMPY_MANIFEST).unwrap();
    std::fs::write(p.join("loop.py"), include_str!("../../python/tests/numpy_loop.py")).unwrap();
    std::fs::write(p.join("toy.json"), r#"{"steps": 60, "every": 10, "lr": 0.1, "sleep": 0.1}"#).unwrap();
    std::fs::write(p.join("train.txt"), "1 2 3 4\n").unwrap();
    git_init(p);
    dir
}

pub struct Harness {
    pub app: Arc<App>,
    pub router: axum::Router,
    pub token: String,
}

impl Harness {
    pub async fn call(&self, method: Method, path: &str, body: Option<Value>, auth: bool) -> (StatusCode, Value) {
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

    pub async fn get(&self, path: &str) -> Value {
        let (status, v) = self.call(Method::GET, path, None, true).await;
        assert!(status.is_success(), "GET {path}: {status} {v}");
        v
    }

    pub async fn send(&self, method: Method, path: &str, body: Value) -> Value {
        let (status, v) = self.call(method.clone(), path, Some(body), true).await;
        assert!(status.is_success(), "{method} {path}: {status} {v}");
        v
    }

    pub async fn wait_job(&self, id: i64) -> Value {
        for _ in 0..600 {
            let job = self.get(&format!("/api/jobs/{id}")).await;
            if job["status"] != "running" {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        panic!("job {id} did not finish");
    }

    /// Wait for a job that must succeed; its record (with the log) if it did not
    pub async fn wait_done(&self, id: i64) -> Value {
        let job = self.wait_job(id).await;
        assert_eq!(job["status"], "done", "{job}");
        job
    }

    pub async fn wait_status(&self, name: &str, wanted: &[&str], secs: u64) -> Value {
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

pub async fn harness_tuned(repo: &Path, executor: Option<Arc<dyn Executor>>, tune: impl FnOnce(&mut settings::Settings)) -> Harness {
    harness_of(repo, executor.into_iter().collect(), tune).await
}

/// A server with these executors besides the local one (one named `local` or after a host replaces it)
pub async fn harness_of(repo: &Path, executors: Vec<Arc<dyn Executor>>, tune: impl FnOnce(&mut settings::Settings)) -> Harness {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let python = std::env::var("EXPMGR_TEST_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|_| settings::main_checkout(&manifest).unwrap().join(expmgr::manifest::VENV_PYTHON));
    portable_shell(repo);
    let mut s = settings::Settings::new(repo).unwrap();
    s.python = python;
    s.pylib = manifest.join("python");
    s.block_on_external = false; // real trainings may run on this machine
    s.caffeinate = false;
    s.tick = Duration::from_millis(300);
    s.reimport_every = Duration::from_secs(3600);
    tune(&mut s);
    let app = App::with_executors(s, executors).unwrap();
    tokio::spawn(app.clone().scheduler());
    let token = std::fs::read_to_string(app.settings.cli_key_path()).unwrap();
    Harness { router: api::router(app.clone()), app, token }
}

/// A server on a TCP port, for the CLI and the browser
pub async fn listen(h: &Harness) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = h.router.clone().into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, service).await.unwrap() });
    url
}

/// Until `f` holds (30 s at most)
pub async fn wait_until(what: &str, mut f: impl AsyncFnMut() -> bool) {
    for _ in 0..300 {
        if f().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("timed out: {what}");
}

/// An imported run `<group>/<group>-<name>` that validated at the end of each of these epochs (0-based) with these
/// scores (the tag Metric/NDS/val). Returns its id
pub fn imported_run(h: &Harness, group: &str, name: &str, steps_per_epoch: i64, scores: &[(i64, f64)]) -> String {
    let run = format!("{group}-{name}");
    let dir = h.app.settings.repo.join("training_logs").join(&run);
    std::fs::create_dir_all(&dir).unwrap();
    let store = dir.join("metrics.db");
    let conn = rusqlite::Connection::open(&store).unwrap();
    conn.execute_batch(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
         CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
         CREATE TABLE scalars (tag_id INTEGER NOT NULL, step INTEGER NOT NULL, wall_time REAL NOT NULL, value REAL);
         CREATE TABLE progress (wall_time REAL NOT NULL, step INTEGER NOT NULL, epoch INTEGER NOT NULL,
                                phase TEXT NOT NULL, batch INTEGER, batches INTEGER);
         CREATE TABLE events (wall_time REAL NOT NULL, kind TEXT NOT NULL, step INTEGER, epoch INTEGER, data TEXT);
         INSERT INTO meta VALUES ('status', '\"imported\"'), ('schedule', '{\"max_epochs\": 20}');
         INSERT INTO tags VALUES (1, 'epoch'), (2, 'Metric/NDS/val');",
    )
    .unwrap();
    for (epoch, score) in scores {
        let step = (epoch + 1) * steps_per_epoch - 1;
        conn.execute("INSERT INTO scalars VALUES (1, ?1, 0, ?2), (2, ?1, 0, ?3)", rusqlite::params![step, epoch, score]).unwrap();
        conn.execute("INSERT INTO progress VALUES (0, ?, ?, 'train', NULL, NULL)", [step, *epoch]).unwrap();
    }
    h.app.db().upsert_imported(&run, &dir.display().to_string(), &store.display().to_string()).unwrap()
}

/// Make an imported run one that trained without epochs
pub fn without_epochs(h: &Harness, name: &str, total_steps: i64) {
    let conn = rusqlite::Connection::open(h.app.get(name).unwrap().metrics_db.unwrap()).unwrap();
    conn.execute_batch("DELETE FROM scalars WHERE tag_id = 1; DELETE FROM tags WHERE id = 1; UPDATE progress SET epoch = -1").unwrap();
    conn.execute("UPDATE meta SET value = ? WHERE key = 'schedule'", [json!({"total_steps": total_steps}).to_string()]).unwrap();
}

/// macOS' `security`: no Keychain item while a file `security.fail` exists
pub const FAKE_SECURITY: &str = r#"#!/bin/sh
echo "$*" >> "$(dirname "$0")/security.argv"
[ -e "$(dirname "$0")/security.fail" ] && { echo "security: The specified item could not be found in the keychain." >&2; exit 44; }
case "$*" in
  *-w*) echo "CF-API-TOKEN-SECRET" ;;
  *) echo 'keychain: "/x/login.keychain-db"'; echo '    "acct"<blob>="acc123:PARENTKEY"' ;;
esac
"#;

#[cfg(unix)]
pub fn script(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
}

/// What the fake Cloudflare API was asked: (path, Authorization header, body)
pub type Mints = Arc<Mutex<Vec<(String, String, Value)>>>;

/// Cloudflare's temp-access-credentials endpoint: the n-th answer holds TMP-SECRET-n and TMP-SESSION-n
pub async fn cloudflare() -> (String, Mints) {
    use axum::extract::{Json, Path as UrlPath};
    let mints: Mints = Arc::default();
    let seen = mints.clone();
    let route = axum::routing::post(move |UrlPath(account): UrlPath<String>, headers: axum::http::HeaderMap, Json(body): Json<Value>| {
        let seen = seen.clone();
        async move {
            let auth = headers.get("authorization").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
            let n = {
                let mut seen = seen.lock().unwrap();
                seen.push((account, auth, body));
                seen.len()
            };
            Json(json!({"success": true, "errors": [], "result": {
                "accessKeyId": format!("TMPKEY{n}"), "secretAccessKey": format!("TMP-SECRET-{n}"), "sessionToken": format!("TMP-SESSION-{n}")}}))
        }
    });
    let app = axum::Router::new().route("/client/v4/accounts/{account}/r2/temp-access-credentials", route);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}/client/v4"), mints)
}

/// The host's `python3` (and the fakes' interpreter) is the test's Python, as in tests/ssh_host.rs
#[allow(dead_code)]
pub fn host_python() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let python = std::env::var("EXPMGR_TEST_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|_| expmgr::settings::main_checkout(&manifest).unwrap().join(expmgr::manifest::VENV_PYTHON));
        let bin = std::env::temp_dir().join(format!("expmgr-colab-tests-{}", std::process::id()));
        std::fs::create_dir_all(&bin).unwrap();
        let _ = std::fs::remove_file(bin.join("python3"));
        std::os::unix::fs::symlink(&python, bin.join("python3")).unwrap();
        let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
        // SAFETY: before the test starts a process; std's own reads of the environment (Command) take its lock
        unsafe { std::env::set_var("PATH", path) };
    });
}
