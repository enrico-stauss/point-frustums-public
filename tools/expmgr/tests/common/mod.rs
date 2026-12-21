//! The test server of the end-to-end tests: an App with its scheduler on a project repository, called through the
//! HTTP router with the CLI key
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use expmgr::executor::Executor;
use expmgr::{api, app::App, settings};
use http_body_util::BodyExt;
use serde_json::Value;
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
