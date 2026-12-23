//! The code of the analysis jobs: a render or ledger runs in the experiment's own worktree or in another one chosen
//! for that job, is refused before it runs where the code lacks the analysis, and its results name the code

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::{Method, StatusCode};
use common::{Harness, harness_of, sh};
use expmgr::jobs::Gate;
use serde_json::{Value, json};

/// The analysis is the package `ana`; its ledger job names the code in the file
const MANIFEST: &str = r#"
[project]
name = "analysed"
[train]
base_config = "toy.json"
[build]
key_paths = []
[adapter]
kind = "argv"
train = ["{python}", "never-run.py", "{config}"]
[adapter.checkpoints]
pattern = "*.ckpt"

[[jobs]]
kind = "toy.ledger"
scope = "checkpoint"
slot = "analysis"
produces = "ledger/v1"
out = "{run_dir}/ledgers/{ckpt_stem}-{param.split}-{code}.db"
argv = ["{python}", "-P", "-m", "ana.ledger", "{out}", "{config}"]
[[jobs.params]]
name = "split"
type = "enum"
choices = ["val", "train"]
default = "val"
[[jobs.params]]
name = "frames"
type = "int"
default = 600
[[jobs.params]]
name = "probes"
type = "bool"
default = true

[[jobs]]
kind = "toy.render"
scope = "checkpoint"
produces = "frames/v1"
argv = ["{python}", "-P", "-m", "ana.render", "{metrics_db}"]
[[jobs.params]]
name = "indices"
type = "string"
[[jobs.params]]
name = "split"
type = "string"
"#;

/// Writes a ledger as analysis code from before the meta key `code` would
const LEDGER: &str = r#"
import json, os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
meta = {"created": 1, "config": sys.argv[2], "ran_in": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}
db.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
db.commit()
"#;

const RENDER: &str = r#"
import sys
from expmgr.store import MetricsStore
store = MetricsStore(sys.argv[1])
store.add_pointcloud(tag="val/0", step=1, epoch=0, source="checkpoint:last.ckpt", sample=None, n_points=0, meta={}, points=b"", boxes={})
store.close()
"#;

fn commit(repo: &Path) {
    sh(repo, &["git", "add", "-A"]);
    sh(repo, &["git", "commit", "-q", "-m", "change"]);
}

async fn create(h: &Harness, name: &str) -> Value {
    let (g, n) = name.split_once('/').unwrap();
    let r = h.send(Method::POST, "/api/experiments", json!({"group": g, "name": n})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let e = h.get(&format!("/api/experiments/{name}")).await;
    let run = Path::new(e["run_dir"].as_str().unwrap()).join("ckpts");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("last.ckpt"), "weights").unwrap();
    e
}

/// A server with g/old, created before the project had its analysis, and g/new, created after; the main checkout is
/// as g/new
async fn analysed() -> (tempfile::TempDir, Harness, Value, Value) {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path();
    std::fs::create_dir_all(repo.join("ana")).unwrap();
    for (file, text) in [("expmgr.toml", MANIFEST), ("toy.json", "{}"), ("ana/__init__.py", ""), (".gitignore", "training_logs/\n__pycache__/\n")] {
        std::fs::write(repo.join(file), text).unwrap();
    }
    sh(repo, &["git", "init", "-q", "-b", "main"]);
    for (key, value) in [("user.email", "t@example.com"), ("user.name", "T"), ("commit.gpgsign", "false"), ("core.autocrlf", "false")] {
        sh(repo, &["git", "config", key, value]);
    }
    commit(repo);
    let h = harness_of(repo, vec![], |_| {}).await;
    let old = create(&h, "g/old").await;
    std::fs::write(repo.join("ana/ledger.py"), LEDGER).unwrap();
    std::fs::write(repo.join("ana/render.py"), RENDER).unwrap();
    commit(repo);
    let new = create(&h, "g/new").await;
    (dir, h, old, new)
}

fn worktree(e: &Value) -> PathBuf {
    PathBuf::from(e["worktree"].as_str().unwrap())
}

/// The main checkout as git and the server name it
async fn main_checkout(h: &Harness) -> String {
    h.app.worktrees().await[0].display().to_string()
}

async fn refused(h: &Harness, path: &str, body: Value) -> String {
    let (status, body) = h.call(Method::POST, path, Some(body), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    body["error"].as_str().unwrap().to_string()
}

/// Start a ledger and wait for it; the job's record
async fn build(h: &Harness, name: &str, code: &str) -> Value {
    let body = json!({"ckpt": "ckpts/last.ckpt", "code": code});
    let id = h.send(Method::POST, &format!("/api/experiments/{name}/ledgers"), body).await["job"].as_i64().unwrap();
    h.wait_done(id).await
}

/// The default is the own worktree; one that lacks the analysis is refused before a job exists, with the next step.
/// Another worktree of the repository runs that one job with the experiment's own config and leaves the experiment
/// as it is; any other path is refused
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_managed_experiment_chooses_code_per_job() {
    let (_dir, h, old, new) = analysed().await;
    let main = main_checkout(&h).await;
    let ledgers = "/api/experiments/g/old/ledgers";

    let info = h.get("/api/experiments/g/old/render-info").await;
    assert_eq!((PathBuf::from(info["code"].as_str().unwrap()), info["main"].as_str()), (worktree(&old), Some(main.as_str())), "{info}");
    assert_eq!(info["jobs"]["ledger/v1"]["lacks"], "module ana.ledger", "{info}");
    let choices: Vec<PathBuf> = serde_json::from_value(info["jobs"]["frames/v1"]["worktrees"].clone()).unwrap();
    assert_eq!(choices, [PathBuf::from(&main), worktree(&new)], "those that can, the main checkout first");
    let info = h.get("/api/experiments/g/new/render-info").await;
    assert_eq!(info["jobs"]["ledger/v1"], json!({"lacks": null, "worktrees": [main]}), "{info}");

    let error = refused(&h, ledgers, json!({"ckpt": "ckpts/last.ckpt"})).await;
    assert!(error.contains("has no module ana.ledger") && error.contains(&main) && error.contains("--code"), "{error}");
    refused(&h, "/api/experiments/g/old/render", json!({"ckpt": "ckpts/last.ckpt"})).await;
    let own = old["worktree"].as_str().unwrap();
    let inside = Path::new(&main).join("ana").display().to_string();
    for other in [own, inside.as_str(), "..", "/"] {
        let error = refused(&h, ledgers, json!({"ckpt": "ckpts/last.ckpt", "code": other})).await;
        assert!(error.contains(if other == own { "has no module" } else { "is not a worktree of the repository" }), "{other}: {error}");
    }
    let started = h.get("/api/jobs?experiment=g/old").await;
    assert!(started.as_array().unwrap().iter().all(|j| j["kind"] == "create"), "{started}");

    build(&h, "g/old", &main).await;
    let built = h.get(ledgers).await;
    let meta = &built[0]["meta"];
    let same = |a: &Value, b: &Path| expmgr::files::canonicalize(Path::new(a.as_str().unwrap())).unwrap() == expmgr::files::canonicalize(b).unwrap();
    assert!(same(&meta["ran_in"], Path::new(&main)), "{meta}");
    assert!(same(&meta["config"], &worktree(&old).join(old["config_rel"].as_str().unwrap())), "{meta}");
    assert_eq!(h.get("/api/experiments/g/old").await["worktree"], old["worktree"], "the choice is the job's alone");

    build(&h, "g/new", "").await;
    let built = h.get("/api/experiments/g/new/ledgers").await;
    assert!(same(&built[0]["meta"]["ran_in"], &worktree(&new)), "{built}");
}

/// Ledgers of one checkpoint built with different code are two files that name their code, an uncommitted change
/// included; a rendered frame names it too, whatever the analysis code itself records
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn results_name_the_code_that_made_them() {
    let (_dir, h, _, new) = analysed().await;
    let main = main_checkout(&h).await;
    build(&h, "g/new", "").await;
    std::fs::write(worktree(&new).join("ana/ledger.py"), format!("{LEDGER}\n# changed\n")).unwrap();
    build(&h, "g/new", "").await;
    std::fs::write(Path::new(&main).join("toy.json"), "{\"a\": 1}").unwrap();
    commit(Path::new(&main));
    build(&h, "g/new", &main).await;

    let head = |dir: &Path| sh(dir, &["git", "rev-parse", "--short=8", "HEAD"]);
    let ledgers = h.get("/api/experiments/g/new/ledgers").await;
    let mut versions = vec![];
    for l in ledgers.as_array().unwrap() {
        let version = l["meta"]["code"]["version"].as_str().unwrap();
        assert_eq!(l["file"], format!("last-val-{version}.db"));
        versions.push((PathBuf::from(l["meta"]["code"]["worktree"].as_str().unwrap()), version.to_string()));
    }
    assert_eq!(versions.len(), 3, "{ledgers}");
    let (own, commit) = (worktree(&new), head(&worktree(&new)));
    assert!(versions.contains(&(own.clone(), commit.clone())), "{versions:?}");
    assert!(versions.iter().any(|(w, v)| *w == own && v.len() == commit.len() + 7 && v.starts_with(&commit)), "{versions:?}");
    assert!(versions.contains(&(PathBuf::from(&main), head(Path::new(&main)))), "{versions:?}");

    let body = json!({"ckpt": "ckpts/last.ckpt", "code": main});
    let id = h.send(Method::POST, "/api/experiments/g/new/render", body).await["job"].as_i64().unwrap();
    h.wait_done(id).await;
    let frame = h.get("/api/experiments/g/new/pointclouds").await[0]["id"].as_i64().unwrap();
    let meta = h.get(&format!("/api/experiments/g/new/pointclouds/{frame}/boxes")).await["meta"].take();
    assert_eq!(meta["code"], json!({"worktree": main, "version": head(Path::new(&main))}));
}

/// While a ledger waits for its slot, the same request with other code is another job; one whose code changed in the
/// meantime fails instead of naming code that did not build it, also when another server starts it
#[test]
fn a_waiting_job_keeps_the_code_it_was_submitted_with() {
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let rt = runtime();
    let (dir, own, other, gone) = rt.block_on(async {
        let (dir, h, _, new) = analysed().await;
        let main = main_checkout(&h).await;
        h.app.add_pre_start_hook(Arc::new(|_, _| Gate::Wait("closed".into())));
        let request = |code: &str| json!({"ckpt": "ckpts/last.ckpt", "code": code});
        let path = "/api/experiments/g/new/ledgers";
        let own = h.send(Method::POST, path, request("")).await["job"].as_i64().unwrap();
        let error = refused(&h, path, request("")).await;
        assert!(error.contains("already queued"), "{error}");
        let other = h.send(Method::POST, path, request(&main)).await["job"].as_i64().unwrap();
        std::fs::write(worktree(&new).join("ana/ledger.py"), format!("{LEDGER}\n# changed\n")).unwrap();
        sh(Path::new(&main), &["git", "worktree", "add", "-q", "--detach", "training_logs/short-lived"]);
        let short_lived = Path::new(&main).join("training_logs").join("short-lived");
        let gone = h.send(Method::POST, path, request(short_lived.to_str().unwrap())).await["job"].as_i64().unwrap();
        std::fs::remove_dir_all(short_lived).unwrap();
        (dir, own, other, gone)
    });
    drop(rt);
    runtime().block_on(async {
        let h = harness_of(dir.path(), vec![], |_| {}).await;
        let job = h.wait_job(own).await;
        assert!(job["status"] == "failed" && job["log"].as_str().unwrap().contains("changed while the job waited"), "{job}");
        let job = h.wait_job(gone).await;
        assert!(job["status"] == "failed" && job["log"].as_str().unwrap().contains("was deleted while the job waited"), "{job}");
        h.wait_done(other).await;
    });
}

/// An imported run remembers the worktree chosen for a render, but not one that was refused
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_imported_run_remembers_only_code_that_runs() {
    let (dir, h, old, _) = analysed().await;
    let main = main_checkout(&h).await;
    let run = expmgr::files::canonicalize(dir.path()).unwrap().join("training_logs/legacy/version_0");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("config.yaml"), "{}").unwrap();
    std::fs::write(run.join("last.ckpt"), "weights").unwrap();
    let store = run.join("metrics.db").display().to_string();
    let name = h.app.db().upsert_imported("legacy", &run.display().to_string(), &store).unwrap();
    let render = format!("/api/experiments/{name}/render");
    let error = refused(&h, &render, json!({"ckpt": "last.ckpt"})).await;
    assert!(error.contains("choose its worktree"), "{error}");
    let error = refused(&h, &render, json!({"ckpt": "last.ckpt", "code": old["worktree"]})).await;
    assert!(error.contains("has no module ana.render"), "{error}");
    assert_eq!(h.app.get(&name).unwrap().worktree, None);
    let id = h.send(Method::POST, &render, json!({"ckpt": "last.ckpt", "code": main})).await["job"].as_i64().unwrap();
    h.wait_done(id).await;
    assert_eq!(h.app.get(&name).unwrap().worktree, Some(main));
}

/// `expmgr ledger --code` and `expmgr render --code` (the real binary, over TCP)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_chooses_the_code() {
    let (dir, h, _, _) = analysed().await;
    let main = main_checkout(&h).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = expmgr::api::router(h.app.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, service).await.unwrap() });
    let cli = async |args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(["--url", &url]).args(args).env("EXPMGR_TOKEN", &h.token).current_dir(dir.path());
        cmd.output().await.unwrap()
    };
    let out = cli(&["ledger", "g/old", "--ckpt", "ckpts/last.ckpt", "--wait"]).await;
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("has no module ana.ledger"), "{out:?}");
    for command in [&["ledger", "--wait"][..], &["render"][..]] {
        let args = [command, &["g/old", "--ckpt", "ckpts/last.ckpt", "--code", &main]].concat();
        let out = cli(&args).await;
        assert!(out.status.success(), "{command:?}: {out:?}");
        let job: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(job["status"], "done", "{job}");
    }
}
