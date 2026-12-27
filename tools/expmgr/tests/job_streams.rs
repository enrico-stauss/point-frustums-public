//! The data of a job on this machine whose run trained from a bucket: a local copy with the same data, else the bucket
//! with minted credentials, else a refusal that names the next step
#![cfg(unix)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::{Method, StatusCode};
use common::{FAKE_SECURITY, Harness, Mints, cloudflare, harness_of, script, sh};
use expmgr::jobs::Gate;
use serde_json::{Value, json};

const ROOT: &str = "s3://bucket/stream/prefix";

const MANIFEST: &str = r#"
[project]
name = "streamed"
[train]
base_config = "toy.yaml"
[build]
key_paths = []
[adapter]
kind = "argv"
train = ["{python}", "never-run.py", "{config}"]
[adapter.checkpoints]
pattern = "*.ckpt"
[adapter.stream]
root = "root"
cache_dir = "cache_dir"
cache_size = "cache_size"
[datasets]
descriptors = ["streams/*/dataset.json"]

[[jobs]]
kind = "toy.read"
scope = "checkpoint"
argv = ["{python}", "read.py", "{config}"]
"#;

/// Says what it reads, and asks for credentials twice as botocore does (at the first request, and after they expired)
const READ: &str = r#"
import configparser, json, os, shlex, subprocess, sys
print("root", next(l for l in open(sys.argv[1]) if l.startswith("root:")).split(": ", 1)[1].strip())
if "AWS_PROFILE" in os.environ:
    config = configparser.RawConfigParser()
    config.read(os.environ["AWS_CONFIG_FILE"])
    profile = config["profile " + os.environ["AWS_PROFILE"]]
    print("endpoint", profile["endpoint_url"])
    print("own keys", [os.environ[k] for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ENDPOINT_URL")])
    for _ in range(2):
        keys = json.loads(subprocess.check_output(shlex.split(profile["credential_process"])))
        print("key", keys["AccessKeyId"], "expires", "Expiration" in keys)
"#;

struct Setup {
    _dir: tempfile::TempDir,
    repo: PathBuf,
    fakes: PathBuf,
    /// The local copy of the stream
    copy: PathBuf,
    api: String,
    mints: Mints,
}

impl Setup {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let base = expmgr::files::canonicalize(dir.path()).unwrap();
        // A space: the credential command quotes its paths
        let (repo, fakes) = (base.join("the repo"), base.join("the fakes"));
        let copy = repo.join("streams/toy");
        for d in [&fakes, &copy] {
            std::fs::create_dir_all(d).unwrap();
        }
        script(&fakes.join("security"), FAKE_SECURITY);
        let config = format!("root: {ROOT}\ncache_dir: null\ncache_size: 10GB\n");
        for (file, text) in [("expmgr.toml", MANIFEST), ("read.py", READ), ("toy.yaml", &config), (".gitignore", "training_logs/\nstreams/\n")] {
            std::fs::write(repo.join(file), text).unwrap();
        }
        for args in [
            &["git", "init", "-q", "-b", "main"][..],
            &["git", "config", "user.email", "t@example.com"],
            &["git", "config", "user.name", "T"],
            &["git", "config", "commit.gpgsign", "false"],
            &["git", "add", "-A"],
            &["git", "commit", "-q", "-m", "init"],
        ] {
            sh(&repo, args);
        }
        let (api, mints) = cloudflare().await;
        Self { _dir: dir, repo, fakes, copy, api, mints }
    }

    async fn server(&self) -> Harness {
        let minter = expmgr::r2::Minter { security: self.fakes.join("security"), api: self.api.clone() };
        harness_of(&self.repo, vec![], |s| {
            s.r2_minter = minter;
            s.exe = env!("CARGO_BIN_EXE_expmgr").into();
        })
        .await
    }

    /// Describe the copies: the bucket holds `v2` of val, the local copy `val`
    fn describe(&self, val: &str) {
        let splits = |v: &str| json!({"train": {"fingerprint": "t", "bytes": 100}, "val": {"fingerprint": v, "bytes": 2_000_000_000u64}});
        let d = json!({"schema": "expmgr.dataset/1", "id": "toy/v1", "family": "toy", "version": "v1", "title": "Toy", "streams": [{"id": "s", "locations": [
            {"id": "local", "kind": "local", "uri": self.copy, "status": "ok", "splits": splits(val)},
            {"id": "r2", "kind": "s3", "uri": ROOT, "status": "ok", "splits": splits("v2")}]}]});
        std::fs::write(self.copy.join("dataset.json"), d.to_string()).unwrap();
    }
}

async fn create(h: &Harness) -> Value {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "a"})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    let e = h.get("/api/experiments/g/a").await;
    let run = Path::new(e["run_dir"].as_str().unwrap());
    std::fs::create_dir_all(run).unwrap();
    std::fs::write(run.join("last.ckpt"), "weights").unwrap();
    e
}

fn request() -> Value {
    json!({"kind": "toy.read", "experiment": "g/a", "ckpt": "last.ckpt"})
}

async fn submit(h: &Harness) -> i64 {
    h.send(Method::POST, "/api/jobs", request()).await["job"].as_i64().unwrap()
}

/// Everything the server keeps of a job
fn kept(s: &Setup, id: i64) -> String {
    let dir = s.repo.join(format!("training_logs/expmgr/jobs/{id}"));
    std::fs::read_dir(dir).unwrap().flatten().map(|f| std::fs::read_to_string(f.path()).unwrap()).collect()
}

/// A local copy with the same data is read without asking for credentials; the run's config stays as it is, and the
/// job declares what it reads. The key that names the stream is the one of the adapter the run started with
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_reads_the_local_copy_with_the_same_data() {
    let s = Setup::new().await;
    s.describe("v2");
    let h = s.server().await;
    let e = create(&h).await;
    let started_with = serde_json::to_string(&h.app.manifest().adapter).unwrap();
    h.app.db().update("g/a", &[("adapter", started_with.into())]).unwrap();
    std::fs::write(s.repo.join("expmgr.toml"), MANIFEST.replace("root = \"root\"", "root = \"data_url\"")).unwrap();
    h.send(Method::POST, "/api/reload", json!({})).await;
    let copy = s.copy.display().to_string();
    let info = h.get("/api/experiments/g/a/render-info").await;
    assert_eq!(info["data"], json!({"source": "local", "root": ROOT, "uri": copy}));
    let job = h.wait_done(submit(&h).await).await;
    let log = job["log"].as_str().unwrap();
    assert!(log.contains(&format!("root \"{copy}\"")) && log.contains("data: the local copy") && !log.contains("endpoint"), "{log}");
    assert_eq!(job["spec"]["reads"], json!([copy]));
    let config = Path::new(e["worktree"].as_str().unwrap()).join(e["config_rel"].as_str().unwrap());
    assert!(std::fs::read_to_string(config).unwrap().contains(ROOT));
    assert!(s.mints.lock().unwrap().is_empty());
}

/// Without such a copy the job reads the bucket: its profile gets fresh credentials for the stream's prefix whenever it
/// asks, and no secret is kept
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn else_a_job_reads_the_bucket_with_minted_credentials() {
    let s = Setup::new().await;
    s.describe("v1");
    let h = s.server().await;
    create(&h).await;
    let info = h.get("/api/experiments/g/a/render-info").await;
    assert_eq!(info["data"], json!({"source": "bucket", "root": ROOT, "bytes": {"train": 100, "val": 2_000_000_000u64}}));
    let id = submit(&h).await;
    let job = h.wait_done(id).await;
    let log = job["log"].as_str().unwrap();
    for said in [&format!("root {ROOT}"), "endpoint https://acc123.r2.cloudflarestorage.com", "own keys ['', '', '']", "key TMPKEY1 expires True", "key TMPKEY2 expires True"] {
        assert!(log.contains(said), "{said}:\n{log}");
    }
    assert_eq!(job["spec"]["reads"], json!([ROOT]));
    let asked = s.mints.lock().unwrap().clone();
    assert_eq!(asked[0].2["prefixes"], json!(["stream/prefix/"]));
    assert_eq!(asked[0].2["permission"], "object-read-only");
    let everything = format!("{job}{}", kept(&s, id));
    assert!(!everything.contains("TMP-SE") && !everything.contains("CF-API-TOKEN-SECRET"), "{everything}");
}

/// With neither, the job is refused when it is submitted, with what to do; the forms know it before
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_without_data_is_refused_with_the_next_step() {
    let s = Setup::new().await;
    std::fs::write(s.fakes.join("security.fail"), "").unwrap();
    let h = s.server().await;
    create(&h).await;
    let (status, body) = h.call(Method::POST, "/api/jobs", Some(request()), true).await;
    assert!(status.is_client_error() && status != StatusCode::NOT_FOUND, "{status} {body}");
    let error = body["error"].as_str().unwrap();
    assert!(error.contains(ROOT) && error.contains("Data page, Sync") && error.contains("expmgr-r2-mint"), "{error}");
    assert_eq!(h.get("/api/experiments/g/a/render-info").await["data"]["error"], error);
    let jobs = h.get("/api/jobs?experiment=g/a").await;
    assert!(jobs.as_array().unwrap().iter().all(|j| j["kind"] == "create"), "{jobs}");
}

/// The copy changed while the job waited, and another server starts it: it reads the bucket, not the changed copy
#[test]
fn a_waiting_job_chooses_its_data_again_at_the_start() {
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let fakes = runtime();
    let s = fakes.block_on(Setup::new());
    s.describe("v2");
    let rt = runtime();
    let id = rt.block_on(async {
        let h = s.server().await;
        create(&h).await;
        h.app.add_pre_start_hook(Arc::new(|_, _| Gate::Wait("closed".into())));
        let id = submit(&h).await;
        assert_eq!(h.get(&format!("/api/jobs/{id}")).await["spec"]["reads"], json!([s.copy]));
        id
    });
    drop(rt);
    s.describe("v3");
    runtime().block_on(async {
        let job = s.server().await.wait_done(id).await;
        assert!(job["log"].as_str().unwrap().contains(&format!("root {ROOT}")), "{job}");
        assert_eq!(job["spec"]["reads"], json!([ROOT]));
    });
}
