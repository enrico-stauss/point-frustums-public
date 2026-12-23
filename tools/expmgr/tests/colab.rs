//! Colab hosts end to end over the `Local` transport, with fakes of the Colab CLI (its sessions in a file), macOS'
//! `security` and Cloudflare's API: no connection to a session that is not running, start and stop of a runtime, the
//! stream's minted credentials and their renewal, a lost runtime recovered from the checkpoint pulled here under the
//! restart policy (and not without it), and that no secret reaches a command line, a log, the server's state or the
//! launch record.
//!
//! Unix only, like the agent (see tests/ssh_host.rs).
#![cfg(unix)]

mod common;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::{Method, StatusCode};
use common::{Harness, harness_tuned, sh, wait_until};
use serde_json::{Value, json};

const FAKE: &str = include_str!("data/fake_training.py");

const MANIFEST: &str = r#"
[project]
name = "fake"
[train]
base_config = "fake.yaml"
[build]
key_paths = []
[worktree]
link = ["data-root.txt"]
[adapter]
kind = "argv"
train = ["{python}", "fake_training.py", "{config}"]
resume_env = { FAKE_RESUME = "{ckpt}" }
stop_signal = "INT"
[adapter.checkpoints]
pattern = "*.ckpt"
directory = false
step_after = "step="
newest = "step"
[adapter.stream]
root = "root"
cache_dir = "cache_dir"
cache_size = "cache_size"
"#;

/// The Colab CLI: sessions in `sessions` (it fails while a file `sessions.fail` exists), each call in `colab.argv`. `new` fails once per file `new.fail`, `new` and
/// `stop` wait while a file `new.slow` or `stop.slow` exists
const FAKE_COLAB: &str = r#"#!/usr/bin/env python3
import os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "colab.argv"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
state = os.path.join(here, "sessions")
names = open(state).read().split() if os.path.exists(state) else []
cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "sessions":
    if os.path.exists(os.path.join(here, "sessions.fail")):
        sys.exit("not signed in")
    print("\n".join(f"[{n}] gpu-t4-x | Hardware: T4 | Variant: GPU" for n in names) or "[colab] No active sessions found on server.")
elif cmd in ("new", "stop"):
    if cmd == "new" and os.path.exists(os.path.join(here, "new.fail")):
        os.remove(os.path.join(here, "new.fail"))
        sys.exit("no T4 available")
    while os.path.exists(os.path.join(here, cmd + ".slow")):
        time.sleep(0.1)
    name = args[args.index("-s") + 1]
    names = [n for n in names if n != name] + ([name] if cmd == "new" else [])
    open(state, "w").write("\n".join(names))
elif cmd == "usage":
    print(f"Current balance: 194.5 compute units\nUsage rate: {1.18 * len(names):.2f}/hr\nActive assignments: {len(names)}")
"#;

/// macOS' `security`: no Keychain item while a file `security.fail` exists
const FAKE_SECURITY: &str = r#"#!/bin/sh
echo "$*" >> "$(dirname "$0")/security.argv"
[ -e "$(dirname "$0")/security.fail" ] && { echo "security: The specified item could not be found in the keychain." >&2; exit 44; }
case "$*" in
  *-w*) echo "CF-API-TOKEN-SECRET" ;;
  *) echo 'keychain: "/x/login.keychain-db"'; echo '    "acct"<blob>="acc123:PARENTKEY"' ;;
esac
"#;

/// Every secret of the fakes: none may leave the secrets directory on the host
const SECRETS: [&str; 5] = ["CF-API-TOKEN-SECRET", "TMP-SECRET-1", "TMP-SESSION-1", "TMP-SECRET-2", "TMP-SESSION-2"];

struct Setup {
    _dir: tempfile::TempDir,
    repo: PathBuf,
    workdir: PathBuf,
    root: PathBuf,
    fakes: PathBuf,
}

impl Setup {
    fn secrets(&self) -> PathBuf {
        self.workdir.join(".expmgr-secrets")
    }

    fn calls(&self, tool: &str) -> String {
        std::fs::read_to_string(self.fakes.join(format!("{tool}.argv"))).unwrap_or_default()
    }

    fn run_on_host(&self, name: &str) -> PathBuf {
        self.workdir.join(format!("experiments/{name}/run"))
    }
}

/// The host's `python3` (and the fakes' interpreter) is the test's Python, as in tests/ssh_host.rs
fn host_python() {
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

fn script(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn setup(steps: u32, every: u32) -> Setup {
    host_python();
    let dir = tempfile::tempdir().unwrap();
    let base = expmgr::files::canonicalize(dir.path()).unwrap();
    let (repo, workdir, root, fakes) = (base.join("repo"), base.join("content"), base.join("root"), base.join("fakes"));
    for d in [&repo, &workdir.join("shared"), &root, &fakes] {
        std::fs::create_dir_all(d).unwrap();
    }
    script(&fakes.join("colab"), FAKE_COLAB);
    script(&fakes.join("security"), FAKE_SECURITY);
    std::fs::write(repo.join(".gitignore"), "training_logs/\n__pycache__/\ndata-root.txt\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(repo.join("fake_training.py"), FAKE).unwrap();
    let config = format!(
        "steps: {steps}\nevery: {every}\nsleep: 0.1\nprobe: {}\nroot: s3://bucket/stream/prefix\ncache_dir: null\ncache_size: 10GB\n",
        repo.join("data-root.txt").display()
    );
    std::fs::write(repo.join("fake.yaml"), config).unwrap();
    std::fs::write(repo.join("data-root.txt"), "on the server").unwrap();
    std::fs::write(workdir.join("shared/data-root.txt"), "on the host").unwrap();
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(&repo, &args);
    }
    Setup { _dir: dir, repo, workdir, root, fakes }
}

/// What the fake Cloudflare API was asked: (path, Authorization header, body)
type Mints = Arc<Mutex<Vec<(String, String, Value)>>>;

/// Cloudflare's temp-access-credentials endpoint: the n-th answer holds TMP-SECRET-n and TMP-SESSION-n
async fn cloudflare() -> (String, Mints) {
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

/// A server whose hosts are reached through `Local`, with the colab host `cb` (session s1, T4)
async fn server(s: &Setup, api: &str) -> Harness {
    let (root, fakes, api) = (s.root.clone(), s.fakes.clone(), api.to_string());
    let h = harness_tuned(&s.repo, None, move |st| {
        st.hosts_local_root = Some(root);
        st.stop_grace = [Duration::from_secs(1), Duration::from_secs(1)];
        st.colab_cli = fakes.join("colab");
        st.ssh_config = fakes.join("ssh_config");
        st.r2_minter = expmgr::r2::Minter { security: fakes.join("security"), api };
    })
    .await;
    if h.get("/api/hosts").await.as_array().unwrap().is_empty() {
        let host = json!({"alias": "cb", "workdir": s.workdir.display().to_string(), "kind": "colab", "colab_session": "s1",
                          "colab_gpu": "T4"});
        h.send(Method::POST, "/api/hosts", host).await;
    }
    h
}

async fn create(h: &Harness, name: &str, options: Value) {
    let (g, n) = name.split_once('/').unwrap();
    let r = h.send(Method::POST, "/api/experiments", json!({"group": g, "name": n, "options": options})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

async fn log_of(h: &Harness, name: &str) -> String {
    h.get(&format!("/api/experiments/{name}/log")).await["text"].as_str().unwrap_or_default().to_string()
}

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

/// The runtime is gone: its processes, its disk (/content: the run directory, the secrets, the stream cache) and the
/// session
fn lose_runtime(s: &Setup, name: &str) {
    let record: Value = serde_json::from_str(&std::fs::read_to_string(s.run_on_host(name).join(".expmgr-launch.json")).unwrap()).unwrap();
    let pid = record["pid"].as_i64().unwrap().to_string();
    let _ = std::process::Command::new("kill").args(["-KILL", &format!("-{pid}")]).status();
    let _ = std::process::Command::new("kill").args(["-KILL", &pid]).status();
    // The supervisor may still write its record as it dies
    for attempt in 0.. {
        match std::fs::remove_dir_all(s.run_on_host(name)) {
            Err(e) if attempt < 50 && e.kind() != std::io::ErrorKind::NotFound => std::thread::sleep(Duration::from_millis(100)),
            _ => break,
        }
    }
    let _ = std::fs::remove_dir_all(s.secrets());
    let _ = std::fs::remove_dir_all(s.workdir.join("cache"));
    std::fs::write(s.fakes.join("sessions"), "").unwrap();
    expmgr::executor::ssh_host::colab::forget_sessions();
}

/// No file below `dir` holds a secret
fn no_secret_in(dir: &Path) {
    for (path, _) in expmgr::files::walk([dir.to_path_buf()], |_| true) {
        let bytes = std::fs::read(&path).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        for secret in SECRETS {
            assert!(!text.contains(secret), "{secret} in {}", path.display());
        }
    }
}

/// A colab host whose session does not run is never connected to (the ProxyCommand would create a billed runtime): a
/// training waits with the reason, no runtime is started for it, a check is refused
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missing_session_is_never_connected_to() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    create(&h, "g/w", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/w/start?validate=0&on=cb", json!({})).await;
    let waiting = async || h.get("/api/experiments/g/w").await["error"].as_str().unwrap_or_default().contains("waiting for the colab session s1");
    wait_until("waiting for the session", waiting).await;
    assert_eq!(h.get("/api/experiments/g/w").await["status"], "preparing");
    let (status, v) = h.call(Method::POST, "/api/hosts/cb/check", None, true).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{v}");
    assert!(v["error"].as_str().unwrap().contains("colab session s1 is not running"), "{v}");
    // Off, not unreachable: the Hosts page says "runtime off", and the queue keeps placing trainings there to wait
    wait_until("the session asked", async || h.get("/api/hosts").await[0]["colab"]["session_running"] == false).await;
    assert!(h.get("/api/hosts").await[0]["unreachable_since"].is_null(), "{}", h.get("/api/hosts").await);
    assert!(!s.root.join(expmgr::ssh::LOCAL_COMMANDS).exists(), "no command ran on the host");
    assert!(!s.calls("colab").contains("new"), "no runtime started: {}", s.calls("colab"));
    h.send(Method::POST, "/api/experiments/g/w/stop", json!({})).await;
    let e = h.wait_status("g/w", &["stopped", "failed"], 30).await;
    assert_eq!((e["status"].as_str(), &e["error"]), (Some("stopped"), &Value::Null), "{e}");
}

/// Start, a training that streams with minted credentials (renewed when half their life is gone) into a stream cache on
/// the runtime's disk, stop; the secrets stay in the 0700 directory on the host and are deleted at the stop
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_on_a_colab_host() {
    let s = setup(60, 20);
    let (api, mints) = cloudflare().await;
    let h = server(&s, &api).await;
    let started = h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    assert_eq!(started["started"], true, "{started}");
    assert!(s.calls("colab").contains("new -s s1 --gpu T4"), "{}", s.calls("colab"));
    let shown = async || {
        let host = &h.get("/api/hosts").await[0]["colab"];
        host["session_running"] == true && host["usage"]["balance"] == 194.5
    };
    wait_until("the session and the units on the Hosts page", shown).await;

    create(&h, "g/a", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/a/start?validate=0&on=cb", json!({})).await;
    h.wait_status("g/a", &["running"], 120).await;
    // Half of their life gone: the next sync renews them
    let scope = std::fs::read_dir(s.secrets()).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "scope")).unwrap();
    let mut record: Value = serde_json::from_str(&std::fs::read_to_string(&scope).unwrap()).unwrap();
    record["expires"] = json!(expmgr::db::now() + 60.0);
    std::fs::write(&scope, record.to_string()).unwrap();
    wait_until("renewed", async || mints.lock().unwrap().len() >= 2).await;
    let e = h.wait_status("g/a", &["finished", "failed", "interrupted"], 60).await;
    assert_eq!(e["status"], "finished", "{e}");

    let log = log_of(&h, "g/a").await;
    assert!(log.contains(&format!("stream cache {}/cache size 100TB", s.workdir.display())), "{log}");
    let endpoint = "https://acc123.r2.cloudflarestorage.com";
    assert!(log.contains(&format!("session True at {endpoint}")), "the profile's credential_process:\n{log}");
    let (account, auth, body) = mints.lock().unwrap()[0].clone();
    assert_eq!((account.as_str(), auth.as_str()), ("acc123", "Bearer CF-API-TOKEN-SECRET"));
    let asked = json!({"bucket": "bucket", "parentAccessKeyId": "PARENTKEY", "permission": "object-read-only",
                       "ttlSeconds": expmgr::r2::TTL_SECONDS, "prefixes": ["stream/prefix/"]});
    assert_eq!(body, asked);
    let creds = std::fs::read_dir(s.secrets()).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "json")).unwrap();
    assert_eq!((mode(&s.secrets()), mode(&creds)), (0o700, 0o600));
    assert!(std::fs::read_to_string(&creds).unwrap().contains("TMP-SECRET-2"), "the renewed ones");

    // Nothing secret outside the secrets directory: command lines on the host and of the fakes, the server's state,
    // the run (logs, store), the launch record on the host
    let run = PathBuf::from(e["run_dir"].as_str().unwrap());
    for dir in [&h.app.settings.state, &run, &s.run_on_host("g/a"), &s.root] {
        no_secret_in(dir);
    }
    for tool in ["colab", "security"] {
        let calls = s.calls(tool);
        assert!(SECRETS.iter().all(|x| !calls.contains(x)), "{tool}: {calls}");
    }
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
    assert!(!s.secrets().exists(), "the token and credentials are deleted at the stop");
    assert!(s.calls("colab").contains("stop -s s1"));
}

/// Under restart policy `restart-from-checkpoint` a lost runtime is recovered: queued again (across a server restart),
/// a new runtime started, the newest checkpoint pulled here uploaded into its empty run directory and resumed. The history stays whole: the store here is uploaded before the resume, and the log goes on after a
/// marker from the new runtime's first byte
#[test]
fn a_lost_runtime_recovers_under_the_policy() {
    let s = setup(80, 10);
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(3).enable_all().build().unwrap();
    let stub = runtime();
    let (api, _) = stub.block_on(cloudflare());
    let rt = runtime();
    let h = rt.block_on(server(&s, &api));
    let (db_path, kept) = rt.block_on(async {
        h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
        create(&h, "g/r", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0&on=cb", json!({})).await;
        let e = h.wait_status("g/r", &["running"], 120).await;
        let kept = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt/step=30.ckpt");
        wait_until("a checkpoint pulled here", async || kept.exists()).await;
        let synced = async || h.get("/api/experiments/g/r/scalars?tags=loss").await["loss"].as_array().is_some_and(|a| a.len() >= 35);
        wait_until("the history synced", synced).await;
        // Held, so the recovery waits through a server restart
        h.send(Method::POST, "/api/queue/hold", json!({})).await;
        lose_runtime(&s, "g/r");
        let e = h.wait_status("g/r", &["queued", "interrupted", "failed"], 60).await;
        assert_eq!((e["status"].as_str(), &e["options"]["recover"]), (Some("queued"), &json!(true)), "{e}");
        (h.app.settings.db_path(), kept)
    });
    assert!(db_path.exists() && kept.exists());
    drop(h);
    rt.shutdown_background();

    let rt = runtime();
    let h = rt.block_on(server(&s, &api));
    rt.block_on(async {
        assert_eq!(h.get("/api/experiments/g/r").await["status"], "queued");
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        let e = h.wait_status("g/r", &["finished", "failed", "interrupted", "stopped"], 120).await;
        assert_eq!(e["status"], "finished", "{e}");
        assert_eq!(s.calls("colab").matches("new -s s1").count(), 2, "a new runtime for the recovery: {}", s.calls("colab"));
        let run = PathBuf::from(e["run_dir"].as_str().unwrap());
        let build = std::fs::read_to_string(run.join("build.log")).unwrap();
        assert!(build.contains("upload the checkpoint ckpt/step=") && build.contains("upload the run's store"), "{build}");
        let log = log_of(&h, "g/r").await;
        let resumed = log.find(&format!("resumed from {}/ckpt/step=", s.run_on_host("g/r").display())).expect(&log);
        let marker = log.find("the run goes on in a new log on cb").expect(&log);
        let first = log.find("probe on the host").unwrap();
        assert!(first < marker && marker < resumed, "both parts, in order:\n{log}");
        assert_eq!(log.matches("run dir ").count(), 2, "no part twice, nothing from the middle:\n{log}");
        let losses = h.get("/api/experiments/g/r/scalars?tags=loss").await["loss"].clone();
        let steps: std::collections::BTreeSet<i64> = losses.as_array().unwrap().iter().filter_map(|p| p["step"].as_i64().or(p[0].as_i64())).collect();
        assert_eq!(steps, (1..=80).collect(), "the whole history here");
        assert!(e["error"].is_null(), "{e}");
    });
    drop(h);
    rt.shutdown_background();
}

/// A recovery stopped while its new runtime is being started ends at once and stays stopped. The start goes on to its
/// end, so that the runtime is known (idle stop, `host stop`), and a resume by hand uses it instead of a further one
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stopped_recovery_leaves_a_known_runtime() {
    let s = setup(60, 10);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/c", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    h.send(Method::POST, "/api/experiments/g/c/start?validate=0&on=cb", json!({})).await;
    let e = h.wait_status("g/c", &["running"], 120).await;
    let kept = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt/step=10.ckpt");
    wait_until("a checkpoint pulled here", async || kept.exists()).await;
    std::fs::write(s.fakes.join("new.slow"), "").unwrap();
    lose_runtime(&s, "g/c");
    let starts = || s.calls("colab").matches("new -s s1").count();
    wait_until("the recovery's start", async || starts() == 2).await;

    h.send(Method::POST, "/api/experiments/g/c/stop", json!({})).await;
    let e = h.wait_status("g/c", &["stopped", "failed", "running"], 10).await;
    assert_eq!((e["status"].as_str(), e["options"].get("recover"), &e["error"]), (Some("stopped"), None, &Value::Null), "{e}");
    assert!(s.fakes.join("new.slow").exists(), "stopped while the runtime was still starting");
    std::fs::remove_file(s.fakes.join("new.slow")).unwrap();
    wait_until("the started runtime", async || std::fs::read_to_string(s.fakes.join("sessions")).unwrap().contains("s1")).await;
    wait_until("the runtime seen", async || h.get("/api/hosts").await[0]["colab"]["session_running"] == true).await;
    assert_eq!(h.get("/api/experiments/g/c").await["status"], "stopped", "the policy does not queue it again");

    h.send(Method::POST, "/api/experiments/g/c/resume", json!({})).await;
    let e = h.wait_status("g/c", &["finished", "failed", "interrupted", "stopped"], 120).await;
    assert_eq!((e["status"].as_str(), starts()), (Some("finished"), 2), "{e}");
}

/// Without the policy a lost runtime leaves the run interrupted, and nothing starts a new runtime
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_the_policy_a_lost_runtime_stays_lost() {
    let s = setup(100000, 1000);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/n", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/n/start?validate=0&on=cb", json!({})).await;
    h.wait_status("g/n", &["running"], 120).await;
    lose_runtime(&s, "g/n");
    let e = h.wait_status("g/n", &["interrupted", "failed", "queued"], 60).await;
    assert_eq!(e["status"], "interrupted", "{e}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(h.get("/api/experiments/g/n").await["status"], "interrupted");
    assert_eq!(s.calls("colab").matches("new -s s1").count(), 1, "{}", s.calls("colab"));
}

/// An ssh host beside the colab host, reached through `Local` as well (its own workdir)
async fn add_ssh_host(h: &Harness, s: &Setup, alias: &str) {
    let workdir = s.workdir.with_file_name(alias);
    std::fs::create_dir_all(workdir.join("shared")).unwrap();
    std::fs::write(workdir.join("shared/data-root.txt"), "on the host").unwrap();
    h.send(Method::POST, "/api/hosts", json!({"alias": alias, "workdir": workdir.display().to_string()})).await;
}

fn colab_calls(s: &Setup, what: &str) -> usize {
    s.calls("colab").matches(what).count()
}

/// Without the Keychain item nothing is minted, and the training runs with the host's own AWS configuration: its launch
/// names no profile of expmgr (review of #162, finding 1)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_the_keychain_item_the_host_own_aws_configuration_applies() {
    let s = setup(10, 5);
    let (api, mints) = cloudflare().await;
    std::fs::write(s.fakes.join("security.fail"), "").unwrap();
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/k", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/k/start?validate=0&on=cb", json!({})).await;
    let e = h.wait_status("g/k", &["finished", "failed", "interrupted"], 120).await;
    let log = log_of(&h, "g/k").await;
    assert_eq!(e["status"], "finished", "{e}\n{log}");
    assert!(log.contains("aws env []"), "no AWS_* variable of expmgr:\n{log}");
    let build = std::fs::read_to_string(PathBuf::from(e["run_dir"].as_str().unwrap()).join("build.log")).unwrap();
    assert!(build.contains("the host's own AWS configuration applies"), "{build}");
    assert!(mints.lock().unwrap().is_empty());
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
}

/// A colab host whose runtime is off does not hide an ssh host that does not answer (finding 2)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unreachable_ssh_host_stays_unreachable_beside_a_colab_host() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    add_ssh_host(&h, &s, "zz").await;
    h.app.db().host_checked("zz", &Err(anyhow::anyhow!("ssh: connect to host zz: Connection timed out"))).unwrap();
    wait_until("the session asked", async || h.get("/api/hosts").await[0]["colab"]["session_running"] == false).await;
    let hosts = h.get("/api/hosts").await;
    let row = |alias: &str| hosts.as_array().unwrap().iter().find(|x| x["alias"] == alias).unwrap().clone();
    assert!(row("zz")["unreachable_since"].is_f64(), "{hosts}");
    assert!(row("cb")["unreachable_since"].is_null(), "{hosts}");
}

/// `any-remote` does not wait for a colab runtime that is off while another host is free and answers (finding 5); an
/// explicit placement still waits for it
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn any_remote_does_not_wait_for_a_colab_runtime_that_is_off() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    add_ssh_host(&h, &s, "zz").await;
    create(&h, "g/x", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/x/start?validate=0&on=any-remote", json!({})).await;
    let e = h.wait_status("g/x", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!((e["status"].as_str(), e["executor"].as_str()), (Some("finished"), Some("zz")), "{e}");
    assert_eq!(colab_calls(&s, "new -s"), 0, "{}", s.calls("colab"));
}

/// The guard before a connection asks the CLI, not the list the views reuse: a session gone a moment ago is not
/// connected to (finding 4). Without `forget_sessions`, as when a runtime dies by itself
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_guard_asks_the_cli_each_time() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    let (status, v) = h.call(Method::POST, "/api/hosts/cb/check", None, true).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let commands = || std::fs::read_to_string(s.root.join(expmgr::ssh::LOCAL_COMMANDS)).unwrap_or_default().lines().count();
    let before = commands();
    assert!(before > 0);
    std::fs::write(s.fakes.join("sessions"), "").unwrap();
    let (status, v) = h.call(Method::POST, "/api/hosts/cb/check", None, true).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{v}");
    assert!(v["error"].as_str().unwrap().contains("colab session s1 is not running"), "{v}");
    assert_eq!(commands(), before, "no command ran on the host");
    // `host start` asks afresh as well: it starts one, not "already runs"
    assert_eq!(h.send(Method::POST, "/api/hosts/cb/start", json!({})).await["started"], true);
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
}

/// A recovery queued after a lost runtime: Stop leaves it interrupted without the pending recovery, so a later Start
/// does not recover and start a billed runtime by itself (finding 3)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stopping_a_queued_recovery_leaves_it_interrupted() {
    let s = setup(100000, 1000);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/q", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    h.send(Method::POST, "/api/experiments/g/q/start?validate=0&on=cb", json!({})).await;
    h.wait_status("g/q", &["running"], 120).await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    lose_runtime(&s, "g/q");
    let e = h.wait_status("g/q", &["queued", "interrupted", "failed"], 60).await;
    assert_eq!((e["status"].as_str(), &e["options"]["recover"]), (Some("queued"), &json!(true)), "{e}");
    h.send(Method::POST, "/api/experiments/g/q/stop", json!({})).await;
    let e = h.get("/api/experiments/g/q").await;
    assert_eq!(e["status"], "interrupted", "{e}");
    assert!(e["options"].get("recover").is_none(), "{e}");
}

/// A pause: the training stopped, then its runtime. A resume continues on the host from the checkpoint pulled here: it
/// waits for a runtime (it starts none), and the new one gets the checkpoint and the store
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stopped_training_resumes_on_a_new_runtime() {
    let s = setup(80, 10);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/p", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/p/start?validate=0&on=cb", json!({})).await;
    let e = h.wait_status("g/p", &["running"], 120).await;
    let kept = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt/step=10.ckpt");
    wait_until("a checkpoint pulled here", async || kept.exists()).await;
    h.send(Method::POST, "/api/experiments/g/p/stop", json!({})).await;
    h.wait_status("g/p", &["stopped"], 60).await;
    lose_runtime(&s, "g/p");
    let r = h.send(Method::POST, "/api/experiments/g/p/resume", json!({})).await;
    assert!(r["checkpoint"].as_str().unwrap().starts_with("ckpt/step="), "{r}");
    let waits = async || h.get("/api/experiments/g/p").await["error"].as_str().is_some_and(|e| e.contains("expmgr host start cb"));
    wait_until("the resume waits for a runtime", waits).await;
    assert_eq!(colab_calls(&s, "new -s s1"), 1, "a resume by hand starts no runtime: {}", s.calls("colab"));
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    let e = h.wait_status("g/p", &["finished", "failed", "interrupted", "stopped"], 120).await;
    let log = log_of(&h, "g/p").await;
    assert_eq!(e["status"], "finished", "{e}\n{log}");
    assert!(log.contains("resumed from "), "{log}");
    let losses = h.get("/api/experiments/g/p/scalars?tags=loss").await["loss"].clone();
    let steps: std::collections::BTreeSet<i64> = losses.as_array().unwrap().iter().filter_map(|p| p["step"].as_i64().or(p[0].as_i64())).collect();
    assert_eq!(steps, (1..=80).collect(), "the whole history here");
}

/// A runtime lost before its first checkpoint was pulled: the recovery fails before it starts a runtime (finding 6),
/// and a Restart drops the recovery and its count, so the run starts from the beginning (finding 3)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recovery_without_a_checkpoint_starts_no_runtime_and_a_restart_starts_fresh() {
    let s = setup(100000, 100000);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/f", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    h.send(Method::POST, "/api/experiments/g/f/start?validate=0&on=cb", json!({})).await;
    h.wait_status("g/f", &["running"], 120).await;
    lose_runtime(&s, "g/f");
    let e = h.wait_status("g/f", &["failed"], 60).await;
    assert!(e["error"].as_str().unwrap().contains("no complete checkpoint to recover from"), "{e}");
    assert!(e["options"].get("recover").is_none(), "a later resume by hand is no recovery (it starts no runtime): {e}");
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(colab_calls(&s, "new -s s1"), 1, "no runtime for a recovery without a checkpoint: {}", s.calls("colab"));
    h.send(Method::POST, "/api/experiments/g/f/restart", json!({})).await;
    let e = h.get("/api/experiments/g/f").await;
    assert_eq!(e["status"], "draft", "{e}");
    assert!(e["options"].get("recover").is_none() && e["options"].get("recoveries").is_none(), "{e}");
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    h.send(Method::POST, "/api/experiments/g/f/start?validate=0&on=cb", json!({})).await;
    let e = h.wait_status("g/f", &["running", "failed"], 120).await;
    assert_eq!(e["status"], "running", "{e}");
    h.send(Method::POST, "/api/experiments/g/f/stop", json!({})).await;
    h.wait_status("g/f", &["stopped"], 60).await;
}

/// A recovery whose `colab new` fails tries again after a pause, says why meanwhile, and goes on (finding 7)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_runtime_start_of_a_recovery_is_tried_again() {
    let s = setup(80, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/t", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    h.send(Method::POST, "/api/experiments/g/t/start?validate=0&on=cb", json!({})).await;
    let e = h.wait_status("g/t", &["running"], 120).await;
    let pulled = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt/step=10.ckpt");
    wait_until("a checkpoint pulled here", async || pulled.exists()).await;
    std::fs::write(s.fakes.join("new.fail"), "").unwrap();
    lose_runtime(&s, "g/t");
    let said = async || h.get("/api/experiments/g/t").await["error"].as_str().is_some_and(|x| x.contains("attempt 1 of 3") && x.contains("no T4 available"));
    wait_until("the failed start said", said).await;
    let e = h.wait_status("g/t", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!(e["status"], "finished", "{e}");
    assert_eq!(colab_calls(&s, "new -s s1"), 3, "the first, the failed and the second try: {}", s.calls("colab"));
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
}

/// No training is placed on a runtime while `host stop` stops it (finding 8)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nothing_is_placed_on_a_runtime_being_stopped() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    create(&h, "g/s", json!({"ckpt_pull": "none"})).await;
    std::fs::write(s.fakes.join("stop.slow"), "").unwrap();
    let meanwhile = async {
        wait_until("colab stop called", async || s.calls("colab").contains("stop -s s1")).await;
        h.send(Method::POST, "/api/experiments/g/s/start?validate=0&on=cb", json!({})).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        let e = h.get("/api/experiments/g/s").await;
        std::fs::remove_file(s.fakes.join("stop.slow")).unwrap();
        e
    };
    let (stopped, e) = tokio::join!(h.send(Method::POST, "/api/hosts/cb/stop", json!({})), meanwhile);
    assert_eq!(stopped["stopped"], true, "{stopped}");
    assert_eq!(e["status"], "queued", "{e}");
    h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
}

/// A start and a stop show in the answer right after them, not only once the CLI was asked again: the page's button
/// and `any-remote` go by it
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_and_a_stop_are_seen_at_once() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    let running = async || h.get("/api/hosts").await[0]["colab"]["session_running"].clone();
    wait_until("the session asked", async || running().await == false).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    assert_eq!(running().await, true);
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
    assert_eq!(running().await, false);
}

/// A host's GPU is cleared with null and kept when it is not named
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_gpu_of_a_colab_host_can_be_cleared() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::PATCH, "/api/hosts/cb", json!({"colab_session": "s2"})).await;
    let host = h.get("/api/hosts").await[0].clone();
    assert_eq!((&host["colab_session"], &host["colab_gpu"]), (&json!("s2"), &json!("T4")), "{host}");
    h.send(Method::PATCH, "/api/hosts/cb", json!({"colab_gpu": null})).await;
    let host = h.get("/api/hosts").await[0].clone();
    assert_eq!((&host["colab_session"], &host["colab_gpu"]), (&json!("s2"), &Value::Null), "{host}");
}

/// Removing a colab host stops its runtime first, as nothing here would end its billing afterwards; if the CLI cannot say
/// whether it runs, the host stays, unless its runtime is left on purpose
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removing_a_host_stops_its_runtime() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    std::fs::write(s.fakes.join("sessions.fail"), "").unwrap();
    let (status, v) = h.call(Method::DELETE, "/api/hosts/cb", None, true).await;
    assert!(!status.is_success() && v["error"].as_str().unwrap().contains("--leave-runtime"), "{v}");
    std::fs::remove_file(s.fakes.join("sessions.fail")).unwrap();
    assert_eq!(h.send(Method::DELETE, "/api/hosts/cb", json!({})).await["runtime_stopped"], true);
    assert_eq!(colab_calls(&s, "stop -s s1"), 1, "{}", s.calls("colab"));
    assert!(h.get("/api/hosts").await.as_array().unwrap().is_empty());
}

/// The session of a host is not changed while its runtime runs (it would go on, billed and unseen), and no two hosts
/// share one
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_session_of_a_running_host_stays() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let h = server(&s, &api).await;
    h.send(Method::POST, "/api/hosts/cb/start", json!({})).await;
    let (status, v) = h.call(Method::PATCH, "/api/hosts/cb", Some(json!({"colab_session": "s2"})), true).await;
    assert!(!status.is_success() && v["error"].as_str().unwrap().contains("stop it first"), "{v}");
    h.send(Method::PATCH, "/api/hosts/cb", json!({"colab_session": "s1", "slots": 2})).await;
    let twin = json!({"alias": "cc", "workdir": "/content/x", "kind": "colab", "colab_session": "s1"});
    let (status, v) = h.call(Method::POST, "/api/hosts", Some(twin), true).await;
    assert!(!status.is_success() && v["error"].as_str().unwrap().contains("host cb's"), "{v}");
    h.send(Method::POST, "/api/hosts/cb/stop", json!({})).await;
    h.send(Method::PATCH, "/api/hosts/cb", json!({"colab_session": "s2"})).await;
    let hosts = h.get("/api/hosts").await;
    assert_eq!((hosts.as_array().unwrap().len(), &hosts[0]["colab_session"]), (1, &json!("s2")), "{hosts}");
}

/// While the CLI has not said whether the session runs, a failed check does not make the host unreachable
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_host_whose_session_is_not_known_is_not_unreachable() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    std::fs::write(s.fakes.join("sessions.fail"), "").unwrap();
    let h = server(&s, &api).await;
    let (status, _) = h.call(Method::POST, "/api/hosts/cb/check", None, true).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let host = h.get("/api/hosts").await[0].clone();
    assert!(host["last_status"]["error"].is_string() && host["colab"]["session_running"].is_null(), "{host}");
    assert!(host["unreachable_since"].is_null(), "{host}");
}

/// The entries of the ssh configuration are offered by name, and a host whose entry is for another session is refused:
/// expmgr would watch one runtime while ssh connects to the other
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_ssh_entry_and_the_host_name_the_same_session() {
    let s = setup(10, 5);
    let (api, _) = cloudflare().await;
    let config = "Host cb\n  HostName 192.0.2.7\n  ProxyCommand colab ssh --proxy-mode -s s1\nHost c2\n  ProxyCommand colab ssh --proxy-mode -s s2\n";
    std::fs::write(s.fakes.join("ssh_config"), config).unwrap();
    let h = server(&s, &api).await;
    assert_eq!(h.get("/api/ssh-entries").await, json!({"entries": [{"alias": "cb", "colab_session": "s1"}, {"alias": "c2", "colab_session": "s2"}], "colab_keys": []}));
    let (status, v) = h.call(Method::PATCH, "/api/hosts/cb", Some(json!({"colab_session": "s3"})), true).await;
    assert!(!status.is_success() && v["error"].as_str().unwrap().contains("session s1, not s3"), "{v}");
    std::fs::write(s.fakes.join("ssh_config"), config.replace("s1", "s9")).unwrap();
    let (status, v) = h.call(Method::POST, "/api/hosts/cb/start", None, true).await;
    assert!(!status.is_success() && v["error"].as_str().unwrap().contains("session s9, not s1"), "{v}");
    assert_eq!(colab_calls(&s, "new"), 0, "{}", s.calls("colab"));
}
