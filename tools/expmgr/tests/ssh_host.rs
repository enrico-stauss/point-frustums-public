//! The ssh-host executor end to end, over the `Local` transport (`Settings::hosts_local_root`): a host whose workdir is
//! a directory of this machine. A fake training (tests/data/fake_training.py) is prepared there (push, worktree,
//! links, the config's paths), launched under the agent, synced back, stopped with escalation, lost to a "reboot",
//! unreachable and back, adopted by a restarted server and resumed from its newest checkpoint on the same host.
//!
//! The agent (`remote.py`) needs POSIX sessions and process groups, as on every host (Linux): the tests that run it
//! are unix-only (TEMPORARY: see map/temporary.md); `placement_is_checked` runs everywhere.

mod common;

#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use axum::http::{Method, StatusCode};
#[cfg(unix)]
use common::wait_until;
use common::{Harness, harness_tuned, sh};
use serde_json::{Value, json};

const FAKE: &str = include_str!("data/fake_training.py");

const MANIFEST: &str = r#"
[project]
name = "fake"
[train]
base_config = "fake.json"
[build]
key_paths = []
[worktree]
link = ["data-root.txt"]
[adapter]
kind = "argv"
train = ["{python}", "fake_training.py", "{config}"]
resume_env = { FAKE_RESUME = "{ckpt}" }
stop_signal = "INT"
events = "events.out.tfevents.*"
[adapter.checkpoints]
pattern = "*.ckpt"
directory = false
step_after = "step="
newest = "step"
rolling = "rolling.ckpt"
"#;

/// A project, a host's workdir and the transport's root (removed to make the host unreachable)
struct Setup {
    _dir: tempfile::TempDir,
    repo: PathBuf,
    workdir: PathBuf,
    root: PathBuf,
}

/// The host's `python3` is the test's Python: the fake imports expmgr's store, which needs a recent one
#[cfg(unix)]
fn host_python() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let python = std::env::var("EXPMGR_TEST_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|_| expmgr::settings::main_checkout(&manifest).unwrap().join(expmgr::manifest::VENV_PYTHON));
        let bin = std::env::temp_dir().join(format!("expmgr-ssh-host-tests-{}", std::process::id()));
        std::fs::create_dir_all(&bin).unwrap();
        let _ = std::fs::remove_file(bin.join("python3"));
        std::os::unix::fs::symlink(&python, bin.join("python3")).unwrap();
        let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
        // SAFETY: before the test starts a process; std's own reads of the environment (Command) take its lock
        unsafe { std::env::set_var("PATH", path) };
    });
}

fn setup(config: Value) -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let base = expmgr::files::canonicalize(dir.path()).unwrap();
    let (repo, workdir, root) = (base.join("repo"), base.join("host"), base.join("root"));
    for d in [&repo, &workdir.join("shared"), &root] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(repo.join(".gitignore"), "training_logs/\n__pycache__/\ndata-root.txt\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(repo.join("fake_training.py"), FAKE).unwrap();
    // A path of the server's repository in the config: the host reads the worktree's link to its own copy
    let mut config = config;
    config["probe"] = json!(repo.join("data-root.txt").display().to_string());
    std::fs::write(repo.join("fake.json"), config.to_string()).unwrap();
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
    Setup { _dir: dir, repo, workdir, root }
}

/// A server whose hosts are reached through `Local`, with host `gpu1` (no GPU count)
async fn server(s: &Setup) -> Harness {
    #[cfg(unix)]
    host_python();
    let root = s.root.clone();
    let h = harness_tuned(&s.repo, None, move |st| {
        st.hosts_local_root = Some(root);
        // Longer than a slow tick over the host: a tick that comes late sends the signal due by then and skips the one before
        st.stop_grace = [Duration::from_secs(4), Duration::from_secs(4)];
    })
    .await;
    if h.get("/api/hosts").await.as_array().unwrap().is_empty() {
        // A host's workdir is a POSIX path; on Windows nothing runs there (only `placement_is_checked`)
        let workdir = if cfg!(unix) { s.workdir.display().to_string() } else { "/expmgr-test-host".to_string() };
        h.send(Method::POST, "/api/hosts", json!({"alias": "gpu1", "workdir": workdir, "build_env": {"FORCE_CUDA": "1"}})).await;
    }
    h
}

async fn create(h: &Harness, name: &str) {
    create_with(h, name, json!({})).await
}

async fn create_with(h: &Harness, name: &str, options: Value) {
    let (g, n) = name.split_once('/').unwrap();
    let r = h.send(Method::POST, "/api/experiments", json!({"group": g, "name": n, "options": options})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

#[cfg(unix)]
async fn log_of(h: &Harness, name: &str) -> String {
    h.get(&format!("/api/experiments/{name}/log")).await["text"].as_str().unwrap_or_default().to_string()
}

/// Until the training's log has `text` (30 s at most). A training that ended without it fails at once, with its log
#[cfg(unix)]
async fn wait_log(h: &Harness, name: &str, text: &str) {
    for left in (0..300).rev() {
        // The status before the log: what an ended training wrote is all there
        let status = h.get(&format!("/api/experiments/{name}")).await["status"].clone();
        let log = log_of(h, name).await;
        if log.contains(text) {
            return;
        }
        assert!(status == "running" && left > 0, "{name} ({status}): no {text:?} in its log:\n{log}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[cfg(unix)]
fn run_dir_on_host(s: &Setup, name: &str) -> String {
    format!("{}/experiments/{name}/run", s.workdir.display())
}

/// Where a run goes is checked: an unknown host is refused, a host with a queued training cannot be removed
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn placement_is_checked() {
    let s = setup(json!({"steps": 1, "every": 1, "sleep": 0}));
    let h = server(&s).await;
    create(&h, "g/p").await;
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    let (status, v) = h.call(Method::POST, "/api/experiments/g/p/start?validate=0&on=nope", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"].as_str().unwrap().contains("no host named nope"), "{v}");
    assert_eq!(h.get("/api/experiments/g/p").await["status"], "draft", "a refused start changes nothing");
    if cfg!(windows) {
        // A Windows server places no training on a host (yet): the queue's refusal is tested with it placed directly
        let (status, v) = h.call(Method::POST, "/api/experiments/g/p/start?validate=0&on=gpu1", None, true).await;
        assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("need a Linux or macOS server"), "{v}");
        h.app.db().update("g/p", &[("options", json!({"placement": "gpu1"}).to_string().into())]).unwrap();
        h.send(Method::POST, "/api/experiments/g/p/start?validate=0", json!({})).await;
    } else {
        h.send(Method::POST, "/api/experiments/g/p/start?validate=0&on=gpu1", json!({})).await;
    }
    let e = h.get("/api/experiments/g/p").await;
    assert_eq!((e["status"].as_str(), e["placement"].as_str()), (Some("queued"), Some("gpu1")));
    let (status, v) = h.call(Method::DELETE, "/api/hosts/gpu1", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"].as_str().unwrap().contains("g/p"), "{v}");
    h.send(Method::POST, "/api/experiments/g/p/stop", json!({})).await;
    h.send(Method::DELETE, "/api/hosts/gpu1", json!({})).await;
    let (status, v) = h.call(Method::POST, "/api/experiments/g/p/start?validate=0&on=gpu1", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "a removed host is unknown: {v}");
}

/// A Windows server refuses a training on a host: at start --on, and at the prepare of one placed there before
/// (TEMPORARY: see map/temporary.md)
#[cfg(windows)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_windows_server_runs_no_training_on_a_host() {
    let s = setup(json!({"steps": 1, "every": 1, "sleep": 0}));
    let h = server(&s).await;
    create(&h, "g/w").await;
    let (status, v) = h.call(Method::POST, "/api/experiments/g/w/start?validate=0&on=gpu1", None, true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("need a Linux or macOS server"), "{v}");
    assert_eq!(h.get("/api/experiments/g/w").await["placement"], "local", "a refused start changes nothing");
    h.app.db().update("g/w", &[("options", json!({"placement": "gpu1"}).to_string().into())]).unwrap();
    h.send(Method::POST, "/api/experiments/g/w/start?validate=0", json!({})).await;
    let e = h.wait_status("g/w", &["failed", "error", "interrupted"], 60).await;
    assert!(e["error"].as_str().unwrap_or_default().contains("need a Linux or macOS server"), "{e}");
}

/// A training on a host: prepared (code, links, the config's paths), launched, its store and log synced while it runs,
/// finished by its exit; its checkpoints are listed on the host and one is fetched
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_on_a_host_runs_and_finishes() {
    let s = setup(json!({"steps": 30, "every": 10, "sleep": 0.1}));
    let h = server(&s).await;
    let host = h.send(Method::PATCH, "/api/hosts/gpu1", json!({"bwlimit_kbps": 100000})).await;
    assert_eq!((&host["bwlimit_kbps"], &host["idle_shutdown_min"]), (&json!(100000), &Value::Null), "{host}");
    create_with(&h, "g/a", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/a/start?validate=0&on=gpu1", json!({})).await;
    let e = h.wait_status("g/a", &["running", "failed"], 120).await;
    assert_eq!(e["status"], "running", "{e}\n{}", std::fs::read_to_string(Path::new(e["run_dir"].as_str().unwrap()).join("build.log")).unwrap_or_default());
    assert_eq!(e["executor"], "gpu1");
    assert!(e["process"].as_str().unwrap().starts_with("gpu1 pid "), "{e}");
    let (status, v) = h.call(Method::DELETE, "/api/hosts/gpu1", None, true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "removing a host with a running training: {v}");
    // Synced while it runs
    let synced = async || {
        let (status, v) = h.call(Method::GET, "/api/experiments/g/a/scalars?tags=loss", None, true).await;
        status.is_success() && v["loss"].as_array().is_some_and(|a| !a.is_empty())
    };
    wait_until("a synced loss", synced).await;
    assert_eq!(h.get("/api/experiments/g/a").await["status"], "running", "synced while it runs");

    let e = h.wait_status("g/a", &["finished", "failed", "interrupted"], 60).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("finished"), Some(0)), "{e}");
    let log = log_of(&h, "g/a").await;
    assert!(log.contains(&format!("run dir {}", run_dir_on_host(&s, "g/a"))), "the host's run directory:\n{log}");
    assert!(log.contains("probe on the host"), "the repository's path through the worktree's link:\n{log}");
    assert!(log.trim_end().ends_with("done"), "the whole log:\n{log}");
    let steps = h.get("/api/experiments/g/a/scalars?tags=loss").await["loss"].as_array().unwrap().len();
    assert_eq!(steps, 30, "the last sync after the exit");
    let run = PathBuf::from(e["run_dir"].as_str().unwrap());
    let build = std::fs::read_to_string(run.join("build.log")).unwrap();
    assert!(build.contains("no GPU count") && build.contains("prepared"), "{build}");
    assert!(!build.contains("idle watchdog") && !s.workdir.join("watchdog.json").exists(), "off without idle_shutdown_min");
    assert!(s.workdir.join(".expmgr-polled").exists(), "each poll is marked for the watchdog");
    assert!(run.join(".remote/metrics.db").exists() && !run.join(".metrics.db.tmp").exists());
    // The variables went on stdin: the launch record names them, its command line holds no value
    let record: Value = serde_json::from_str(&std::fs::read_to_string(format!("{}/.expmgr-launch.json", run_dir_on_host(&s, "g/a"))).unwrap()).unwrap();
    assert!(record["env"].as_array().unwrap().contains(&json!("EXPMGR_RUN_DIR")), "{record}");
    assert!(!record.to_string().contains(&format!("EXPMGR_RUN_DIR={}", run_dir_on_host(&s, "g/a"))), "{record}");

    let ckpts = h.get("/api/experiments/g/a/checkpoints").await;
    let steps: Vec<i64> = ckpts.as_array().unwrap().iter().map(|c| c["step"].as_i64().unwrap()).collect();
    assert_eq!(steps, [10, 20, 30], "{ckpts}");
    assert!(!run.join("ckpt").exists(), "checkpoints stay on the host");
    let e = h.app.get("g/a").unwrap();
    let local = h.app.fetch_checkpoint(&e, "ckpt/step=30.ckpt").await.unwrap();
    assert_eq!((local.clone(), std::fs::read_to_string(&local).unwrap()), (run.join("ckpt/step=30.ckpt"), "30".to_string()));
    h.send(Method::DELETE, "/api/hosts/gpu1", json!({})).await;
}

/// Stop on a host escalates as locally: the adapter's signal, SIGTERM, then SIGKILL to the process group
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_escalates_on_a_host() {
    let s = setup(json!({"steps": 100000, "every": 1000, "sleep": 0.1, "ignore": ["SIGINT", "SIGTERM"]}));
    let h = server(&s).await;
    create(&h, "g/s").await;
    h.send(Method::POST, "/api/experiments/g/s/start?validate=0&on=gpu1", json!({})).await;
    h.wait_status("g/s", &["running"], 120).await;
    // Its store is open and it steps: a handler does not run while the main thread is still inside a blocking call
    let stepping = Path::new(&run_dir_on_host(&s, "g/s")).join("tb/events.out.tfevents.fake");
    wait_until("the fake steps", async || stepping.exists()).await;
    h.send(Method::POST, "/api/experiments/g/s/stop", json!({})).await;
    let e = h.wait_status("g/s", &["stopped", "failed", "interrupted"], 60).await;
    assert_eq!((e["status"].as_str(), e["exit_code"].as_i64()), (Some("stopped"), None), "killed with its supervisor: {e}");
    let log = log_of(&h, "g/s").await;
    assert!(log.contains("ignored 2") && log.contains("ignored 15"), "SIGINT, then SIGTERM, then SIGKILL:\n{log}");
}

/// A new boot of the host loses the run (interrupted, resumed by hand); a host that does not answer keeps it running,
/// unreachable since then, until it answers again
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reboot_and_unreachable_host() {
    let s = setup(json!({"steps": 100000, "every": 1000, "sleep": 0.1}));
    let h = server(&s).await;
    create(&h, "g/u").await;
    h.send(Method::POST, "/api/experiments/g/u/start?validate=0&on=gpu1", json!({})).await;
    h.wait_status("g/u", &["running"], 120).await;

    let away = s.root.with_extension("away");
    std::fs::rename(&s.root, &away).unwrap();
    wait_until("unreachable", async || h.get("/api/experiments/g/u").await["unreachable_since"].is_f64()).await;
    let e = h.get("/api/experiments/g/u").await;
    assert_eq!((e["status"].as_str(), &e["alive"]), (Some("running"), &Value::Null), "{e}");
    std::fs::rename(&away, &s.root).unwrap();
    wait_until("reachable", async || h.get("/api/experiments/g/u").await["alive"] == true).await;
    assert!(h.get("/api/experiments/g/u").await["unreachable_since"].is_null());

    // A reboot: the host's boot id is not the launch's any more
    let state = h.app.get("g/u").unwrap().executor_state.unwrap();
    let mut rebooted = state.clone();
    rebooted["boot_id"] = json!("an-earlier-boot");
    h.app.db().update("g/u", &[("executor_state", rebooted.to_string().into())]).unwrap();
    let e = h.wait_status("g/u", &["interrupted", "failed", "finished"], 30).await;
    assert_eq!(e["status"], "interrupted", "{e}");
    sh(&s.repo, &["kill", "-KILL", &state["pid"].as_i64().unwrap().to_string()]);
}

/// A server restart mid-run, in both windows: a training whose handle is stored is polled through its host (never by a
/// local pid), and one whose handle was never stored (the server went down right after the launch) is adopted from the
/// host's launch record. Either way the process the first server launched is the one that finishes
#[cfg(unix)]
#[test]
fn a_restarted_server_adopts_runs_on_a_host() {
    let s = setup(json!({"steps": 100, "every": 1000, "sleep": 0.1}));
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let rt = runtime();
    let h = rt.block_on(server(&s));
    let launched = rt.block_on(async {
        create(&h, "g/r").await;
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0&on=gpu1", json!({})).await;
        h.wait_status("g/r", &["running"], 120).await["executor_state"].clone()
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt.shutdown_background();

    let rt = runtime();
    let h = rt.block_on(server(&s));
    rt.block_on(async {
        wait_until("polled through the host", async || h.get("/api/experiments/g/r").await["alive"] == true).await;
        assert_eq!(h.get("/api/experiments/g/r").await["executor_state"], launched);
    });
    drop(h);
    rt.shutdown_background();

    // As if the server had gone down between the launch and storing its handle
    {
        let db = expmgr::db::Db::open(&db_path).unwrap();
        let queued = db.get("g/r").unwrap().unwrap().started.unwrap() - 5.0;
        let null = rusqlite::types::Value::Null;
        db.update("g/r", &[("status", "preparing".to_string().into()), ("executor_state", null), ("queued_at", queued.into())]).unwrap();
    }
    let rt = runtime();
    let h = rt.block_on(server(&s));
    rt.block_on(async {
        let e = h.wait_status("g/r", &["running", "finished", "failed", "queued"], 30).await;
        assert!(matches!(e["status"].as_str(), Some("running" | "finished")), "adopted, not queued again: {e}");
        assert_eq!(e["executor_state"]["pid"], launched["pid"], "the launched process: {e}");
        let e = h.wait_status("g/r", &["finished", "failed", "interrupted"], 60).await;
        assert_eq!(e["status"], "finished", "{e}");
        assert_eq!(h.get("/api/experiments/g/r/scalars?tags=loss").await["loss"].as_array().unwrap().len(), 100);
    });
    drop(h);
    rt.shutdown_background();
}

/// Resume continues on the same host from the newest checkpoint listed there
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resume_on_the_same_host() {
    let s = setup(json!({"steps": 60, "every": 5, "sleep": 0.1}));
    let h = server(&s).await;
    create(&h, "g/c").await;
    h.send(Method::POST, "/api/experiments/g/c/start?validate=0&on=gpu1", json!({})).await;
    h.wait_status("g/c", &["running"], 120).await;
    wait_until("a checkpoint", async || h.get("/api/experiments/g/c/checkpoints").await.as_array().is_some_and(|a| !a.is_empty())).await;
    h.send(Method::POST, "/api/experiments/g/c/stop", json!({})).await;
    let e = h.wait_status("g/c", &["stopped", "failed", "finished"], 30).await;
    assert_eq!(e["status"], "stopped", "{e}");

    let resumed = h.send(Method::POST, "/api/experiments/g/c/resume", json!({})).await;
    let ckpt = resumed["checkpoint"].as_str().unwrap().to_string();
    assert!(ckpt.starts_with("ckpt/step="), "{resumed}");
    let e = h.wait_status("g/c", &["finished", "failed", "interrupted", "stopped"], 60).await;
    assert_eq!((e["status"].as_str(), e["executor"].as_str()), (Some("finished"), Some("gpu1")), "{e}");
    let log = log_of(&h, "g/c").await;
    assert!(log.contains(&format!("resumed from {}/{ckpt}", run_dir_on_host(&s, "g/c"))), "on the host, from its checkpoint:\n{log}");
    let losses = h.get("/api/experiments/g/c/scalars?tags=loss").await["loss"].as_array().unwrap().len();
    assert!(losses >= 60, "the first run's steps and the resumed ones: {losses}");
}

/// The checkpoints of a run as `(path, where)`, and the pull state
#[cfg(unix)]
async fn places(h: &Harness, name: &str) -> Vec<(String, String)> {
    let list = h.get(&format!("/api/experiments/{name}/checkpoints")).await;
    list.as_array().unwrap().iter().map(|c| (c["path"].as_str().unwrap().to_string(), c["where"].as_str().unwrap().to_string())).collect()
}

#[cfg(unix)]
fn place_of(places: &[(String, String)], path: &str) -> String {
    places.iter().find(|(p, _)| p == path).map_or("absent".into(), |(_, w)| w.clone())
}

/// Policy `none` pulls nothing, also at the end; a pull on demand brings `last`, one path, the TensorBoard files, and
/// the checkpoint list says where each entry is. A bad pull is refused with the choices
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pull_on_demand_brings_the_named_files() {
    let s = setup(json!({"steps": 30, "every": 10, "sleep": 0.05}));
    let h = server(&s).await;
    create_with(&h, "g/d", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/d/start?validate=0&on=gpu1", json!({})).await;
    let e = h.wait_status("g/d", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!(e["status"], "finished", "{e}");
    let run = PathBuf::from(e["run_dir"].as_str().unwrap());
    let all = places(&h, "g/d").await;
    assert_eq!(all.iter().map(|(_, w)| w.as_str()).collect::<Vec<_>>(), ["remote"; 3], "nothing pulled: {all:?}");

    let (status, v) = h.call(Method::POST, "/api/experiments/g/d/pull", Some(json!({"ckpt": "../x"})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("give last, best, all"), "{v}");
    let r = h.send(Method::POST, "/api/experiments/g/d/pull", json!({"ckpt": "last", "tb": true})).await;
    assert_eq!(r["queued"], json!(["ckpt/step=30.ckpt", "tb/events.out.tfevents.fake"]), "{r}");
    wait_until("last pulled", async || place_of(&places(&h, "g/d").await, "ckpt/step=30.ckpt") == "both").await;
    wait_until("the event file", async || run.join("tb/events.out.tfevents.fake").exists()).await;
    h.send(Method::POST, "/api/experiments/g/d/pull", json!({"ckpt": "ckpt/step=10.ckpt"})).await;
    wait_until("one by its path", async || place_of(&places(&h, "g/d").await, "ckpt/step=10.ckpt") == "both").await;
    assert_eq!(place_of(&places(&h, "g/d").await, "ckpt/step=20.ckpt"), "remote");
    wait_until("the intent done", async || h.app.pull_state("g/d").is_none()).await;
}

/// Policy `new` brings each complete checkpoint while the run goes on, never the rolling one; at the end everything
/// kept is here
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn policy_new_pulls_checkpoints_during_the_run() {
    let s = setup(json!({"steps": 80, "every": 10, "sleep": 0.1, "rolling": true}));
    let h = server(&s).await;
    create(&h, "g/n").await;
    h.send(Method::POST, "/api/experiments/g/n/start?validate=0&on=gpu1", json!({})).await;
    h.wait_status("g/n", &["running"], 120).await;
    wait_until("a checkpoint pulled while it runs", async || place_of(&places(&h, "g/n").await, "ckpt/step=10.ckpt") == "both").await;
    assert_eq!(h.get("/api/experiments/g/n").await["status"], "running");
    let e = h.wait_status("g/n", &["finished", "failed", "interrupted"], 60).await;
    assert_eq!(e["status"], "finished", "{e}");
    let at_end = places(&h, "g/n").await;
    for step in (10..=80).step_by(10) {
        assert_eq!(place_of(&at_end, &format!("ckpt/step={step}.ckpt")), "both", "{at_end:?}");
    }
    assert_eq!(place_of(&at_end, "ckpt/rolling.ckpt"), "remote", "the rolling one stays on the host");
}

/// A run that recovers by itself brings the rolling checkpoint too, again each time it is rewritten: a lost machine
/// takes all steps since the newest checkpoint here with it. The option can be set after the creation, and removed
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_that_recovers_pulls_the_rolling_checkpoint() {
    let s = setup(json!({"steps": 100000, "every": 100000, "sleep": 0.1, "rolling": 40}));
    let h = server(&s).await;
    create(&h, "g/r").await;
    let edit = async |options: Value| h.send(Method::PATCH, "/api/experiments/g/r", json!({"options": options})).await;
    edit(json!({"restart_policy": "restart-from-checkpoint", "ckpt_pull": "new"})).await;
    edit(json!({"ckpt_pull": null})).await;
    let options = h.get("/api/experiments/g/r").await["options"].clone();
    assert_eq!((options["restart_policy"].as_str(), options.get("ckpt_pull")), (Some("restart-from-checkpoint"), None), "{options}");
    h.send(Method::POST, "/api/experiments/g/r/start?validate=0&on=gpu1", json!({})).await;
    let e = h.wait_status("g/r", &["running"], 120).await;
    let rolling = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt/rolling.ckpt");
    let step = || std::fs::read_to_string(&rolling).ok().and_then(|t| t.parse::<u64>().ok());
    wait_until("the rolling checkpoint here", async || step().is_some()).await;
    let first = step().unwrap();
    wait_until("a newer one here", async || step().is_some_and(|n| n > first)).await;
    assert_eq!(h.get("/api/experiments/g/r").await["status"], "running");
    h.send(Method::POST, "/api/experiments/g/r/stop", json!({})).await;
    h.wait_status("g/r", &["stopped", "interrupted", "failed"], 60).await;
    assert_eq!(place_of(&places(&h, "g/r").await, "ckpt/rolling.ckpt"), "both", "the last one is here at the end");
}

/// Policy `end`: finalize waits for the pull of last and best. A pull that cannot write holds the run in `running`
/// ("finishing: pulling ..."); once it can, the files come and the run finishes
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_end_pull_comes_before_finalize() {
    use std::os::unix::fs::PermissionsExt;
    let s = setup(json!({"steps": 20, "every": 10, "sleep": 0.2, "rolling": true}));
    let h = server(&s).await;
    create_with(&h, "g/e", json!({"ckpt_pull": "end"})).await;
    h.send(Method::POST, "/api/experiments/g/e/start?validate=0&on=gpu1", json!({})).await;
    let e = h.wait_status("g/e", &["running"], 120).await;
    let ckpt = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();
    std::fs::set_permissions(&ckpt, std::fs::Permissions::from_mode(0o555)).unwrap();
    wait_until("held for the pull", async || {
        let e = h.get("/api/experiments/g/e").await;
        e["error"].as_str().is_some_and(|m| m.starts_with("finishing: pulling ckpt/step=20.ckpt, ckpt/step=10.ckpt"))
    })
    .await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(h.get("/api/experiments/g/e").await["status"], "running", "finalize waits");
    std::fs::set_permissions(&ckpt, std::fs::Permissions::from_mode(0o755)).unwrap();
    let e = h.wait_status("g/e", &["finished", "failed", "interrupted"], 30).await;
    assert_eq!((e["status"].as_str(), &e["error"]), (Some("finished"), &Value::Null), "{e}");
    assert!(ckpt.join("step=20.ckpt").exists() && ckpt.join("step=10.ckpt").exists() && !ckpt.join("rolling.ckpt").exists());
}

/// Finalize needs a listing of the ended run to know its last and best: while the host's listing fails (here its
/// agent refuses `ckpts`; a server started after the run ended has none either), the run waits, and once a listing
/// succeeds they are pulled and the run finishes
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_end_pull_waits_for_a_listing() {
    let s = setup(json!({"steps": 20, "every": 10, "sleep": 0.2}));
    let h = server(&s).await;
    create_with(&h, "g/l", json!({"ckpt_pull": "end"})).await;
    h.send(Method::POST, "/api/experiments/g/l/start?validate=0&on=gpu1", json!({})).await;
    let e = h.wait_status("g/l", &["running"], 120).await;
    let agent = glob_one(&s.workdir.join("pylib"), "expmgr/remote.py");
    let flag = agent.with_file_name("refuse-ckpts");
    std::fs::write(&flag, "").unwrap();
    let code = std::fs::read_to_string(&agent).unwrap();
    let head = "def ckpts(directory: str, pattern: str = \"*.ckpt\", directories: bool = False) -> dict:\n";
    let refuse = "    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), \"refuse-ckpts\")):\n        raise SystemExit(\"listing refused\")\n";
    assert!(code.contains(head));
    std::fs::write(&agent, code.replace(head, &format!("{head}{refuse}"))).unwrap();
    wait_until("held for a listing", async || {
        h.get("/api/experiments/g/l").await["error"].as_str().is_some_and(|m| m.starts_with("finishing: listing the checkpoints to pull"))
    })
    .await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(h.get("/api/experiments/g/l").await["status"], "running", "finalize waits");
    std::fs::remove_file(&flag).unwrap();
    let e2 = h.wait_status("g/l", &["finished", "failed", "interrupted"], 30).await;
    assert_eq!((e2["status"].as_str(), &e2["error"]), (Some("finished"), &Value::Null), "{e2}");
    let ckpt = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt");
    assert!(ckpt.join("step=20.ckpt").exists() && ckpt.join("step=10.ckpt").exists());
}

/// The one file at `rel` below a directory of `root` (the agent's copy is in a directory named by its key)
#[cfg(unix)]
fn glob_one(root: &Path, rel: &str) -> PathBuf {
    let found: Vec<PathBuf> = std::fs::read_dir(root).unwrap().map(|d| d.unwrap().path().join(rel)).filter(|p| p.exists()).collect();
    assert_eq!(found.len(), 1, "{found:?}");
    found.into_iter().next().unwrap()
}

/// A server restart between the intent and the transfer: the next server finishes the pull
#[cfg(unix)]
#[test]
fn a_pull_cut_short_by_a_restart_is_finished() {
    let s = setup(json!({"steps": 10, "every": 10, "sleep": 0}));
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let rt = runtime();
    let h = rt.block_on(server(&s));
    let run = rt.block_on(async {
        create_with(&h, "g/r", json!({"ckpt_pull": "none"})).await;
        h.send(Method::POST, "/api/experiments/g/r/start?validate=0&on=gpu1", json!({})).await;
        let e = h.wait_status("g/r", &["finished", "failed"], 120).await;
        PathBuf::from(e["run_dir"].as_str().unwrap())
    });
    let db_path = h.app.settings.db_path();
    drop(h);
    rt.shutdown_background();
    // As the pull writes it before its transfer
    let intent = json!({"items": ["ckpt/step=10.ckpt"]});
    expmgr::db::Db::open(&db_path).unwrap().set_state("pull:g/r", Some(&intent)).unwrap();
    assert!(!run.join("ckpt/step=10.ckpt").exists());

    let rt = runtime();
    let h = rt.block_on(server(&s));
    rt.block_on(wait_until("pulled by the next server", async || run.join("ckpt/step=10.ckpt").exists()));
    rt.block_on(wait_until("the intent done", async || h.app.pull_state("g/r").is_none()));
    drop(h);
    rt.shutdown_background();
}

/// With its host gone, a run resumes here from a pulled checkpoint (`--on local`), its path relative to the run
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pulled_checkpoint_resumes_here_when_the_host_is_gone() {
    let s = setup(json!({"steps": 100000, "every": 5, "sleep": 0.1}));
    let h = server(&s).await;
    create(&h, "g/m").await;
    h.send(Method::POST, "/api/experiments/g/m/start?validate=0&on=gpu1", json!({})).await;
    h.wait_status("g/m", &["running"], 120).await;
    wait_until("a pulled checkpoint", async || places(&h, "g/m").await.iter().any(|(_, w)| w == "both")).await;
    h.send(Method::POST, "/api/experiments/g/m/stop", json!({})).await;
    h.wait_status("g/m", &["stopped", "failed"], 30).await;
    h.send(Method::DELETE, "/api/hosts/gpu1", json!({})).await;
    let here = places(&h, "g/m").await;
    assert!(!here.is_empty() && here.iter().all(|(_, w)| w == "local"), "the pulled copies: {here:?}");

    let (status, v) = h.call(Method::POST, "/api/experiments/g/m/resume", None, true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("--on local"), "{v}");
    let newest = here.iter().filter_map(|(p, _)| p.strip_prefix("ckpt/step=")?.strip_suffix(".ckpt")?.parse::<u64>().ok()).max().unwrap();
    let (status, v) = h.call(Method::POST, "/api/experiments/g/m/resume?on=local", None, true).await;
    assert!(status.is_success(), "{v}");
    assert_eq!(v["checkpoint"], format!("ckpt/step={newest}.ckpt"));
    let e = h.wait_status("g/m", &["running", "failed", "interrupted"], 60).await;
    assert_eq!((e["status"].as_str(), e["executor"].as_str()), (Some("running"), Some("local")), "{e}");
    assert_eq!(e["placement"], "local", "it stays here once its resume started: {e}");
    wait_log(&h, "g/m", &format!("resumed from {}/ckpt/step={newest}.ckpt", e["run_dir"].as_str().unwrap())).await;
    h.send(Method::POST, "/api/experiments/g/m/stop", json!({})).await;
    h.wait_status("g/m", &["stopped", "failed"], 30).await;
}
