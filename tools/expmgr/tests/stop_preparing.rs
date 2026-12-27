//! An experiment that is still preparing, here and on a host (over the `Local` transport): the log of its preparation,
//! and its Stop: its running step ends with everything it started, nothing half-built stays, no training starts, the
//! queue goes on, and the experiment can start again; also when the server restarts in between.
//!
//! The host's cases are unix-only, like the agent (see tests/ssh_host.rs).

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::http::Method;
use common::{Harness, harness_of, sh, wait_until};
use expmgr::adapter::Checkpoints;
use expmgr::app::App;
use expmgr::executor::{BoxFuture, Ckpt, Executor, Handle, LaunchSpec, LocalExecutor, Poll, ProcSpec, Signal};
use serde_json::json;

const MANIFEST: &str = r#"
[project]
name = "slow-build"
[train]
base_config = "config.json"
[build]
command = ["sh", "build.sh"]
key_paths = ["build.sh"]
artifacts = ["ext.so"]
[adapter]
kind = "argv"
train = ["{python}", "train.py"]
stop_signal = "TERM"
[adapter.checkpoints]
pattern = "*.ckpt"
"#;

/// Fails while `broken-<experiment>` exists. Else writes half an artifact, then, while `slow-<experiment>` exists, a
/// child of it beats into `beat` for as long as it lives, then finishes the artifact
const BUILD: &str = r#"
name=$(basename "$(dirname "$PWD")")
[ ! -e "@/broken-$name" ] || { echo compiling; echo "no compiler here" >&2; exit 1; }
echo half > ext.so
if [ -e "@/slow-$name" ]; then
  (while [ -e "@/slow-$name" ]; do echo x >> "@/beat"; sleep 0.1; done) &
  wait
fi
echo built > ext.so
"#;

/// Notes the extension it runs with
const TRAIN: &str = r#"
import os
name = os.path.basename(os.path.dirname(os.getcwd()))
with open("ext.so") as ext, open(f"@/trained-{name}", "a", newline="\n") as out:
    out.write(ext.read())
print("trained")
"#;

struct Setup {
    _dir: tempfile::TempDir,
    repo: PathBuf,
    /// Where the build and the training look for `slow-<name>` and leave their traces
    gate: PathBuf,
    workdir: PathBuf,
}

fn setup() -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let base = expmgr::files::canonicalize(dir.path()).unwrap();
    let (repo, gate, workdir) = (base.join("repo"), base.join("gate"), base.join("host"));
    for d in [&repo, &gate, &workdir] {
        std::fs::create_dir_all(d).unwrap();
    }
    let at = gate.display().to_string().replace('\\', "/");
    std::fs::write(repo.join(".gitignore"), "training_logs/\next.so\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(repo.join("build.sh"), BUILD.replace('@', &at)).unwrap();
    std::fs::write(repo.join("train.py"), TRAIN.replace('@', &at)).unwrap();
    std::fs::write(repo.join("config.json"), "{}").unwrap();
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "config", "core.autocrlf", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(&repo, &args);
    }
    Setup { _dir: dir, repo, gate, workdir }
}

impl Setup {
    /// A server that reaches the host `gpu1` through `Local`
    async fn server(&self, executor: Option<Arc<dyn Executor>>) -> Harness {
        let root = self.workdir.clone();
        let h = harness_of(&self.repo, executor.into_iter().collect(), |s| {
            s.hosts_local_root = Some(root);
            s.stop_grace = [Duration::from_secs(1), Duration::from_secs(1)];
        })
        .await;
        if cfg!(unix) && h.get("/api/hosts").await.as_array().unwrap().is_empty() {
            h.send(Method::POST, "/api/hosts", json!({"alias": "gpu1", "workdir": self.workdir.display().to_string()})).await;
        }
        h
    }

    /// The build of `g/<name>` does not end by itself
    fn slow(&self, name: &str, slow: bool) {
        let gate = self.gate.join(format!("slow-{name}"));
        if slow { std::fs::write(gate, "").unwrap() } else { std::fs::remove_file(gate).unwrap() }
    }

    fn beats(&self) -> u64 {
        std::fs::metadata(self.gate.join("beat")).map_or(0, |m| m.len())
    }

    async fn building(&self) {
        let before = self.beats();
        wait_until("the slow build", async || self.beats() > before).await;
    }

    /// The process that the slow build started is gone, while its gate still lets it go on
    async fn build_ended(&self) {
        for _ in 0..30 {
            let before = self.beats();
            tokio::time::sleep(Duration::from_millis(700)).await;
            if self.beats() == before {
                return;
            }
        }
        panic!("the build's processes still run");
    }

    fn trained(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.gate.join(format!("trained-{name}"))).ok()
    }

    /// The artifact where `g/<name>` runs
    fn artifact(&self, h: &Harness, name: &str, on: &str) -> PathBuf {
        let experiments = if on == "local" { h.app.settings.experiments.clone() } else { self.workdir.join("experiments") };
        experiments.join(format!("g/{name}/code/ext.so"))
    }
}

async fn create(h: &Harness, name: &str) {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": name})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

async fn start(h: &Harness, name: &str, on: &str) {
    h.send(Method::POST, &format!("/api/experiments/g/{name}/start?validate=0&on={on}"), json!({})).await;
}

fn build_log(h: &Harness, name: &str) -> String {
    std::fs::read_to_string(h.app.settings.experiment_dir(&format!("g/{name}")).join("run/build.log")).unwrap()
}

/// Stop during a slow build: it ends with the child it started, half an artifact stays neither in the worktree nor in
/// the cache, no training starts, the next queued one does, and started again the stopped one runs to its end
async fn a_stop_ends_the_build(on: &str) {
    let s = setup();
    let h = s.server(None).await;
    create(&h, "a").await;
    create(&h, "b").await;
    s.slow("a", true);
    start(&h, "a", on).await;
    start(&h, "b", on).await;
    s.building().await;
    assert_eq!(h.get("/api/experiments/g/a").await["status"], "preparing");
    assert_eq!(h.get("/api/experiments/g/b").await["status"], "queued", "the slot is taken");

    let r = h.send(Method::POST, "/api/experiments/g/a/stop", json!({})).await;
    assert_eq!(r["result"], "stopping the preparation", "{r}");
    let e = h.wait_status("g/a", &["stopped", "failed", "finished"], 10).await;
    assert_eq!((e["status"].as_str(), e["error"].is_null(), e["started"].is_null()), (Some("stopped"), true, true), "{e}");
    s.build_ended().await;
    assert!(!s.artifact(&h, "a", on).exists(), "half an artifact is left");
    let log = build_log(&h, "a");
    assert_eq!(log.lines().last(), Some("stopped: the preparation was cancelled, no training started"), "{log}");

    let e = h.wait_status("g/b", &["finished", "failed", "stopped"], 60).await;
    assert_eq!((e["status"].as_str(), s.trained("b").as_deref()), (Some("finished"), Some("built\n")), "{e}\n{}", build_log(&h, "b"));
    assert_eq!(s.trained("a"), None, "no training of the stopped one");

    s.slow("a", false);
    h.send(Method::POST, "/api/experiments/g/a/restart", json!({})).await;
    start(&h, "a", on).await;
    let e = h.wait_status("g/a", &["finished", "failed", "stopped"], 60).await;
    assert_eq!((e["status"].as_str(), s.trained("a").as_deref()), (Some("finished"), Some("built\n")), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_a_build_here() {
    a_stop_ends_the_build("local").await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_a_step_on_a_host() {
    a_stop_ends_the_build("gpu1").await;
}

/// The preparation's log is served next to the run's: while a build runs, after the training, and after a preparation
/// that failed, where it is the current one although an earlier run left a log. A new attempt never shows the log of
/// the one before
async fn the_preparation_log(on: &str) {
    let s = setup();
    let h = s.server(None).await;
    let log = async |name: &str, file: &str| h.get(&format!("/api/experiments/g/{name}/log?file={file}")).await;
    let earlier = |name: &str| {
        let run = h.app.settings.experiment_dir(&format!("g/{name}")).join("run");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join("build.log"), "an earlier preparation").unwrap();
        std::fs::write(run.join("run.log"), "an earlier run").unwrap();
    };
    for name in ["broken", "a", "again"] {
        create(&h, name).await;
    }
    for file in ["run", "build"] {
        let r = log("a", file).await;
        assert_eq!((&r["text"], &r["logs"], &r["current"]), (&json!(""), &json!([]), &json!("run")), "nothing ran yet");
    }
    let (status, _) = h.call(Method::GET, "/api/experiments/g/a/log?file=../code/config.json", None, true).await;
    assert_eq!(status, 400, "a log by its name only");

    earlier("broken");
    std::fs::write(s.gate.join("broken-broken"), "").unwrap();
    start(&h, "broken", on).await;
    h.wait_status("g/broken", &["failed", "finished"], 60).await;
    let r = log("broken", "build").await;
    let text = r["text"].as_str().unwrap();
    assert_eq!((&r["logs"], &r["current"]), (&json!(["run", "build"]), &json!("build")), "{r}");
    assert_eq!(text.matches("no compiler here").count(), 1, "the step's output once: {text}");
    assert!(text.contains("\nfailed: ") && !text.contains("an earlier"), "{text}");
    assert_eq!(log("broken", "run").await["text"], "an earlier run");

    s.slow("a", true);
    start(&h, "a", on).await;
    s.building().await;
    let r = log("a", "build").await;
    assert_eq!((&r["status"], &r["logs"], &r["current"]), (&json!("preparing"), &json!(["build"]), &json!("build")), "{r}");
    assert!(r["text"].as_str().unwrap().contains("== build the extension"), "{r}");
    s.slow("a", false);
    h.wait_status("g/a", &["finished"], 60).await;
    let r = h.get("/api/experiments/g/a/log").await;
    assert_eq!((&r["logs"], &r["current"]), (&json!(["run", "build"]), &json!("run")), "{r}");
    assert!(r["path"].as_str().unwrap().ends_with("run.log"), "the run's by default: {r}");

    // The extension is cached: here no step writes a log
    earlier("again");
    start(&h, "again", on).await;
    h.wait_status("g/again", &["finished"], 60).await;
    assert!(!log("again", "build").await["text"].as_str().unwrap().contains("an earlier"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_log_of_a_preparation_here() {
    the_preparation_log("local").await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_log_of_a_preparation_on_a_host() {
    the_preparation_log("gpu1").await;
}

/// The local executor, whose prepare is stopped by the user just before it returns
struct StoppedAtTheEnd {
    local: LocalExecutor,
    app: OnceLock<Arc<App>>,
    fails: bool,
    answers: std::sync::Mutex<Vec<String>>,
    spawned: AtomicUsize,
}

impl Executor for StoppedAtTheEnd {
    fn id(&self) -> &str {
        "local"
    }

    fn prepare<'a>(&'a self, s: &'a LaunchSpec, _log: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        Box::pin(async move {
            for _ in 0..2 {
                let said = self.app.get().unwrap().stop(&s.experiment, &expmgr::users::Actor::SERVER)?;
                self.answers.lock().unwrap().push(said);
            }
            anyhow::ensure!(!self.fails, "the step failed");
            Ok(())
        })
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, anyhow::Result<Handle>> {
        self.spawned.fetch_add(1, Ordering::SeqCst);
        self.local.spawn(p)
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, Poll> {
        self.local.poll(h)
    }

    fn signal<'a>(&'a self, h: &'a Handle, sig: Signal) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.local.signal(h, sig)
    }

    fn sync<'a>(&'a self, h: &'a Handle, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        self.local.sync(h, dir)
    }

    fn checkpoints<'a>(&'a self, h: &'a Handle, rule: &'a Checkpoints) -> BoxFuture<'a, anyhow::Result<Vec<Ckpt>>> {
        self.local.checkpoints(h, rule)
    }

    fn fetch<'a>(&'a self, h: &'a Handle, rel: &'a str, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<PathBuf>> {
        self.local.fetch(h, rel, dir)
    }
}

/// A Stop that comes with the end of the last step still spawns nothing, and one that comes with a step's failure is a
/// stop, not a failure; a second Stop meanwhile changes nothing and says so
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_between_the_last_step_and_the_spawn() {
    for fails in [false, true] {
        let s = setup();
        let x = Arc::new(StoppedAtTheEnd {
            local: LocalExecutor::new(false),
            app: OnceLock::new(),
            fails,
            answers: Default::default(),
            spawned: AtomicUsize::new(0),
        });
        let h = s.server(Some(x.clone())).await;
        let _ = x.app.set(h.app.clone());
        create(&h, "a").await;
        start(&h, "a", "local").await;
        let e = h.wait_status("g/a", &["stopped", "failed", "finished", "running"], 60).await;
        assert_eq!((e["status"].as_str(), e["error"].is_null()), (Some("stopped"), true), "{e}");
        assert_eq!(*x.answers.lock().unwrap(), ["stopping the preparation", "the preparation is being stopped already"]);
        assert_eq!(x.spawned.load(Ordering::SeqCst), 0);
    }
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().worker_threads(3).enable_all().build().unwrap()
}

/// The server goes down during a slow build: the build ends with it. The next server prepares again, or, when a Stop
/// was requested before the end, stops the experiment
fn a_restart_during_the_build(on: &str) {
    let s = setup();
    let (rt, db_path) = (runtime(), OnceLock::new());
    rt.block_on(async {
        let h = s.server(None).await;
        create(&h, "a").await;
        s.slow("a", true);
        start(&h, "a", on).await;
        s.building().await;
        db_path.set(h.app.settings.db_path()).unwrap();
    });
    rt.shutdown_background();

    let rt = runtime();
    rt.block_on(async {
        s.build_ended().await;
        let h = s.server(None).await;
        s.building().await;
        assert_eq!(h.get("/api/experiments/g/a").await["status"], "preparing", "prepared again");
    });
    rt.shutdown_background();

    // Back in the held queue, the log says why the preparation ended
    let hold = json!({"reason": "user", "experiments": [], "since": expmgr::db::now()});
    expmgr::db::Db::open(db_path.get().unwrap()).unwrap().set_state(expmgr::app::QUEUE_HOLD, Some(&hold)).unwrap();
    let rt = runtime();
    rt.block_on(async {
        s.build_ended().await;
        let h = s.server(None).await;
        h.wait_status("g/a", &["queued"], 30).await;
        let log = build_log(&h, "a");
        assert_eq!(log.lines().last(), Some("interrupted: the server went down; the experiment is queued again"), "{log}");
    });
    rt.shutdown_background();

    // The flag is written, and the server gone before it acted on it. The held queue launches nothing that would find it
    let stopping = "UPDATE experiments SET status = 'preparing', stop_requested = 1";
    rusqlite::Connection::open(db_path.get().unwrap()).unwrap().execute(stopping, []).unwrap();
    let rt = runtime();
    rt.block_on(async {
        s.build_ended().await;
        let h = s.server(None).await;
        let e = h.wait_status("g/a", &["stopped", "queued", "preparing", "failed"], 30).await;
        // The first answers may come before the server's recovery
        let e = if e["status"] == "preparing" { h.wait_status("g/a", &["stopped", "queued", "failed"], 30).await } else { e };
        assert_eq!(e["status"], "stopped", "{e}");
        assert!(!h.app.get("g/a").unwrap().stop_requested, "a later start is not stopped by the old request");
        assert_eq!(s.trained("a"), None);
    });
    rt.shutdown_background();
}

#[test]
fn a_restart_during_a_build_here() {
    a_restart_during_the_build("local");
}

#[cfg(unix)]
#[test]
fn a_restart_during_a_step_on_a_host() {
    a_restart_during_the_build("gpu1");
}

/// The server went down after the spawn, before it stored the handle, with a Stop requested: the training is adopted
/// and stopped, not left running behind a `stopped` experiment
#[test]
fn a_stop_requested_before_a_restart_reaches_the_spawned_training() {
    let s = setup();
    let rt = runtime();
    let (db_path, run) = rt.block_on(async {
        let h = s.server(None).await;
        create(&h, "a").await;
        (h.app.settings.db_path(), h.app.settings.experiment_dir("g/a").join("run"))
    });
    rt.shutdown_background();
    std::fs::create_dir_all(&run).unwrap();
    rusqlite::Connection::open(&db_path)
        .unwrap()
        .execute("UPDATE experiments SET status = 'preparing', stop_requested = 1, queued_at = ?", [expmgr::db::now() - 1.0])
        .unwrap();
    let rt = runtime();
    rt.block_on(async {
        let spec = ProcSpec { argv: ["sh", "-c", "sleep 600"].map(String::from).into(), cwd: s.repo.clone(), log: run.join("run.log"), ..Default::default() };
        let local = LocalExecutor::new(false);
        let handle = local.spawn(&spec).await.unwrap();
        let h = s.server(None).await;
        let e = h.wait_status("g/a", &["stopped", "queued", "failed", "interrupted"], 30).await;
        assert_eq!((e["status"].as_str(), e["process"].as_str()), (Some("stopped"), Some(local.describe(&handle).as_str())), "{e}");
        assert!(matches!(local.poll(&handle).await.state, expmgr::executor::RunState::Gone { .. }));
    });
    rt.shutdown_background();
}
