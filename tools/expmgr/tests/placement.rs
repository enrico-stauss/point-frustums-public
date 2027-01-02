//! Slots and placement: the scheduler starts each queued experiment where its placement (`local`, a host, or
//! `any-remote`) has a free slot. Fake executors stand in for the hosts, so that a test decides when a training ends
//! and whether a training outside expmgr runs; they outlive a server restart like real processes do.

mod common;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::{Method, StatusCode};
use common::{Harness, harness_of, sh, wait_until};
use expmgr::app::QueuePolicy;
use expmgr::executor::{BoxFuture, Ckpt, Executor, Handle, Poll, ProcSpec, RunState, Signal};
use expmgr::settings::Settings;
use serde_json::{Value, json};

const MANIFEST: &str = r#"
[project]
name = "placed"
[train]
base_config = "fake.json"
[build]
key_paths = []
[adapter]
kind = "argv"
train = ["{python}", "never-run.py", "{config}"]

[[jobs]]
kind = "writer"
argv = ["/bin/sh", "-c", "echo '{{\"done\": 0, \"total\": 1}}' >\"$EXPMGR_PROGRESS\"; sleep 120"]
writes = ["{repo}/data"]
"#;

/// A machine that runs trainings: it records what it started and ends a training when the test says so
struct FakeHost {
    id: String,
    /// The run logs of the trainings it started
    started: Mutex<Vec<String>>,
    /// The experiments whose training ended
    ended: Mutex<HashSet<String>>,
    /// A training outside expmgr runs on it
    outside: AtomicBool,
}

impl FakeHost {
    fn new(id: &str) -> Arc<Self> {
        Arc::new(Self { id: id.into(), started: Mutex::default(), ended: Mutex::default(), outside: AtomicBool::new(false) })
    }

    fn end(&self, name: &str) {
        self.ended.lock().unwrap().insert(name.to_string());
    }

    /// The experiments it started, in order
    fn started(&self) -> Vec<String> {
        let name = |log: &String| log.split("/experiments/").nth(1).and_then(|r| r.strip_suffix("/run/run.log")).unwrap().to_string();
        self.started.lock().unwrap().iter().map(name).collect()
    }
}

impl Executor for FakeHost {
    fn id(&self) -> &str {
        &self.id
    }

    fn spawn<'a>(&'a self, p: &'a ProcSpec) -> BoxFuture<'a, anyhow::Result<Handle>> {
        let log = p.log.display().to_string().replace('\\', "/");
        self.started.lock().unwrap().push(log.clone());
        Box::pin(async move { Handle::new(&self.id, expmgr::db::now(), json!({"log": log})) })
    }

    fn poll<'a>(&'a self, h: &'a Handle) -> BoxFuture<'a, Poll> {
        let log: String = h.id::<Value>().unwrap()["log"].as_str().unwrap().to_string();
        let ended = self.ended.lock().unwrap().iter().any(|n| log.contains(&format!("/{n}/run/")));
        Box::pin(async move { Poll::single(if ended { RunState::Gone { exit: Some(0) } } else { RunState::Alive }) })
    }

    fn signal<'a>(&'a self, _h: &'a Handle, _sig: Signal) -> BoxFuture<'a, anyhow::Result<bool>> {
        Box::pin(async { Ok(true) })
    }

    fn sync<'a>(&'a self, _h: &'a Handle, _dir: &'a Path) -> BoxFuture<'a, anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn checkpoints<'a>(&'a self, _h: &'a Handle, _rule: &'a expmgr::adapter::Checkpoints) -> BoxFuture<'a, anyhow::Result<Vec<Ckpt>>> {
        Box::pin(async { Ok(vec![]) })
    }

    fn fetch<'a>(&'a self, _h: &'a Handle, rel: &'a str, dir: &'a Path) -> BoxFuture<'a, anyhow::Result<PathBuf>> {
        Box::pin(async move { Ok(dir.join(rel)) })
    }

    fn external_processes(&self, _ours: &[Handle], _m: &expmgr::manifest::Manifest) -> Vec<expmgr::procs::TrainingProcess> {
        let outside = expmgr::procs::TrainingProcess { pid: 99, pgid: 99, command: "python train.py".into(), kind: "training".into() };
        if self.outside.load(Ordering::SeqCst) { vec![outside] } else { vec![] }
    }
}

/// A project whose trainings never run here, and the hosts table with `hosts` (alias, slots)
fn project(hosts: &[(&str, i64)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path();
    std::fs::write(repo.join(".gitignore"), "training_logs/\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(repo.join("fake.json"), "{}").unwrap();
    for args in [
        vec!["git", "init", "-q", "-b", "main"],
        vec!["git", "config", "user.email", "test@example.com"],
        vec!["git", "config", "user.name", "Test"],
        vec!["git", "config", "commit.gpgsign", "false"],
        vec!["git", "add", "."],
        vec!["git", "commit", "-q", "-m", "init"],
    ] {
        sh(repo, &args);
    }
    // The rows exist before the server, so that the fakes given to it take the place of the hosts' own executors
    let settings = expmgr::settings::Settings::new(repo).unwrap();
    let db = expmgr::db::Db::open(&settings.db_path()).unwrap();
    for (alias, slots) in hosts {
        db.add_host(alias, &format!("/hosts/{alias}"), None, &Default::default()).unwrap();
        let change = expmgr::hosts::HostChange { slots: Some(*slots), ..Default::default() };
        db.update_host(alias, &change).unwrap();
    }
    dir
}

/// A server with these executors; a host it reaches itself (one changed through the API) is a directory that does
/// not exist, never ssh
async fn server(repo: &Path, fakes: &[Arc<FakeHost>], block_on_external: bool) -> Harness {
    server_with(repo, fakes, |s| s.block_on_external = block_on_external).await
}

async fn server_with(repo: &Path, fakes: &[Arc<FakeHost>], tune: impl FnOnce(&mut Settings)) -> Harness {
    let executors = fakes.iter().map(|f| f.clone() as Arc<dyn Executor>).collect();
    let nowhere = repo.join("no-such-host-root");
    harness_of(repo, executors, move |s| {
        s.hosts_local_root = Some(nowhere);
        tune(s);
    })
    .await
}

async fn create(h: &Harness, name: &str) {
    let (g, n) = name.split_once('/').unwrap();
    let r = h.send(Method::POST, "/api/experiments", json!({"group": g, "name": n})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

/// Create and queue `name` on `on`
async fn queue(h: &Harness, name: &str, on: &str) {
    create(h, name).await;
    h.send(Method::POST, &format!("/api/experiments/{name}/start?validate=0&on={on}"), json!({})).await;
}

async fn status(h: &Harness, name: &str) -> String {
    h.get(&format!("/api/experiments/{name}")).await["status"].as_str().unwrap().to_string()
}

/// The statuses of `names` (after a few ticks, so that what would start has started)
async fn statuses(h: &Harness, names: &[&str]) -> Vec<String> {
    tokio::time::sleep(Duration::from_millis(1200)).await;
    let mut out = vec![];
    for n in names {
        out.push(status(h, n).await);
    }
    out
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
}

/// Two hosts run a training each at once; when the one on host a ends, the next one placed on a starts although the
/// queue's head waits for the busy host b; each placement keeps its order; the queue hold stops all of them. The
/// server restarts between the starts and the end
#[test]
fn each_host_runs_its_own_queue_in_order() {
    let repo = project(&[("a", 1), ("b", 1)]);
    let (a, b) = (FakeHost::new("a"), FakeHost::new("b"));
    let names = ["g/a1", "g/b1", "g/b2", "g/a2", "g/a3"];
    let rt1 = runtime();
    let h = rt1.block_on(server(repo.path(), &[a.clone(), b.clone()], false));
    rt1.block_on(async {
        h.send(Method::POST, "/api/queue/hold", json!({})).await;
        for name in names {
            queue(&h, name, &name[2..3]).await;
        }
        assert_eq!(statuses(&h, &names).await, ["queued"; 5], "the hold stops every placement");
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        wait_until("a1 and b1 run", async || status(&h, "g/a1").await == "running" && status(&h, "g/b1").await == "running").await;
        assert_eq!(statuses(&h, &names[2..]).await, ["queued"; 3], "one slot each");
        let e = h.get("/api/experiments/g/b1").await;
        assert_eq!((e["executor"].as_str(), e["placement"].as_str()), (Some("b"), Some("b")), "{e}");
    });
    drop(h);
    rt1.shutdown_background();

    let rt2 = runtime();
    let h = rt2.block_on(server(repo.path(), &[a.clone(), b.clone()], false));
    rt2.block_on(async {
        assert_eq!(statuses(&h, &names).await, ["running", "running", "queued", "queued", "queued"], "adopted, nothing more");
        a.end("g/a1");
        wait_until("a2 runs on a", async || status(&h, "g/a2").await == "running").await;
        assert_eq!(statuses(&h, &["g/a1", "g/b2", "g/a3"]).await, ["finished", "queued", "queued"]);
        assert_eq!((a.started(), b.started()), (vec!["g/a1".to_string(), "g/a2".into()], vec!["g/b1".to_string()]));
        // Placed elsewhere while queued, it keeps its place in the queue
        h.send(Method::POST, "/api/experiments/g/a3/place", json!({"on": "b"})).await;
        b.end("g/b1");
        wait_until("b2 runs on b", async || status(&h, "g/b2").await == "running").await;
        assert_eq!(status(&h, "g/a3").await, "queued", "after b2, its elder on b");
    });
    drop(h);
    rt2.shutdown_background();
}

/// The default: whoever trained least lately. Bob trained for ten hours, alice for a moment after that, so both of hers
/// start before his next one, although it is first in the queue. The deletion of what bob trained and a restart of the
/// server do not change it
#[test]
fn the_user_who_trained_least_is_next() {
    let repo = project(&[("a", 1)]);
    let a = FakeHost::new("a");
    let add = async |h: &Harness, name: &str, owner: &str| {
        queue(h, name, "a").await;
        h.send(Method::PATCH, &format!("/api/experiments/{name}"), json!({"owner": owner})).await;
    };
    let run = async |h: &Harness, name: &str| {
        wait_until(name, async || status(h, name).await == "running").await;
        a.end(name);
        wait_until(name, async || status(h, name).await == "finished").await;
    };
    let rt1 = runtime();
    let h = rt1.block_on(server(repo.path(), &[a.clone()], false));
    rt1.block_on(async {
        h.send(Method::POST, "/api/queue/hold", json!({})).await;
        add(&h, "g/b0", "bob").await;
        add(&h, "g/a0", "alice").await;
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        run(&h, "g/b0").await;
        run(&h, "g/a0").await;
        h.send(Method::POST, "/api/queue/hold", json!({})).await;
        h.send(Method::DELETE, "/api/experiments/g/b0?force=1", json!({})).await;
    });
    drop(h);
    rt1.shutdown_background();
    let db = expmgr::db::Db::open(&Settings::new(repo.path()).unwrap().db_path()).unwrap();
    let earlier = "UPDATE events SET at = at - 36000 WHERE experiment = 'g/b0' AND kind = 'experiment.preparing'";
    assert_eq!(db.conn.execute(earlier, []).unwrap(), 1);
    drop(db);

    let rt2 = runtime();
    let h = rt2.block_on(server(repo.path(), &[a.clone()], false));
    rt2.block_on(async {
        assert_eq!(h.get("/api/system").await["queue_policy"], "time");
        for (name, owner) in [("g/b1", "bob"), ("g/a1", "alice"), ("g/a2", "alice")] {
            add(&h, name, owner).await;
        }
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        for name in ["g/a1", "g/a2", "g/b1"] {
            run(&h, name).await;
        }
    });
    assert_eq!(a.started(), ["g/b0", "g/a0", "g/a1", "g/a2", "g/b1"]);
    drop(h);
    rt2.shutdown_background();
}

/// `--queue-policy turns`, one slot and two users: alice's sweep was queued first, yet bob's only experiment starts after
/// the first of it; a restart in between changes nothing, and alice's own keep their order
#[test]
fn users_take_turns() {
    let repo = project(&[("a", 1)]);
    let a = FakeHost::new("a");
    let turns = |s: &mut Settings| s.queue_policy = QueuePolicy::Turns;
    let rt1 = runtime();
    let h = rt1.block_on(server_with(repo.path(), &[a.clone()], turns));
    rt1.block_on(async {
        h.send(Method::POST, "/api/queue/hold", json!({})).await;
        for (name, owner) in [("g/a1", "alice"), ("g/a2", "alice"), ("g/a3", "alice"), ("g/b1", "bob"), ("g/n1", "")] {
            queue(&h, name, "a").await;
            h.send(Method::PATCH, &format!("/api/experiments/{name}"), json!({"owner": owner})).await;
        }
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        wait_until("a1 runs", async || status(&h, "g/a1").await == "running").await;
    });
    drop(h);
    rt1.shutdown_background();

    let rt2 = runtime();
    let h = rt2.block_on(server_with(repo.path(), &[a.clone()], turns));
    rt2.block_on(async {
        for (ended, next) in [("g/a1", "g/b1"), ("g/b1", "g/n1"), ("g/n1", "g/a2"), ("g/a2", "g/a3")] {
            a.end(ended);
            wait_until(next, async || status(&h, next).await == "running").await;
        }
    });
    assert_eq!(a.started(), ["g/a1", "g/b1", "g/n1", "g/a2", "g/a3"]);
    drop(h);
    rt2.shutdown_background();
}

/// `--queue-policy fifo`: the queue order, whoever they belong to
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_in_first_out_knows_no_users() {
    let repo = project(&[("a", 1)]);
    let a = FakeHost::new("a");
    let h = server_with(repo.path(), &[a.clone()], |s| s.queue_policy = QueuePolicy::Fifo).await;
    assert_eq!(h.get("/api/system").await["queue_policy"], "fifo");
    h.send(Method::POST, "/api/queue/hold", json!({})).await;
    for (name, owner) in [("g/a1", "alice"), ("g/a2", "alice"), ("g/b1", "bob")] {
        queue(&h, name, "a").await;
        h.send(Method::PATCH, &format!("/api/experiments/{name}"), json!({"owner": owner})).await;
    }
    h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
    for name in ["g/a1", "g/a2", "g/b1"] {
        wait_until(name, async || status(&h, name).await == "running").await;
        a.end(name);
    }
    assert_eq!(a.started(), ["g/a1", "g/a2", "g/b1"]);
}

/// `any-remote` takes the first free host that is enabled and answers: a disabled host and one whose last check failed
/// take nothing, also when a training is placed on them by name
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn any_remote_takes_the_first_free_enabled_reachable_host() {
    let repo = project(&[("a", 1), ("b", 1), ("c", 1)]);
    {
        let db = expmgr::db::Db::open(&expmgr::settings::Settings::new(repo.path()).unwrap().db_path()).unwrap();
        db.host_checked("b", &Err(anyhow::anyhow!("ssh: connect to host b: Connection timed out"))).unwrap();
    }
    let (a, b, c) = (FakeHost::new("a"), FakeHost::new("b"), FakeHost::new("c"));
    let h = server(repo.path(), &[a.clone(), b.clone(), c.clone()], false).await;
    h.send(Method::PATCH, "/api/hosts/a", json!({"enabled": false})).await;
    // A host and its slots are added together or not at all
    let (code, v) = h.call(Method::POST, "/api/hosts", Some(json!({"alias": "d", "workdir": "/w", "slots": 0})), true).await;
    assert!(code == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("at least 1"), "{v}");
    assert_eq!(h.get("/api/hosts").await.as_array().unwrap().len(), 3, "no host d without its slots");
    let hosts = h.get("/api/hosts").await;
    let row = |alias: &str| hosts.as_array().unwrap().iter().find(|x| x["alias"] == alias).unwrap().clone();
    assert_eq!((row("a")["enabled"].as_bool(), row("b")["unreachable_since"].is_f64()), (Some(false), true), "{hosts}");
    assert!(row("c")["unreachable_since"].is_null(), "{hosts}");

    queue(&h, "g/x", "any-remote").await;
    wait_until("x runs on c", async || status(&h, "g/x").await == "running").await;
    assert_eq!(h.get("/api/experiments/g/x").await["executor"], "c");
    queue(&h, "g/y", "any-remote").await;
    queue(&h, "g/on-b", "b").await;
    assert_eq!(statuses(&h, &["g/y", "g/on-b"]).await, ["queued", "queued"], "nothing takes them while c is busy");
    assert_eq!(h.get("/api/hosts").await[2]["running"], json!(["g/x"]));
    c.end("g/x");
    wait_until("y runs on c", async || status(&h, "g/y").await == "running").await;
    assert!(a.started().is_empty() && b.started().is_empty());
    assert_eq!(status(&h, "g/on-b").await, "queued");
    let hosts = h.get("/api/hosts").await;
    let row = |alias: &str| hosts.as_array().unwrap().iter().find(|x| x["alias"] == alias).unwrap().clone();
    assert_eq!((row("b")["queued"].clone(), row("c")["queued"].clone()), (json!(1), json!(0)), "{hosts}");
    assert!(row("a")["idle_since"].is_null() && row("c")["idle_since"].is_null(), "a never ran one, c runs y: {hosts}");
    c.end("g/y");
    wait_until("c is idle", async || h.get("/api/hosts").await[2]["idle_since"].is_f64()).await;

    // Where it may run is checked, and only the server sets it
    let (code, v) = h.call(Method::POST, "/api/experiments/g/on-b/place", Some(json!({"on": "nope"})), true).await;
    assert!(code == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("no host named nope"), "{v}");
    let (code, v) = h.call(Method::PATCH, "/api/experiments/g/on-b", Some(json!({"options": {"placement": "c"}})), true).await;
    assert!(code == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("expmgr place"), "{v}");
    let (code, v) = h.call(Method::DELETE, "/api/hosts/b", None, true).await;
    assert!(code == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("g/on-b"), "queued for it: {v}");
}

/// A training outside expmgr on this machine holds back only the trainings placed here
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_outside_training_blocks_only_local_placements() {
    let repo = project(&[("a", 1)]);
    let (here, a) = (FakeHost::new("local"), FakeHost::new("a"));
    here.outside.store(true, Ordering::SeqCst);
    let h = server(repo.path(), &[here.clone(), a.clone()], true).await;
    queue(&h, "g/l1", "local").await;
    queue(&h, "g/a1", "a").await;
    wait_until("a1 runs on a", async || status(&h, "g/a1").await == "running").await;
    assert_eq!(status(&h, "g/l1").await, "queued");
    assert_eq!(h.get("/api/system").await["blocked_by_external"], true);
    here.outside.store(false, Ordering::SeqCst);
    wait_until("l1 runs here", async || status(&h, "g/l1").await == "running").await;
    assert_eq!(h.get("/api/experiments/g/l1").await["executor"], "local");
}

/// A training that waits for a job holds back only the others placed where it is; one for any-remote behind it may take
/// that host's free slot meanwhile (work-conserving, intended)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_waiting_for_a_job_leaves_its_host_to_any_remote() {
    let repo = project(&[("a", 1)]);
    let a = FakeHost::new("a");
    let h = server(repo.path(), &[a.clone()], false).await;
    let data = expmgr::files::canonicalize(repo.path()).unwrap().join("data");
    let writer = h.send(Method::POST, "/api/jobs", json!({"kind": "writer", "params": {}})).await["job"].as_i64().unwrap();
    wait_until("the writer runs", async || h.get(&format!("/api/jobs/{writer}")).await["progress"]["started"].is_f64()).await;

    create(&h, "g/reads").await;
    h.send(Method::PUT, "/api/experiments/g/reads/config", Value::String(json!({"data_root": data.join("x")}).to_string())).await;
    h.send(Method::POST, "/api/experiments/g/reads/start?validate=0&on=a", json!({})).await;
    queue(&h, "g/on-a", "a").await;
    wait_until("reads waits for the job", async || h.get("/api/system").await["queue_waiting"]["experiment"] == "g/reads").await;
    queue(&h, "g/anywhere", "any-remote").await;
    wait_until("anywhere runs on a", async || status(&h, "g/anywhere").await == "running").await;
    assert_eq!(statuses(&h, &["g/reads", "g/on-a"]).await, ["queued", "queued"], "FIFO within a: on-a waits behind reads");

    // The job ends and a is free again: the one that waited starts first
    h.send(Method::POST, &format!("/api/jobs/{writer}/cancel"), json!({})).await;
    a.end("g/anywhere");
    wait_until("reads runs on a", async || status(&h, "g/reads").await == "running").await;
    assert_eq!(status(&h, "g/on-a").await, "queued");
}
