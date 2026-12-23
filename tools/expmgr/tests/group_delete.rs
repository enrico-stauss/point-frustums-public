//! Deleting a group with its experiments: the listing and its confirmation, the refusals, archived and imported
//! experiments, one that fails, a server restart in between, an experiment that comes meanwhile, the CLI and the UI.
//! No training runs here: the run files are written and the statuses set by the test.

mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::http::{Method, StatusCode};
use common::{Harness, harness_of, imported_run, sh, wait_until};
use expmgr::api;
use expmgr::jobs::JobSpec;
use serde_json::{Value, json};

const MANIFEST: &str = r#"
[project]
name = "groups"
[train]
base_config = "config.json"
[adapter]
kind = "argv"
train = ["{python}", "train.py"]
[adapter.checkpoints]
pattern = "*.ckpt"
"#;

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path();
    std::fs::write(repo.join(".gitignore"), "training_logs/\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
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
        sh(repo, &args);
    }
    dir
}

/// A server whose scheduler ticks once, at its start: the statuses the tests set stay
async fn server(repo: &Path) -> Harness {
    harness_of(repo, vec![], |s| s.tick = Duration::from_secs(3600)).await
}

async fn draft(h: &Harness, group: &str, name: &str, from: Option<&str>) -> String {
    let r = h.send(Method::POST, "/api/experiments", json!({"group": group, "name": name, "parent": from})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    format!("{group}/{name}")
}

fn set(h: &Harness, name: &str, column: &'static str, value: &str) {
    h.app.db().update(name, &[(column, value.to_string().into())]).unwrap();
}

fn dir_of(h: &Harness, name: &str) -> PathBuf {
    h.app.settings.experiment_dir(name)
}

/// A finished experiment: a snapshot commit on its branch and a run directory with a checkpoint
async fn finished(h: &Harness, group: &str, name: &str) -> String {
    let id = draft(h, group, name, None).await;
    let code = dir_of(h, &id).join("code");
    std::fs::write(code.join("new.py"), format!("# {id}\n")).unwrap();
    let commit = expmgr::git::snapshot(&code, "snapshot").await.unwrap();
    set(h, &id, "snapshot_commit", &commit);
    set(h, &id, "status", "finished");
    let run = dir_of(h, &id).join("run");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("last.ckpt"), vec![0u8; 1000]).unwrap();
    id
}

async fn plan(h: &Harness, group: &str) -> Value {
    h.get(&format!("/api/groups/{group}/deletion")).await
}

async fn confirm(h: &Harness, group: &str, plan: &Value, with_run: bool) -> (StatusCode, Value) {
    let body = json!({"confirm": plan["confirm"], "with_run": with_run});
    h.call(Method::POST, &format!("/api/groups/{group}/deletion"), Some(body), true).await
}

/// Confirm what is listed now and wait for the end
async fn delete_group(h: &Harness, group: &str, with_run: bool) -> Value {
    let (status, v) = confirm(h, group, &plan(h, group).await, with_run).await;
    assert!(status.is_success(), "{v}");
    h.wait_job(v["job"].as_i64().unwrap()).await
}

async fn names(h: &Harness) -> Vec<String> {
    let all = h.get("/api/experiments?archived=1").await;
    let mut names: Vec<String> = all.as_array().unwrap().iter().map(|e| e["name"].as_str().unwrap().to_string()).collect();
    names.sort();
    names
}

async fn group_exists(h: &Harness, group: &str) -> bool {
    h.get("/api/groups").await.as_array().unwrap().iter().any(|g| g["name"] == group)
}

fn branch_exists(repo: &Path, branch: &str) -> bool {
    !sh(repo, &["git", "branch", "--list", branch]).is_empty()
}

/// Everything of the group goes as single deletions take it: the run directories if asked for (with the runs that
/// restarts kept), archived and imported experiments too; files that are not expmgr's stay
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_group_goes_with_archived_and_imported_experiments() {
    let repo = project();
    let h = server(repo.path()).await;
    let a = finished(&h, "old", "a").await;
    let b = draft(&h, "old", "b", None).await;
    h.send(Method::PATCH, &format!("/api/experiments/{b}"), json!({"archived": true})).await;
    h.send(Method::PATCH, "/api/groups/old", json!({"baseline": a})).await;
    let earlier = dir_of(&h, &a).join("run.failed-1");
    std::fs::create_dir_all(&earlier).unwrap();
    std::fs::write(earlier.join("last.ckpt"), vec![0u8; 500]).unwrap();
    // One import with TensorBoard logs of its own, one that is only registered here
    let own = imported_run(&h, "old", "tb", 10, &[(0, 0.1)]);
    let logs = repo.path().join("training_logs");
    std::fs::create_dir_all(logs.join("old-tb/lightning_logs/version_0")).unwrap();
    std::fs::create_dir_all(logs.join("old-tb/plots")).unwrap();
    std::fs::write(logs.join("old-tb/lightning_logs/version_0/last.ckpt"), vec![0u8; 700]).unwrap();
    imported_run(&h, "old", "foreign", 10, &[(0, 0.1)]);
    // Another group: a fork, and a draft that starts from a checkpoint of `a`
    let fork = draft(&h, "new", "fork", Some(&a)).await;
    let warm = draft(&h, "new", "warm", None).await;
    let ckpt = dir_of(&h, &a).join("run/last.ckpt").display().to_string();
    let config = json!({"init_from": ckpt}).to_string();
    h.send(Method::PUT, &format!("/api/experiments/{warm}/config"), Value::String(config)).await;

    let p = plan(&h, "old").await;
    assert!(p["refusals"].as_array().unwrap().is_empty() && p["deleting"].is_null(), "{p}");
    let row = |n: &str| p["experiments"].as_array().unwrap().iter().find(|r| r["name"] == n).unwrap().clone();
    assert_eq!(p["experiments"].as_array().unwrap().len(), 4, "{p}");
    assert_eq!((row(&a)["n_checkpoints"].as_u64(), row(&a)["older_runs"].clone()), (Some(1), json!({"n": 1, "bytes": 500, "n_checkpoints": 1})));
    assert_eq!(row(&b)["archived"], true);
    assert_eq!((row(&own)["deletable_files"].clone(), row("old/old-foreign")["deletable_files"].clone()), (json!(true), json!(false)));
    let more = p["frees_with_run"].as_u64().unwrap() - p["frees"].as_u64().unwrap();
    assert_eq!(more, 1500 + row(&own)["run"].as_u64().unwrap(), "both runs of a, the logs of tb, nothing of foreign: {p}");
    let affected: Vec<(&str, bool)> =
        p["affected"].as_array().unwrap().iter().map(|a| (a["name"].as_str().unwrap(), a["with_run"].as_bool().unwrap())).collect();
    assert!(affected.len() == 2 && affected.contains(&(&fork, false)) && affected.contains(&(&warm, true)), "{affected:?}");

    let job = delete_group(&h, "old", true).await;
    assert_eq!(job["status"], "done", "{job}");
    let r = &job["result"];
    assert_eq!((r["group_deleted"].as_bool(), r["deleted"].as_array().unwrap().len()), (Some(true), 4), "{job}");
    assert!(!group_exists(&h, "old").await);
    assert_eq!(names(&h).await, [fork, warm]);
    assert!(!dir_of(&h, &a).exists() && !dir_of(&h, &a).parent().unwrap().exists(), "the group's directory goes too");
    assert!(!branch_exists(repo.path(), "exp/old/a") && branch_exists(repo.path(), "exp/new/fork"), "the fork holds the snapshot");
    assert!(!logs.join("old-tb").exists() && logs.join("old-foreign/metrics.db").exists());
    assert_eq!(h.get("/api/storage").await["ignored_runs"].as_array().unwrap().len(), 2);
    assert!(h.app.db().state_keys("delete_group:").unwrap().is_empty());
}

/// Without the tick the run directories stay where they are, and always the branch of a snapshot, as after a single
/// deletion
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_run_directories_stay_unless_asked_for() {
    let repo = project();
    let h = server(repo.path()).await;
    let a = finished(&h, "old", "a").await;
    let job = delete_group(&h, "old", false).await;
    assert_eq!(job["status"], "done", "{job}");
    assert!(!group_exists(&h, "old").await && names(&h).await.is_empty());
    assert!(dir_of(&h, &a).join("run/last.ckpt").exists() && !dir_of(&h, &a).join("code").exists());
    assert!(branch_exists(repo.path(), "exp/old/a"), "the only place of its snapshot");
}

/// One experiment that cannot be deleted now refuses the whole group before anything is deleted; the listing and the
/// refusal name it with what to do. A single deletion refuses the same
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_experiment_in_use_refuses_the_whole_group() {
    let repo = project();
    let h = server(repo.path()).await;
    let a = finished(&h, "g", "a").await;
    let b = finished(&h, "g", "b").await;
    let refused = async |what: &str, next: &str| {
        let p = plan(&h, "g").await;
        assert_eq!(p["refusals"].as_array().unwrap().len(), 1, "{what}: {p}");
        let (status, v) = confirm(&h, "g", &p, true).await;
        let error = v["error"].as_str().unwrap();
        assert!(status == StatusCode::BAD_REQUEST && error.contains(&b) && error.contains(next), "{what}: {v}");
        assert!(p["refusals"][0]["reason"].as_str().unwrap().contains(next), "{what}: {p}");
        let (status, v) = h.call(Method::DELETE, &format!("/api/experiments/{b}?run=1"), None, true).await;
        assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains(next), "{what}, alone: {v}");
        assert_eq!(names(&h).await, [a.clone(), b.clone()], "{what}");
        assert!(dir_of(&h, &a).join("run/last.ckpt").exists() && dir_of(&h, &b).join("run/last.ckpt").exists(), "{what}");
        assert!(!h.app.is_busy(&a), "{what}: the marks are gone");
    };
    for (status, next) in [
        ("running", "expmgr stop g/b"),
        ("preparing", "expmgr stop g/b"),
        ("stopping", "expmgr stop g/b"),
        ("queued", "expmgr stop g/b"),
        ("creating", "wait until it is a draft"),
    ] {
        set(&h, &b, "status", status);
        refused(status, next).await;
    }
    set(&h, &b, "status", "stopping");
    set(&h, &b, "error", "finishing: pulling last.ckpt");
    refused("finalizing", "finishing: pulling last.ckpt").await;
    set(&h, &b, "status", "finished");

    h.app.db().set_state(&format!("pull:{b}"), Some(&json!({"items": ["last.ckpt"]}))).unwrap();
    refused("a pull", "end of the pull").await;
    h.app.db().set_state(&format!("pull:{b}"), None).unwrap();

    // A job of the experiment, one of another that reads its checkpoint, and one that runs its code
    let (ckpt, code) = (dir_of(&h, &b).join("run/last.ckpt").display().to_string(), dir_of(&h, &b).join("code"));
    assert!(code.is_dir());
    for (experiment, reads, cwd) in [(Some(b.as_str()), vec![], PathBuf::new()), (None, vec![ckpt], PathBuf::new()), (None, vec![], code)] {
        let id = {
            let db = h.app.db();
            let id = db.job_insert(experiment, "render", None, "local", &json!({})).unwrap();
            let spec = JobSpec { kind: "render".into(), experiment: experiment.map(String::from), reads, cwd, ..Default::default() };
            db.job_set_spec(id, &serde_json::to_value(&spec).unwrap(), "", "").unwrap();
            id
        };
        refused("a job", &format!("expmgr job-cancel {id}")).await;
        h.app.db().job_finish(id, "cancelled", "", None).unwrap();
    }
    assert_eq!(delete_group(&h, "g", true).await["status"], "done");
}

/// Ends its process with the test
struct Killed(std::process::Child);

impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// An imported run that still trains outside of expmgr refuses its group
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_import_that_still_trains_refuses_the_group() {
    let repo = project();
    let h = server(repo.path()).await;
    let run = imported_run(&h, "old", "tb", 10, &[(0, 0.1)]);
    std::fs::create_dir_all(repo.path().join("training_logs/old-tb/lightning_logs")).unwrap();
    let training = std::process::Command::new(&h.app.settings.python)
        .args(["-c", "import time; time.sleep(120)", "expmgr.launch", "--config", "configs/old-tb.yaml"])
        .spawn()
        .unwrap();
    let training = Killed(training);
    wait_until("the training is seen", async || !h.app.running_legacy_runs().is_empty()).await;
    let (status, v) = confirm(&h, "old", &plan(&h, "old").await, true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("still training"), "{v}");
    assert_eq!(names(&h).await, [run]);
    drop(training);
    wait_until("the training is gone", async || h.app.running_legacy_runs().is_empty()).await;
    assert_eq!(delete_group(&h, "old", true).await["status"], "done");
}

/// The confirmation is for what was listed: an experiment that came since, or one that ran since, refuses it with
/// nothing deleted. A read-only preview lists and refuses
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_group_that_changed_since_the_listing_is_refused() {
    let repo = project();
    let h = server(repo.path()).await;
    let a = finished(&h, "g", "a").await;
    let refused = async |p: &Value| {
        let (status, v) = confirm(&h, "g", p, true).await;
        assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("not what was confirmed"), "{v}");
        assert!(dir_of(&h, &a).join("run/last.ckpt").exists() && !h.app.is_busy(&a));
    };
    let p = plan(&h, "g").await;
    let b = draft(&h, "g", "b", None).await;
    refused(&p).await;
    let p = plan(&h, "g").await;
    set(&h, &b, "status", "finished");
    refused(&p).await;
    let p = plan(&h, "g").await;
    imported_run(&h, "g", "tb", 10, &[(0, 0.1)]);
    refused(&p).await;
    assert_eq!(names(&h).await, [a.clone(), b, "g/g-tb".into()]);

    // The same state under a read-only server
    let p = plan(&h, "g").await;
    let copy = harness_of(repo.path(), vec![], |s| s.read_only = true).await;
    assert_eq!(plan(&copy, "g").await["confirm"], p["confirm"]);
    let (status, v) = confirm(&copy, "g", &p, true).await;
    assert!(status == StatusCode::FORBIDDEN && v["error"].as_str().unwrap().contains("read-only"), "{v}");
}

/// One experiment that fails to delete is reported; the others go, the group stays with it, and a second try takes it
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_experiment_that_fails_stays_and_the_others_go() {
    let repo = project();
    let h = server(repo.path()).await;
    for name in ["a", "b", "c"] {
        finished(&h, "g", name).await;
    }
    h.send(Method::PATCH, "/api/groups/g", json!({"baseline": "g/b"})).await;
    // git does not remove a locked worktree
    let code = dir_of(&h, "g/b").join("code").display().to_string();
    sh(repo.path(), &["git", "worktree", "lock", "--reason", "kept by the test", &code]);
    let job = delete_group(&h, "g", true).await;
    assert_eq!(job["status"], "failed", "{job}");
    let r = &job["result"];
    assert_eq!((r["deleted"].clone(), r["left"].clone(), r["group_deleted"].clone()), (json!(["g/a", "g/c"]), json!(["g/b"]), json!(false)));
    assert!(r["failed"][0]["name"] == "g/b" && r["failed"][0]["error"].as_str().unwrap().contains("locked"), "{job}");
    assert!(job["log"].as_str().unwrap().contains("not deleted: g/b"), "{job}");
    assert_eq!(names(&h).await, ["g/b"]);
    assert!(dir_of(&h, "g/b").join("run/last.ckpt").exists() && !dir_of(&h, "g/c").exists());
    let groups = h.get("/api/groups").await;
    assert_eq!((groups[0]["baseline"].clone(), groups[0]["deleting"].clone()), (json!("g/b"), Value::Null), "{groups}");
    assert!(!h.app.is_busy("g/b"));

    sh(repo.path(), &["git", "worktree", "unlock", &code]);
    assert_eq!(delete_group(&h, "g", true).await["status"], "done");
    assert!(!group_exists(&h, "g").await);
}

/// Holds every change of a git ref while `hold` exists: the deletion of a draft stops at its branch, after its worktree
/// went and before its row does
struct RefGate(PathBuf);

impl RefGate {
    fn install(repo: &Path) -> Self {
        let dir = repo.join("training_logs/gate");
        std::fs::create_dir_all(&dir).unwrap();
        let at = dir.display().to_string().replace('\\', "/");
        let hook = repo.join(".git/hooks/reference-transaction");
        std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
        std::fs::write(&hook, format!("#!/bin/sh\n[ ! -e '{at}/hold' ] || : > '{at}/reached'\nwhile [ -e '{at}/hold' ]; do sleep 0.1; done\n")).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&hook, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::write(dir.join("hold"), "").unwrap();
        Self(dir)
    }

    async fn reached(&self) {
        wait_until("the deletion is at the branch", async || self.0.join("reached").exists()).await;
    }

    fn open(&self) {
        std::fs::remove_file(self.0.join("hold")).unwrap();
    }
}

/// While the deletion runs its experiments are busy (none is moved out of the group), it reports its progress, a second
/// one is refused, and an import that comes into the group stays, with the group
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_comes_into_the_group_meanwhile_stays() {
    let repo = project();
    let h = server(repo.path()).await;
    finished(&h, "g", "a").await;
    draft(&h, "g", "b", None).await;
    let listed = imported_run(&h, "g", "tb", 10, &[(0, 0.1)]);
    let gate = RefGate::install(repo.path());
    let (status, v) = confirm(&h, "g", &plan(&h, "g").await, true).await;
    assert!(status.is_success(), "{v}");
    let job = v["job"].as_i64().unwrap();
    gate.reached().await;

    let running = h.get(&format!("/api/jobs/{job}")).await;
    let p = &running["progress"];
    assert_eq!((p["done"].as_u64(), p["total"].as_u64(), p["message"].as_str()), (Some(1), Some(3), Some("g/b")), "{running}");
    let p = plan(&h, "g").await;
    assert_eq!(p["deleting"].as_i64(), Some(job), "{p}");
    let (status, v) = confirm(&h, "g", &p, true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("being deleted already"), "{v}");
    let (status, v) = h.call(Method::PATCH, &format!("/api/experiments/{listed}"), Some(json!({"group": "safe"})), true).await;
    assert!(status == StatusCode::BAD_REQUEST && v["error"].as_str().unwrap().contains("busy"), "{v}");
    let new = imported_run(&h, "g", "late", 10, &[(0, 0.1)]);

    gate.open();
    let job = h.wait_done(job).await;
    let r = &job["result"];
    assert_eq!((r["group_deleted"].clone(), r["left"].clone(), r["deleted"].as_array().unwrap().len()), (json!(false), json!([new]), 3), "{job}");
    assert!(names(&h).await == [new] && group_exists(&h, "g").await);
}

/// A server that ends in the middle of the second of three deletions: the next one finishes it and goes on with the
/// third under the same job, also where a removal of the worktree was cut short; an experiment that changed meanwhile
/// stays
#[test]
fn a_group_deletion_cut_short_by_a_restart_goes_on() {
    let repo = project();
    let rt1 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt1.block_on(server(repo.path()));
    let (gate, job) = rt1.block_on(async {
        finished(&h, "g", "a").await;
        draft(&h, "g", "b", None).await;
        finished(&h, "g", "c").await;
        finished(&h, "g", "d").await;
        let gate = RefGate::install(repo.path());
        let (status, v) = confirm(&h, "g", &plan(&h, "g").await, true).await;
        assert!(status.is_success(), "{v}");
        gate.reached().await;
        assert_eq!(names(&h).await, ["g/b", "g/c", "g/d"]);
        (gate, v["job"].as_i64().unwrap())
    });
    let (c, db_path) = (dir_of(&h, "g/c"), h.app.settings.db_path());
    drop(h);
    rt1.shutdown_background();
    gate.open();
    // As a killed `git worktree remove` leaves it
    std::fs::remove_file(c.join("code/.git")).unwrap();
    // d ran again meanwhile (under an older binary, which does not know the intent)
    expmgr::db::Db::open(&db_path).unwrap().update("g/d", &[("started", 5.0.into())]).unwrap();

    let rt2 = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let h = rt2.block_on(server(repo.path()));
    rt2.block_on(async {
        let job = h.wait_job(job).await;
        let r = &job["result"];
        assert_eq!(r["deleted"], json!(["g/a", "g/b", "g/c"]), "{job}");
        assert!(r["failed"][0]["name"] == "g/d" && r["failed"][0]["error"].as_str().unwrap().contains("changed"), "{job}");
        assert_eq!(names(&h).await, ["g/d"]);
        assert!(!c.exists() && dir_of(&h, "g/d").join("run/last.ckpt").exists() && !h.app.is_busy("g/d"));
        assert!(h.app.db().state_keys("delete_group:").unwrap().is_empty());
        assert_eq!(delete_group(&h, "g", true).await["status"], "done");
        assert!(!group_exists(&h, "g").await);
    });
    drop(h);
    rt2.shutdown_background();
}

/// An importer that says it started, waits for `go`, then reports a run with a new store
const IMPORTER: &str = r#"
import json, os, sys, time
out = sys.argv[sys.argv.index("--out") + 1]
open("training_logs/started", "w").close()
while not os.path.exists("training_logs/go"):
    time.sleep(0.05)
os.makedirs(os.path.join(out, "old-tb"), exist_ok=True)
open(os.path.join(out, "old-tb", "metrics.db"), "w").close()
print(json.dumps([{"run": "old-tb"}]))
"#;

/// A run removed while an import of it goes on does not come back with the import's end (a restarted server imports
/// while it goes on deleting)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_removed_during_an_import_does_not_come_back() {
    let repo = project();
    let pylib = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(pylib.path().join("expmgr")).unwrap();
    std::fs::write(pylib.path().join("expmgr/importer.py"), IMPORTER).unwrap();
    let h = harness_of(repo.path(), vec![], |s| {
        s.tick = Duration::from_secs(3600);
        s.pylib = pylib.path().to_path_buf();
    })
    .await;
    imported_run(&h, "old", "tb", 10, &[(0, 0.1)]);
    let app = h.app.clone();
    let import = tokio::spawn(async move { app.import(None, false).await });
    wait_until("the importer runs", async || repo.path().join("training_logs/started").exists()).await;
    assert_eq!(delete_group(&h, "old", false).await["status"], "done");
    std::fs::write(repo.path().join("training_logs/go"), "").unwrap();
    import.await.unwrap().unwrap();
    assert!(names(&h).await.is_empty() && !group_exists(&h, "old").await);
    assert!(!h.app.settings.imported_dir().join("old-tb").exists(), "its new store goes too");
}

/// A server on a TCP port, for the CLI and the browser
async fn listen(h: &Harness) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = api::router(h.app.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, service).await.unwrap() });
    url
}

/// `expmgr group-delete`: an empty group goes at once; one with experiments is listed first, with the command that
/// deletes exactly that; its code is good for nothing else
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_lists_first_and_deletes_what_it_listed() {
    let repo = project();
    let h = server(repo.path()).await;
    let url = listen(&h).await;
    let cli = async |args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(["--url", &url, "group-delete"]).args(args).env("EXPMGR_TOKEN", &h.token).current_dir(repo.path());
        let out = cmd.output().await.unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    h.send(Method::POST, "/api/groups", json!({"name": "empty"})).await;
    let (ok, _, err) = cli(&["empty"]).await;
    assert!(ok && !group_exists(&h, "empty").await, "{err}");

    finished(&h, "g", "a").await;
    let (ok, listing, err) = cli(&["g", "--with-run"]).await;
    let code = serde_json::from_str::<Value>(&listing).unwrap()["confirm"].as_str().unwrap().to_string();
    assert!(!ok && err.contains(&format!("expmgr group-delete g --with-run --yes {code}")), "{err}");
    assert!(!cli(&["g", "--yes"]).await.0, "--yes needs the code");
    finished(&h, "g", "b").await;
    let (ok, _, err) = cli(&["g", "--with-run", "--yes", &code]).await;
    assert!(!ok && err.contains("not what was confirmed"), "{err}");
    assert_eq!(names(&h).await, ["g/a", "g/b"]);

    set(&h, "g/b", "status", "queued");
    let (ok, _, err) = cli(&["g"]).await;
    assert!(!ok && err.contains("expmgr stop g/b") && !err.contains("--yes"), "{err}");
    set(&h, "g/b", "status", "finished");
    let (_, listing, _) = cli(&["g"]).await;
    let code = serde_json::from_str::<Value>(&listing).unwrap()["confirm"].as_str().unwrap().to_string();
    let (ok, out, err) = cli(&["g", "--with-run", "--yes", &code, "--wait"]).await;
    assert!(ok, "{out}\n{err}");
    assert!(names(&h).await.is_empty() && !group_exists(&h, "g").await);
}

/// The dialog on the System page, on a phone and a desktop (dev/browser.py, headless Chrome): a refusal, the button that
/// needs the typed name, what the ticked run directories change, the deletion and its result. Needs Chrome, hence opt-in:
/// `cargo test --test group_delete -- --ignored web_pages` (CI runs it)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn web_pages_delete_a_group() {
    let repo = project();
    let h = server(repo.path()).await;
    let url = listen(&h).await;
    let mut steps = vec![];
    // Waits for what the steps need instead of a fixed time: a loaded machine takes long to measure
    let until = |condition: &str, then: &str| {
        json!({"eval": format!("(async () => {{
            for (let i = 0; !({condition}); i++) {{
                if (i > 300) throw new Error('not within 30 s: ' + {condition:?});
                await new Promise((r) => setTimeout(r, 100));
            }}
            {then}
            return 1;
        }})()"), "settle": 0.2})
    };
    let open = |group: &str| {
        let row = format!(".disk-legend tr[data-g=\"{group}\"]");
        let click = format!("document.querySelector('.disk-pie').onclick(); document.querySelector('{row}').click(); document.querySelector('#disk-panel [data-delgroup]').click();");
        [until("document.querySelector('.disk-pie')", &click), until("document.querySelector('#gd-yes, #gd-again')", "")]
    };
    let fits = json!({"eval": "(() => { const b = document.querySelector('dialog[open]').getBoundingClientRect(); if (b.left < 0 || b.right > innerWidth || b.bottom > innerHeight) throw new Error('the dialog does not fit'); return 1; })()"});
    let text = |what: &str| json!({"eval": format!("'{what}: ' + document.querySelector('dialog[open]').innerText.replace(/\\s+/g, ' ')"), "settle": 0.2});
    for device in ["phone", "desktop"] {
        let busy = format!("busy-{device}");
        let old = format!("old-{device}");
        finished(&h, &busy, "a").await;
        set(&h, &format!("{busy}/a"), "status", "queued");
        finished(&h, &old, "a").await;
        draft(&h, &old, "b", None).await;
        h.send(Method::PATCH, &format!("/api/experiments/{old}/b"), json!({"archived": true})).await;
        let fork = draft(&h, "kept", device, Some(&format!("{old}/a"))).await;
        assert!(fork.starts_with("kept/"));
        let code = h.send(Method::POST, "/api/pair", json!({"label": "web"})).await["code"].as_str().unwrap().to_string();
        steps.extend([
            json!({"device": device}),
            json!({"goto": format!("{url}/login?code={code}&next=/%23/system"), "settle": 3}),
        ]);
        steps.extend(open(&busy));
        steps.extend([
            text("refused"),
            fits.clone(),
            json!({"eval": "document.querySelector('#gd-close').click(); 1"}),
        ]);
        steps.extend(open(&old));
        steps.extend([
            text("asked"),
            fits.clone(),
            json!({"eval": format!("(() => {{
                const d = document.querySelector('dialog[open]'), yes = d.querySelector('#gd-yes'), name = d.querySelector('#gd-name');
                const type = (t) => {{ name.value = t; name.dispatchEvent(new Event('input')); return yes.disabled; }};
                const states = [yes.disabled, type('{old}x'), type('{old}')];
                d.querySelector('#gd-run').click();
                return 'button disabled: ' + states.join() + ' | ' + d.querySelector('#gd-what').innerText.replace(/\\s+/g, ' ');
            }})()")}),
            json!({"eval": "document.querySelector('#gd-yes').click(); 1"}),
            until("document.querySelector('dialog[open] .msg')", ""),
            text("result"),
            fits.clone(),
            json!({"eval": "document.querySelector('#gd-close').click(); 1"}),
            until(&format!("document.querySelector('.disk-legend') && !document.querySelector('.disk-legend tr[data-g=\"{old}\"]')"), ""),
        ]);
    }
    let script = repo.path().join("training_logs/steps.json");
    std::fs::write(&script, json!(steps).to_string()).unwrap();
    let browser = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("dev/browser.py");
    let run = tokio::process::Command::new("python3").arg(browser).arg(&script).output().await.unwrap();
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "{out}\n{}", String::from_utf8_lossy(&run.stderr));
    for device in ["phone", "desktop"] {
        let old = format!("old-{device}");
        for shown in [
            format!("busy-{device}/a is queued; stop it first (expmgr stop busy-{device}/a)"),
            format!("kept/{device} (another group): a fork of {old}/a"),
            format!("The group {old} and its 2 experiments are deleted."),
        ] {
            assert!(out.contains(&shown), "{shown}\n{out}");
        }
        assert!(!dir_of(&h, &format!("{old}/a")).exists(), "with its run directory");
    }
    for shown in ["2 experiments, 1 of them archived", "button disabled: true,true,false | ", "the checkpoints of 1 experiment (a)"] {
        assert_eq!(out.matches(shown).count(), 2, "{shown}\n{out}");
    }
    assert!(names(&h).await.iter().all(|n| n.starts_with("busy-") || n.starts_with("kept/")));
}
