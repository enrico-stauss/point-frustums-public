//! `expmgr init` as a new user runs it, with the real binary: from an empty directory to a training with live scalars that
//! is stopped and goes on

mod common;

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};

struct Project {
    dir: tempfile::TempDir,
    url: String,
    server: Option<Child>,
}

impl Project {
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_expmgr"));
        command.args(args).current_dir(self.dir.path()).env("EXPMGR_URL", &self.url).env_remove("EXPMGR_REPO").env_remove("EXPMGR_TOKEN");
        command
    }

    /// What a command prints, or its error
    fn run(&self, args: &[&str]) -> Result<String, String> {
        let out = self.command(args).output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
        if out.status.success() { Ok(text(&out.stdout)) } else { Err(text(&out.stderr)) }
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.run(args).unwrap()).unwrap()
    }

    /// The experiment once `done` says so; its log if that takes too long
    fn wait(&self, name: &str, what: &str, done: impl Fn(&Value) -> bool) -> Value {
        let begin = Instant::now();
        loop {
            let e = self.json(&["show", name]);
            if done(&e) {
                return e;
            }
            assert!(begin.elapsed() < Duration::from_secs(120), "{what}: {e}\n{:?}", self.run(&["log", name]));
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        if let Some(server) = &mut self.server {
            let _ = server.kill();
            let _ = server.wait();
        }
    }
}

/// The interpreter of the tests, as `common::harness_of` finds it
fn python() -> String {
    std::env::var("EXPMGR_TEST_PYTHON").unwrap_or_else(|_| {
        let repo = expmgr::settings::main_checkout(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        repo.join(expmgr::manifest::VENV_PYTHON).display().to_string()
    })
}

#[test]
fn a_new_project_trains_stops_and_goes_on() {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut p = Project { dir: tempfile::tempdir().unwrap(), url: format!("http://127.0.0.1:{port}"), server: None };
    let said = p.run(&["init", "plain"]).unwrap();
    assert!(said.contains("wrote .gitignore, expmgr.toml, train.py, config.toml"), "{said}");
    git_init(p.dir.path());
    // (a real training may run on this machine)
    let mut serve = p.command(&["serve", "--no-block-on-external", "--bind", &format!("127.0.0.1:{port}"), "--python", &python()]);
    p.server = Some(serve.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap());
    let begin = Instant::now();
    while p.run(&["queue"]).is_err() {
        assert!(begin.elapsed() < Duration::from_secs(60), "no server: {:?}", p.run(&["queue"]));
        std::thread::sleep(Duration::from_millis(200));
    }

    // The config keeps its format, comments included
    let quick = ["--option", "EXPMGR_HEARTBEAT_SECS=0.2", "--option", "EXPMGR_FLUSH_SECS=0.2"];
    p.run(&[&["new", "first/run", "--wait"], &quick[..]].concat()).unwrap();
    let file = p.dir.path().join("training_logs/experiments/first/run/code/experiments/first/run/config.toml");
    let config = std::fs::read_to_string(&file).unwrap();
    assert_eq!(config, std::fs::read_to_string(p.dir.path().join("config.toml")).unwrap());
    let shorter = p.dir.path().join("training_logs/shorter.toml");
    std::fs::write(&shorter, config.replace("steps = 600", "steps = 200")).unwrap();
    p.run(&["set-config", "first/run", shorter.to_str().unwrap()]).unwrap();

    // It trains: live progress and scalars, and a checkpoint to go on from
    p.run(&["start", "first/run", "--wait"]).unwrap();
    let e = p.wait("first/run", "it did not get to a checkpoint", |e| e["progress"]["phase"] == "training" && e["resumable"] == true);
    assert_eq!((&e["status"], &e["progress"]["total_steps"]), (&json!("running"), &json!(200)), "{e}");
    let loss = |p: &Project| p.json(&["scalars", "first/run", "--tags", "loss/train"])["loss/train"].as_array().cloned().unwrap_or_default();
    assert!(!loss(&p).is_empty());

    p.run(&["stop", "first/run"]).unwrap();
    let e = p.wait("first/run", "it did not stop", |e| !["running", "stopping"].contains(&e["status"].as_str().unwrap()));
    assert_eq!((&e["status"], &e["meta"]["status"]), (&json!("stopped"), &json!("interrupted")), "{e}");
    let stopped_at = e["progress"]["step"].as_i64().unwrap();
    assert!((50..200).contains(&stopped_at), "{e}");

    p.run(&["resume", "first/run"]).unwrap();
    let e = p.wait("first/run", "it did not finish", |e| ["finished", "failed", "interrupted"].contains(&e["status"].as_str().unwrap()));
    assert_eq!((&e["status"], &e["progress"]["fraction"], &e["exit_code"]), (&json!("finished"), &json!(1.0), &json!(0)), "{e}");
    let store = rusqlite::Connection::open(e["metrics_db"].as_str().unwrap()).unwrap();
    let resumed: i64 = store.query_row("SELECT step FROM events WHERE kind = 'resume'", [], |r| r.get(0)).unwrap();
    assert_eq!(resumed, stopped_at, "it saved a checkpoint when it was stopped");
    let steps: Vec<i64> = loss(&p).iter().map(|point| point[0].as_i64().unwrap()).collect();
    assert_eq!(steps, (1..=200).collect::<Vec<_>>());
    assert!(e["summary"]["loss"]["last"].as_f64().unwrap() < 1.0, "it learns: {}", e["summary"]);

    // A fork is compared with it key by key
    p.run(&["new", "first/faster", "--from", "first/run", "--wait"]).unwrap();
    let faster = p.dir.path().join("training_logs/faster.toml");
    std::fs::write(&faster, p.run(&["config", "first/faster"]).unwrap().replace("lr = 0.02", "lr = 0.1")).unwrap();
    p.run(&["set-config", "first/faster", faster.to_str().unwrap()]).unwrap();
    let diff = p.run(&["config-diff", "first/faster", "--against", "first/run"]).unwrap();
    assert!(diff.contains("1 differences") && diff.contains("changed lr: 0.02 -> 0.1"), "{diff}");
}
