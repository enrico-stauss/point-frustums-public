//! Hosts whose machine a plugin starts and stops, end to end over the `Local` transport with a fake provider
//! (data/fake_provider.py): start, a training, stop; a machine that goes away and comes back with its disk; a provider
//! that answers nonsense, has no machine free or takes its time across a restart of the server; and the idle stop.
//!
//! Unix only, like the agent (see tests/ssh_host.rs).
#![cfg(unix)]

mod common;

use std::path::PathBuf;
use std::time::Duration;

use axum::http::{Method, StatusCode};
use common::{Harness, git_init, harness_tuned, host_python, script, wait_until};
use expmgr::plugins::Plugin;
use serde_json::{Value, json};

const MANIFEST: &str = r#"
[project]
name = "fake"
[train]
base_config = "fake.yaml"
[build]
key_paths = []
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
"#;

const PLUGIN: &str = r#"
name = "fake"
protocol = 1
command = ["{python}", "{plugin}/fake_provider.py"]
[fields]
vm = { label = "VM", required = true, help = "its name" }
"#;

struct Setup {
    _dir: tempfile::TempDir,
    repo: PathBuf,
    workdir: PathBuf,
    root: PathBuf,
    /// The provider's world
    home: PathBuf,
    plugin: PathBuf,
}

impl Setup {
    fn state_of(&self, vm: &str) -> String {
        let world: Value = serde_json::from_str(&std::fs::read_to_string(self.home.join("world")).unwrap()).unwrap();
        world["vms"][vm]["state"].as_str().unwrap().to_string()
    }

    fn calls(&self, verb: &str) -> usize {
        std::fs::read_to_string(self.home.join("calls")).unwrap_or_default().lines().filter(|l| *l == verb).count()
    }

    /// The machine goes away as a Spot VM does: its processes end, its disk stays
    fn take_away(&self, name: &str) {
        let record = self.workdir.join(format!("experiments/{name}/run/.expmgr-launch.json"));
        let record: Value = serde_json::from_str(&std::fs::read_to_string(record).unwrap()).unwrap();
        for pid in [format!("-{}", record["pid"]), record["pid"].to_string()] {
            let _ = std::process::Command::new("kill").args(["-KILL", &pid]).status();
        }
        std::fs::write(self.home.join("world"), r#"{"vms": {"v1": {"state": "stopped"}}}"#).unwrap();
    }
}

fn setup(steps: u32, every: u32) -> Setup {
    host_python();
    let dir = tempfile::tempdir().unwrap();
    let base = expmgr::files::canonicalize(dir.path()).unwrap();
    let [repo, workdir, root, home, plugin] = ["repo", "vm", "root", "home", "plugin"].map(|n| base.join(n));
    for d in [&repo, &workdir, &root, &home, &plugin] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(home.join("world"), r#"{"vms": {"v1": {"state": "stopped"}}}"#).unwrap();
    std::fs::write(plugin.join("plugin.toml"), PLUGIN).unwrap();
    std::fs::write(plugin.join("fake_provider.py"), include_str!("data/fake_provider.py")).unwrap();
    std::fs::write(plugin.join("home"), home.display().to_string()).unwrap();
    std::fs::write(repo.join(".gitignore"), "training_logs/\n__pycache__/\n").unwrap();
    std::fs::write(repo.join("expmgr.toml"), MANIFEST).unwrap();
    std::fs::write(repo.join("fake_training.py"), include_str!("data/fake_training.py")).unwrap();
    let probe = repo.join(".gitignore");
    std::fs::write(repo.join("fake.yaml"), format!("steps: {steps}\nevery: {every}\nsleep: 0.1\nprobe: {}\n", probe.display())).unwrap();
    git_init(&repo);
    Setup { _dir: dir, repo, workdir, root, home, plugin }
}

/// A server with the plugin and its host `vm`
async fn server(s: &Setup) -> Harness {
    let root = s.root.clone();
    let h = harness_tuned(&s.repo, None, move |st| {
        st.hosts_local_root = Some(root);
        st.stop_grace = [Duration::from_secs(1), Duration::from_secs(1)];
    })
    .await;
    if h.get("/api/hosts").await.as_array().unwrap().is_empty() {
        Plugin::install(&h.app.settings.state, &s.plugin, false, &h.app.settings.python).unwrap();
        let host = json!({"alias": "vm", "workdir": s.workdir.display().to_string(), "provider": "fake", "provider_fields": {"vm": "v1"}});
        h.send(Method::POST, "/api/hosts", host).await;
    }
    h
}

async fn create(h: &Harness, name: &str, options: Value) {
    let (g, n) = name.split_once('/').unwrap();
    let r = h.send(Method::POST, "/api/experiments", json!({"group": g, "name": n, "options": options})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
}

async fn start(h: &Harness, name: &str) {
    h.send(Method::POST, &format!("/api/experiments/{name}/start?validate=0&on=vm"), json!({})).await;
}

async fn machine(h: &Harness) -> Value {
    h.get("/api/hosts").await[0]["machine"].clone()
}

/// A machine that is off is waited for, without a command on it; started, it trains, and it is not stopped or changed
/// meanwhile; stopped, it is off and not unreachable
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_machine_is_started_used_and_stopped() {
    let s = setup(30, 10);
    let h = server(&s).await;
    create(&h, "g/a", json!({"ckpt_pull": "none"})).await;
    start(&h, "g/a").await;
    let waits = async || h.get("/api/experiments/g/a").await["error"].as_str().is_some_and(|e| e.contains("waiting for the machine vm (fake)"));
    wait_until("waiting for the machine", waits).await;
    assert!(!s.root.join(expmgr::ssh::LOCAL_COMMANDS).exists(), "no command ran on it");
    assert_eq!(s.calls("start"), 0, "nothing starts a machine unasked");

    assert_eq!(h.send(Method::POST, "/api/hosts/vm/start", json!({})).await["started"], true);
    h.wait_status("g/a", &["running"], 120).await;
    let (status, v) = h.call(Method::POST, "/api/hosts/vm/stop", Some(json!({})), true).await;
    assert!(status.is_client_error() && v["error"].as_str().unwrap().contains("g/a"), "{v}");
    let (_, v) = h.call(Method::PATCH, "/api/hosts/vm", Some(json!({"provider_fields": {"vm": "v2"}})), true).await;
    assert!(v["error"].as_str().unwrap().contains("stop it first"), "{v}");
    let e = h.wait_status("g/a", &["finished", "failed", "interrupted"], 60).await;
    assert_eq!(e["status"], "finished", "{e}");
    wait_until("the details shown", async || machine(&h).await["details"]["type"] == "fake-1").await;

    assert_eq!(h.send(Method::POST, "/api/hosts/vm/stop", json!({})).await["stopped"], true);
    assert_eq!((s.state_of("v1").as_str(), machine(&h).await["state"].as_str()), ("stopped", Some("stopped")));
    assert!(h.get("/api/hosts").await[0]["unreachable_since"].is_null());
    assert_eq!(h.send(Method::POST, "/api/hosts/vm/stop", json!({})).await["stopped"], false, "a second stop does nothing");
}

/// A start takes minutes: meanwhile the host is shown as starting, not as off
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_under_way_is_shown() {
    let s = setup(30, 10);
    let h = server(&s).await;
    wait_until("the machine seen", async || machine(&h).await["state"] == "stopped").await;
    std::fs::write(s.home.join("slow"), "").unwrap();
    let app = h.app.clone();
    let started = tokio::spawn(async move { app.host_start("vm").await });
    wait_until("starting", async || machine(&h).await["state"] == "starting").await;
    std::fs::remove_file(s.home.join("slow")).unwrap();
    assert_eq!(started.await.unwrap().unwrap()["started"], true);
    assert_eq!(machine(&h).await["state"], "running");
}

/// A machine taken away is started again under the policy, later if the provider has none free. The run goes on from the
/// checkpoint here, also where the disk has half a file of its name, and a new checkpoint afterwards ends the count of
/// recoveries
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_machine_taken_away_recovers_with_its_disk() {
    let s = setup(150, 10);
    let h = server(&s).await;
    h.send(Method::POST, "/api/hosts/vm/start", json!({})).await;
    create(&h, "g/r", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    start(&h, "g/r").await;
    let e = h.wait_status("g/r", &["running"], 120).await;
    let here = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt");
    wait_until("a checkpoint pulled here", async || here.join("step=10.ckpt").exists()).await;
    std::fs::write(s.home.join("capacity"), "once").unwrap();
    s.take_away("g/r");
    let there = s.workdir.join("experiments/g/r/run/ckpt");
    for entry in std::fs::read_dir(&there).unwrap().flatten() {
        std::fs::write(entry.path(), "half").unwrap();
    }
    let said = async || h.get("/api/experiments/g/r").await["error"].as_str().is_some_and(|x| x.contains("the zone is full"));
    wait_until("no machine free", said).await;
    wait_until("the recovery counted", async || h.get("/api/experiments/g/r").await["options"]["recoveries"] == 1).await;
    h.wait_status("g/r", &["running", "failed"], 120).await;
    let counted_anew = async || h.get("/api/experiments/g/r").await["options"].get("recoveries").is_none();
    wait_until("progress ends the count", counted_anew).await;
    let e = h.wait_status("g/r", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!(e["status"], "finished", "{e}");
    assert_eq!(s.calls("start"), 3, "by hand, without a free machine, and again");
}

/// While the provider answers nonsense nothing is known of the machine: its run is not lost, the host is not off, and the
/// run is found again afterwards
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_not_understood_loses_no_run() {
    let s = setup(200, 100);
    let h = server(&s).await;
    h.send(Method::POST, "/api/hosts/vm/start", json!({})).await;
    create(&h, "g/n", json!({"ckpt_pull": "none"})).await;
    start(&h, "g/n").await;
    h.wait_status("g/n", &["running"], 120).await;
    std::fs::write(s.home.join("garbage"), "").unwrap();
    // A change of the host asks at once
    h.send(Method::PATCH, "/api/hosts/vm", json!({"slots": 1})).await;
    wait_until("the error shown", async || machine(&h).await["error"].as_str().is_some_and(|e| e.contains("no JSON"))).await;
    assert_eq!(machine(&h).await["state"], "unknown");
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(h.get("/api/experiments/g/n").await["status"], "running");
    let (status, v) = h.call(Method::DELETE, "/api/hosts/vm", None, true).await;
    assert!(!status.is_success(), "{v}");
    std::fs::remove_file(s.home.join("garbage")).unwrap();
    let e = h.wait_status("g/n", &["finished", "failed", "interrupted", "queued"], 90).await;
    assert_eq!(e["status"], "finished", "{e}");
}

/// A server that ends while a machine starts: the next one learns from the provider that it starts, and the training that
/// waits for it goes on. Nothing is started twice
#[test]
fn a_start_cut_short_by_a_restart_of_the_server() {
    let s = setup(10, 5);
    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(3).enable_all().build().unwrap();
    std::fs::write(s.home.join("slow"), "").unwrap();
    let rt = runtime();
    let h = rt.block_on(server(&s));
    rt.block_on(async {
        create(&h, "g/s", json!({"ckpt_pull": "none"})).await;
        start(&h, "g/s").await;
        let app = h.app.clone();
        tokio::spawn(async move { app.host_start("vm").await });
        wait_until("the start asked for", async || s.state_of("v1") == "starting").await;
    });
    drop(h);
    rt.shutdown_background();

    let rt = runtime();
    let h = rt.block_on(server(&s));
    rt.block_on(async {
        wait_until("starting, by the provider", async || machine(&h).await["state"] == "starting").await;
        h.send(Method::DELETE, "/api/queue/hold", json!({})).await;
        std::fs::remove_file(s.home.join("slow")).unwrap();
        let e = h.wait_status("g/s", &["finished", "failed", "interrupted"], 120).await;
        assert_eq!((e["status"].as_str(), s.calls("start")), (Some("finished"), 1), "{e}");
    });
    drop(h);
    rt.shutdown_background();
}

/// An idle machine is stopped, but not while a program of somebody else computes on its GPU
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_machine_is_stopped_unless_somebody_uses_it() {
    let s = setup(10, 5);
    let h = server(&s).await;
    // `nvidia-smi` of the "host": beside its python3
    let path = std::env::var_os("PATH").unwrap();
    let bin = std::env::split_paths(&path).next().unwrap();
    let used = s.home.join("gpu-used");
    std::fs::write(&used, "4242, python\n").unwrap();
    script(&bin.join("nvidia-smi"), &format!("#!/bin/sh\ncat '{}'\n", used.display()));
    h.send(Method::PATCH, "/api/hosts/vm", json!({"idle_shutdown_min": 1})).await;
    h.send(Method::POST, "/api/hosts/vm/start", json!({})).await;
    tokio::time::sleep(Duration::from_secs(61)).await;
    let ask = async || h.send(Method::PATCH, "/api/hosts/vm", json!({"slots": 1})).await;
    ask().await;
    wait_until("the note", async || machine(&h).await["note"].as_str().is_some_and(|n| n.contains("python uses its GPU"))).await;
    assert_eq!(s.state_of("v1"), "running");
    std::fs::write(&used, "").unwrap();
    ask().await;
    wait_until("the idle stop", async || s.state_of("v1") == "stopped").await;
}

/// What a host of a plugin has to give, and that no two hosts are one machine
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_fields_of_a_host_are_checked() {
    let s = setup(10, 5);
    let h = server(&s).await;
    let add = async |alias: &str, provider: &str, fields: Value| {
        let body = json!({"alias": alias, "workdir": "/w", "provider": provider, "provider_fields": fields});
        let (status, v) = h.call(Method::POST, "/api/hosts", Some(body), true).await;
        assert_ne!(status, StatusCode::OK, "{v}");
        v["error"].as_str().unwrap().to_string()
    };
    assert!(add("b", "none", json!({})).await.contains("plugin add"));
    assert!(add("b", "fake", json!({})).await.contains("needs vm"));
    assert!(add("b", "fake", json!({"vm": "v2", "zone": "z"})).await.contains("no field zone"));
    assert!(add("b", "fake", json!({"vm": "v1"})).await.contains("same machine"));
    assert_eq!(h.get("/api/hosts").await.as_array().unwrap().len(), 1, "a refused host is not added");
    assert_eq!(h.get("/api/plugins").await[0]["fields"][0]["label"], "VM");
    // The VM of a plain ssh host can be given to a plugin later
    h.send(Method::POST, "/api/hosts", json!({"alias": "plain", "workdir": "/w"})).await;
    let host = h.send(Method::PATCH, "/api/hosts/plain", json!({"provider": "fake", "provider_fields": {"vm": "v9"}})).await;
    assert_eq!((host["kind"].as_str(), host["provider_fields"]["vm"].as_str()), (Some("plugin"), Some("v9")), "{host}");
    // ... and fields that name no machine are put right
    h.send(Method::PATCH, "/api/hosts/plain", json!({"provider_fields": {"vm": "v8"}})).await;
    // A plugin that is gone leaves the host's machine unknown, never a plain ssh host
    std::fs::remove_dir_all(expmgr::plugins::dir(&h.app.settings.state)).unwrap();
    h.send(Method::PATCH, "/api/hosts/vm", json!({"slots": 1})).await;
    wait_until("the missing plugin said", async || {
        let hosts = h.get("/api/hosts").await;
        let vm = hosts.as_array().unwrap().iter().find(|x| x["alias"] == "vm").unwrap()["machine"].clone();
        vm["state"] == "unknown" && vm["error"].as_str().is_some_and(|e| e.contains("no plugin named fake"))
    })
    .await;
}

/// A sign-in that ended needs the user: a recovery does not try again, and says so. The run keeps its checkpoint
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recovery_that_needs_the_user_fails_at_once() {
    let s = setup(300, 10);
    let h = server(&s).await;
    h.send(Method::POST, "/api/hosts/vm/start", json!({})).await;
    create(&h, "g/u", json!({"ckpt_pull": "new", "restart_policy": "restart-from-checkpoint"})).await;
    start(&h, "g/u").await;
    let e = h.wait_status("g/u", &["running"], 120).await;
    let here = PathBuf::from(e["run_dir"].as_str().unwrap()).join("ckpt");
    wait_until("a checkpoint pulled here", async || here.join("step=10.ckpt").exists()).await;
    std::fs::write(s.home.join("signed-out"), "").unwrap();
    s.take_away("g/u");
    let e = h.wait_status("g/u", &["failed", "interrupted", "finished"], 60).await;
    assert!(e["error"].as_str().unwrap().contains("sign in again"), "{e}");
    assert_eq!(s.calls("start"), 2, "by hand, and once to recover");
}

/// A sign-in that ends while a machine starts: `host start` says so at once instead of asking for ten minutes
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_that_cannot_be_followed_says_why() {
    let s = setup(10, 5);
    let h = server(&s).await;
    std::fs::write(s.home.join("slow"), "").unwrap();
    let app = h.app.clone();
    let starts = tokio::spawn(async move { app.host_start("vm").await });
    wait_until("the start asked for", async || s.state_of("v1") == "starting").await;
    std::fs::write(s.home.join("expired"), "").unwrap();
    let said = tokio::time::timeout(Duration::from_secs(30), starts).await.expect("at once").unwrap();
    let said = format!("{:#}", said.unwrap_err());
    assert!(said.contains("the start of vm was asked for") && said.contains("sign in again"), "{said}");
}

/// The user's own commands instead of a program. Their machine runs before its disk is mounted: the training waits for
/// that and the host is not called unreachable
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn own_commands_and_a_disk_mounted_late() {
    let s = setup(10, 5);
    let h = server(&s).await;
    let (own, on, disk) = (s.home.join("own"), s.home.join("on"), s.home.join("disk"));
    std::fs::create_dir(&own).unwrap();
    script(&own.join("power"), "#!/bin/sh\ncase $1 in\non) touch \"$2\";;\noff) rm \"$2\";;\n*) test -e \"$2\" && echo running || echo stopped;;\nesac\n");
    let toml = ["status", "start", "stop"].map(|v| {
        let arg = match v {
            "start" => "on",
            "stop" => "off",
            _ => "ask",
        };
        format!("{v} = [\"{{plugin}}/power\", \"{arg}\", \"{{file}}\"]\n")
    });
    let toml = format!("name = \"own\"\nprotocol = 1\n[commands]\n{}[fields]\nfile = {{ label = \"File\", help = \"its path\" }}\n", toml.concat());
    // First with a mistake, put right while a training waits
    std::fs::write(own.join("plugin.toml"), toml.replace("/power", "/powr")).unwrap();
    Plugin::install(&h.app.settings.state, &own, false, &h.app.settings.python).unwrap();
    let host = json!({"alias": "mine", "workdir": disk.join("w").display().to_string(), "provider": "own", "provider_fields": {"file": on.display().to_string()}});
    h.send(Method::POST, "/api/hosts", host).await;
    create(&h, "g/o", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/o/start?validate=0&on=mine", json!({})).await;
    let said = async |what: &str| h.get("/api/experiments/g/o").await["error"].as_str().is_some_and(|e| e.contains(what));
    wait_until("the mistake said", async || said("powr").await).await;
    std::fs::write(own.join("plugin.toml"), toml).unwrap();
    Plugin::install(&h.app.settings.state, &own, true, &h.app.settings.python).unwrap();
    wait_until("the update taken", async || said("start it with").await).await;
    h.send(Method::POST, "/api/hosts/mine/start", json!({})).await;
    assert!(on.exists());
    wait_until("waiting for ssh", async || {
        h.get("/api/experiments/g/o").await["error"].as_str().is_some_and(|e| e.contains("waiting until mine answers"))
    })
    .await;
    std::fs::create_dir(&disk).unwrap();
    let e = h.wait_status("g/o", &["finished", "failed", "interrupted"], 120).await;
    assert_eq!(e["status"], "finished", "{e}");
    h.send(Method::POST, "/api/hosts/mine/stop", json!({})).await;
    assert!(!on.exists());

    // The next start is waited for as well, though the plugin says nothing that tells it from the first
    std::fs::remove_dir_all(&disk).unwrap();
    h.send(Method::POST, "/api/hosts/mine/start", json!({})).await;
    create(&h, "g/next", json!({"ckpt_pull": "none"})).await;
    h.send(Method::POST, "/api/experiments/g/next/start?validate=0&on=mine", json!({})).await;
    wait_until("waiting for ssh again", async || {
        h.get("/api/experiments/g/next").await["error"].as_str().is_some_and(|e| e.contains("waiting until mine answers"))
    })
    .await;
    std::fs::create_dir(&disk).unwrap();
    assert_eq!(h.wait_status("g/next", &["finished", "failed", "interrupted"], 120).await["status"], "finished");

    // A field left empty is one not given, or two hosts could be one machine
    let empty = json!({"alias": "bare", "workdir": "/w", "provider": "own", "provider_fields": {"file": ""}});
    assert_eq!(h.send(Method::POST, "/api/hosts", empty).await["provider_fields"], json!({}));
}

/// `expmgr plugin`: installed and looked at without the server, also next to one that runs; one in use stays
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_installs_checks_and_removes() {
    let s = setup(10, 5);
    let h = server(&s).await;
    let state = h.app.settings.state.clone();
    let cli = async |args: &[&str]| {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(["plugin", "--state"]).arg(&state).arg("--python").arg(&h.app.settings.python).args(args).current_dir(&s.repo);
        let out = cmd.output().await.unwrap();
        (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    };
    let (ok, said) = cli(&["check", "fake"]).await;
    assert!(ok && said.contains("\"stopped\"") && said.contains("fake-1"), "{said}");
    assert_eq!(s.calls("start"), 0);
    let (ok, said) = cli(&["remove", "fake"]).await;
    assert!(!ok && said.contains("used by vm"), "{said}");
    let folder = s.plugin.display().to_string();
    let (ok, said) = cli(&["add", &folder]).await;
    assert!(!ok && said.contains("plugin update"), "{said}");
    std::fs::write(s.plugin.join("plugin.toml"), format!("version = \"2\"\n{PLUGIN}")).unwrap();
    assert!(cli(&["update", &folder]).await.0);
    let (ok, said) = cli(&["ls"]).await;
    assert!(ok && said.contains("\"2\"") && said.contains("fake_provider.py"), "{said}");
    h.send(Method::DELETE, "/api/hosts/vm", json!({})).await;
    assert!(cli(&["remove", "fake"]).await.0);
    assert_eq!(h.get("/api/plugins").await, json!([]));
}
