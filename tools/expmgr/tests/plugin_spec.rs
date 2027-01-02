//! What whoever writes a plugin has: the page that `expmgr plugin-spec` prints, and `expmgr plugin test`, here with the
//! page's own example against a fake `cloudctl` and with plugins that break its rules. Without a repository or a server.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The provider: one VM, `trainer-1`; its state is in the file `vm`, what was asked of it in `calls`
const CLOUDCTL: &str = r#"#!/bin/sh
home=$(dirname "$0")
echo "$1 $2" >> "$home/calls"
[ "$2" = trainer-1 ] || { echo "VM $2 not found" >&2; exit 1; }
[ ! -e "$home/refuse-$1" ] || { cat "$home/refuse-$1" >&2; exit 1; }
case $1 in
  start) echo BOOTING > "$home/vm" ;;
  stop) echo HALTING > "$home/vm" ;;
  describe)
    now=$(cat "$home/vm")
    echo "{\"status\": \"$now\", \"type\": \"n1\", \"gpu\": \"T4\", \"public_ip\": \"203.0.113.7\", \"started_ms\": $(date +%s)000}"
    case $now in BOOTING) echo RUNNING > "$home/vm" ;; HALTING) echo OFF > "$home/vm" ;; esac ;;
esac
"#;

struct World {
    dir: tempfile::TempDir,
}

impl World {
    fn new(state: &str) -> Self {
        let world = Self { dir: tempfile::tempdir().unwrap() };
        world.write("cloudctl", CLOUDCTL);
        std::fs::set_permissions(world.path("cloudctl"), std::fs::Permissions::from_mode(0o755)).unwrap();
        world.write("vm", state);
        world
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.path(name), text).unwrap();
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name)).unwrap_or_default()
    }

    /// The page's example with `from` replaced by `to` in its program
    fn example(&self, from: &str, to: &str) -> PathBuf {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("plugin-spec/cloud");
        let folder = self.path("cloud");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::copy(source.join("plugin.toml"), folder.join("plugin.toml")).unwrap();
        let program = std::fs::read_to_string(source.join("cloud.py")).unwrap();
        assert!(program.contains(from), "{from}");
        std::fs::write(folder.join("cloud.py"), program.replace(from, to)).unwrap();
        folder
    }

    /// Whether `expmgr plugin test` is content, and what it printed
    fn test(&self, folder: &Path, args: &[&str]) -> (bool, String) {
        let path = format!("{}:{}", self.dir.path().display(), std::env::var("PATH").unwrap());
        let mut cmd = expmgr(self.dir.path());
        // Without --python, as someone with only the binary: `python3`
        cmd.args(["plugin", "test"]).arg(folder).args(args).env("PATH", path);
        let out = cmd.output().unwrap();
        (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }
}

/// The binary where there is no repository, no server and no login
fn expmgr(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_expmgr"));
    cmd.current_dir(dir).env("EXPMGR_URL", "http://127.0.0.1:1").env("EXPMGR_CONFIG_DIR", dir).env_remove("EXPMGR_REPO").env_remove("EXPMGR_TOKEN");
    cmd
}

const VM: [&str; 2] = ["--set", "vm=trainer-1"];

#[test]
fn the_page_is_printed_anywhere_and_the_help_names_it() {
    let dir = tempfile::tempdir().unwrap();
    let said = |args: &[&str]| {
        let out = expmgr(dir.path()).args(args).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(said(&["plugin-spec"]), expmgr::plugins::SPEC);
    for page in ["view-spec", "plugin-spec"] {
        assert!(said(&["--help"]).split("For coding agents").nth(1).unwrap().contains(page), "{page}");
    }
    assert!(said(&["plugin", "--help"]).contains("expmgr plugin-spec"));
}

#[test]
fn the_example_of_the_page_passes_and_starts_nothing_unasked() {
    let world = World::new("RUNNING");
    let (ok, said) = world.test(&world.example("", ""), &VM);
    assert!(ok, "{said}");
    for line in ["ok    status: running at 203.0.113.7", "ok    since: 0.0 h ago", "(code: config)", "each has its own answer", "start and stop are not tested"] {
        assert!(said.contains(line), "{line}\n{said}");
    }
    assert!(!world.read("calls").contains("start") && !world.read("calls").contains("stop"));
}

#[test]
fn a_start_and_a_stop_are_waited_for() {
    let world = World::new("OFF");
    let (ok, said) = world.test(&world.example("", ""), &[&VM[..], &["--start-stop"]].concat());
    assert!(ok, "{said}");
    assert!(said.contains("ok    running at 203.0.113.7 after") && said.contains("ok    stopped after"), "{said}");
    assert_eq!(world.read("vm").trim(), "OFF");
}

/// Someone may use it
#[test]
fn a_machine_that_runs_is_not_stopped() {
    let world = World::new("RUNNING");
    let (ok, said) = world.test(&world.example("", ""), &[&VM[..], &["--start-stop"]].concat());
    assert!(!ok && said.contains("the machine is running"), "{said}");
    assert!(!world.read("calls").contains("stop"));
}

/// A start that failed half-way may have left a machine that costs money
#[test]
fn a_failed_start_is_followed_by_a_stop() {
    let world = World::new("OFF");
    world.write("refuse-start", "no capacity in eu-1");
    let (ok, said) = world.test(&world.example("", ""), &[&VM[..], &["--start-stop"]].concat());
    assert!(!ok && said.contains("no capacity in eu-1 (code: capacity)"), "{said}");
    assert!(world.read("calls").contains("stop trainer-1"));
    assert!(!said.contains("MAY STILL RUN"), "{said}");

    world.write("refuse-stop", "internal error");
    std::fs::remove_file(world.path("refuse-start")).unwrap();
    let (ok, said) = world.test(&world.path("cloud"), &[&VM[..], &["--start-stop"]].concat());
    assert!(!ok && said.contains("MAY STILL RUN"), "{said}");
}

/// The page's trap: a list with a filter has no machine for a wrong name, and an error for a wrong region. Each required
/// field is wrong by itself, so the one does not hide the other
#[test]
fn a_wrong_name_is_asked_for_in_a_region_that_exists() {
    let world = World::new("OFF");
    let folder = world.example("vm = json.loads(cloudctl(\"describe\", fields))\n", "if fields[\"region\"] != \"eu-1\":\n        raise Failure(\"config\", \"no such region\")\n    if fields[\"vm\"] != \"trainer-1\":\n        return {\"state\": \"stopped\"}\n    vm = json.loads(cloudctl(\"describe\", fields))\n");
    let toml = std::fs::read_to_string(folder.join("plugin.toml")).unwrap();
    std::fs::write(folder.join("plugin.toml"), toml.replace("label = \"Region\",", "label = \"Region\", required = true,")).unwrap();
    let (ok, said) = world.test(&folder, &[&VM[..], &["--set", "region=eu-1"]].concat());
    assert!(!ok && said.contains("FAIL  vm = expmgr-no-such-machine is said to be stopped"), "{said}");
    assert!(said.contains("ok    region = expmgr-no-such-machine") && said.contains("no such region"), "{said}");
}

/// As the server does, not after 10 min
#[test]
fn a_start_that_does_nothing_is_given_up_soon() {
    let world = World::new("OFF");
    let folder = world.example("cloudctl(verb, fields)\n", "pass\n");
    let (ok, said) = world.test(&folder, &[&VM[..], &["--start-stop"]].concat());
    assert!(!ok && said.contains("still stopped"), "{said}");
}

#[test]
fn what_breaks_a_rule_of_the_page_fails() {
    let world = World::new("RUNNING");
    for (from, to, why) in [
        // The expensive one: a machine that is not found taken for one that is off
        ("return {\"error\": {\"code\": e.code, \"message\": str(e)}}", "return {\"state\": \"stopped\"}", "is said to be stopped"),
        // It names no machine at all
        ("vm = json.loads(cloudctl(\"describe\", fields))", "vm = json.loads(cloudctl(\"describe\", {\"vm\": \"trainer-1\"}))", "no required field says which machine"),
        ("return {\"error\": {\"code\": e.code, \"message\": str(e)}}", "raise", "spoils the answer for all"),
        ("vm[\"started_ms\"] / 1000", "vm[\"started_ms\"]", "unix seconds"),
        ("\"gpu\": vm[\"gpu\"]", "\"gpu\": [vm[\"gpu\"]]", "details.gpu"),
        ("\"RUNNING\": \"running\"", "\"RUNNING\": \"up\"", "its state is not understood"),
        ("print(json.dumps(answer))", "print('asking ...', json.dumps(answer))", "no JSON"),
        ("dict(said)", "dict(list(said)[:1])", "no answer for it"),
    ] {
        let (ok, said) = world.test(&world.example(from, to), &VM);
        assert!(!ok && said.contains("FAIL") && said.contains(why), "{to}: {said}");
    }
    let folder = world.example("", "");
    for (args, why) in [(vec![], "needs vm"), (vec!["--set", "vn=trainer-1"], "no field vn"), (vec!["--set", "vm=gone"], "not found (code: config)")] {
        let (ok, said) = world.test(&folder, &args);
        assert!(!ok && said.contains(why), "{args:?}: {said}");
    }
    let (ok, said) = world.test(&world.path("nowhere"), &VM);
    assert!(!ok && said.contains("no folder"), "{said}");
}

/// The page's other form, as it stands there
#[test]
fn own_commands_pass_too() {
    let world = World::new("RUNNING");
    let toml = expmgr::plugins::SPEC.split("```toml\n").nth(1).unwrap().split("```").next().unwrap();
    let folder = world.path("power");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("plugin.toml"), toml.replace("\"{plugin}/status.sh\"", "\"sh\", \"{plugin}/status.sh\"")).unwrap();
    std::fs::write(folder.join("status.sh"), "[ \"$1\" = trainer-1 ] || { echo \"no $1\" >&2; exit 1; }\necho running 203.0.113.7\n").unwrap();
    let (ok, said) = world.test(&folder, &VM);
    assert!(ok, "{said}");
    assert!(said.contains("status: running at 203.0.113.7") && said.contains("ok    vm = expmgr-no-such-machine: "), "{said}");
}
