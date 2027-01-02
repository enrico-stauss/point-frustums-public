//! Plugins: programs of the user that tell expmgr of a provider's machines and switch them on and off. One is a folder
//! with a `plugin.toml`, copied to `<state>/plugins/<name>` by `expmgr plugin add` on the server's machine (never by a
//! request or a repository: it runs with the user's rights and may cost money).
//!
//! It is either a program with a JSON protocol (`command`: the verb as its last argument, a request on stdin, one answer
//! on stdout) or three commands of the user (`[commands]`). It only carries out what it is asked: when a machine starts
//! or stops, and every limit, is decided by the server. An answer that is missing or not understood is an error, never
//! "stopped".

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// What `expmgr plugin-spec` prints: how to write a plugin, all that a coding agent needs for it
pub const SPEC: &str = include_str!("../plugin-spec/SKILL.md");

/// The version of the protocol this server speaks
pub const PROTOCOL: i64 = 1;

/// How long an answer about the state may take
const STATUS_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a start or stop is waited for. It is not ended then: a start cut off could leave a billed machine behind
const CHANGE_TIMEOUT: Duration = Duration::from_secs(600);

/// The values of a host for its plugin's fields
pub type Fields = BTreeMap<String, String>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Disk {
    /// It survives a stop
    #[default]
    Persistent,
    /// A stop wipes it
    Ephemeral,
}

/// How the provider's machines behave; the defaults are the careful ones
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Traits {
    pub disk: Disk,
    /// A shutdown from inside ends the billing, so that the watchdog on the machine helps while the server is offline
    pub guest_shutdown_ends_billing: bool,
}

/// A value that each host of the plugin gives
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// Its key in `[fields]`
    #[serde(default)]
    pub name: String,
    pub label: String,
    #[serde(default)]
    pub required: bool,
    /// What to enter, shown below the field. Required of every plugin (`parse`): whoever adds a host did not write it
    #[serde(default)]
    pub help: String,
}

/// The user's own commands: exit code 0 is success, and `status` prints `<state> [address]`
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Commands {
    status: Vec<String>,
    start: Vec<String>,
    stop: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    name: String,
    #[serde(default)]
    version: String,
    #[serde(rename = "protocol")]
    _protocol: i64,
    #[serde(default)]
    command: Vec<String>,
    commands: Option<Commands>,
    #[serde(default)]
    machine: Traits,
    #[serde(default)]
    fields: toml::Table,
}

#[derive(Clone, Debug, PartialEq)]
enum Program {
    /// Speaks the protocol
    Protocol(Vec<String>),
    Commands(Commands),
}

#[derive(Clone, Debug)]
pub struct Plugin {
    pub name: String,
    pub version: String,
    pub machine: Traits,
    /// In the order of the file
    pub fields: Vec<Field>,
    dir: PathBuf,
    program: Program,
    /// `{python}` of its commands: the server's interpreter
    python: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Running,
    Stopped,
    Starting,
    Stopping,
    Unknown,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Stopped => "stopped",
            Self::Starting => "starting",
            Self::Stopping => "stopping",
            Self::Unknown => "unknown",
        }
    }
}

/// What a provider says of one machine
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Status {
    pub state: State,
    /// Where ssh reaches it now (None: as `~/.ssh/config` says)
    #[serde(default)]
    pub address: Option<String>,
    /// Since when it runs (unix seconds)
    #[serde(default)]
    pub since: Option<f64>,
    /// What the Hosts page shows besides: names and plain values
    #[serde(default)]
    pub details: serde_json::Map<String, Value>,
}

/// Why a plugin did not do it, in the protocol's terms: each has its reaction in the server
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Code {
    /// The provider has no such machine free now: tried again later
    Capacity,
    /// Not signed in, or not allowed
    Auth,
    Quota,
    /// The host's fields name nothing that exists, or nothing that can be started
    Config,
    /// It changes just now
    Busy,
    #[serde(other)]
    Other,
}

impl Code {
    /// Whether another try without a change by the user is pointless
    pub fn needs_the_user(self) -> bool {
        matches!(self, Self::Auth | Self::Quota | Self::Config)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct PluginError {
    pub code: Code,
    pub message: String,
}

impl std::fmt::Display for PluginError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PluginError {}

/// The code of a plugin's refusal somewhere in `err`
pub fn code_of(err: &anyhow::Error) -> Option<Code> {
    err.chain().find_map(|e| e.downcast_ref::<PluginError>()).map(|e| e.code)
}

/// A name of lower-case letters, digits, '-' and '_' (a directory, a value of `--provider`)
fn is_name(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
}

/// What ssh takes as a host name: nothing that could be read as another option or a second word
fn is_address(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && s.bytes().all(|b| b.is_ascii_alphanumeric() || b".:-".contains(&b))
}

/// Where the plugins of a server are
pub fn dir(state: &Path) -> PathBuf {
    state.join("plugins")
}

impl Plugin {
    /// The plugin in the folder `dir`
    pub fn read(dir: &Path, python: &Path) -> Result<Self> {
        let path = dir.join("plugin.toml");
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text, dir, python).with_context(|| path.display().to_string())
    }

    fn parse(text: &str, dir: &Path, python: &Path) -> Result<Self> {
        // The protocol first: a file for another one may have keys that this server does not know
        let table: toml::Table = toml::from_str(text)?;
        match table.get("protocol").and_then(toml::Value::as_integer) {
            Some(PROTOCOL) => {}
            Some(n) if n > PROTOCOL => bail!("it speaks protocol {n}, this expmgr {PROTOCOL}: update expmgr"),
            Some(n) => bail!("it speaks protocol {n}, this expmgr {PROTOCOL}: update the plugin"),
            None => bail!("give the protocol it speaks: `protocol = {PROTOCOL}`"),
        }
        let file: File = toml::from_str(text)?;
        ensure!(is_name(&file.name), "name {:?}: use lower-case letters, digits, '-' and '_'", file.name);
        let program = match (file.command.is_empty(), file.commands) {
            (false, None) => Program::Protocol(file.command),
            (true, Some(c)) => {
                for (verb, argv) in [("status", &c.status), ("start", &c.start), ("stop", &c.stop)] {
                    ensure!(!argv.is_empty(), "commands.{verb} is empty: give the program and its arguments");
                }
                Program::Commands(c)
            }
            _ => bail!("give either `command` (a program that speaks the protocol) or `[commands]` with status, start and stop"),
        };
        let mut fields = vec![];
        for (name, value) in file.fields {
            ensure!(is_name(&name), "field {name:?}: use lower-case letters, digits, '-' and '_'");
            let field: Field = value.try_into().with_context(|| format!("fields.{name}"))?;
            ensure!(!field.help.trim().is_empty(), "fields.{name} has no `help`: say what to enter there, the add dialog of the Hosts page shows it");
            fields.push(Field { name, ..field });
        }
        let plugin = Self { name: file.name, version: file.version, machine: file.machine, fields, dir: dir.into(), program, python: python.into() };
        plugin.argvs(&plugin.fields.iter().map(|f| (f.name.clone(), String::new())).collect())?;
        Ok(plugin)
    }

    /// The installed plugin `name`
    pub fn installed(state: &Path, name: &str, python: &Path) -> Result<Self> {
        ensure!(is_name(name), "no plugin named {name:?}");
        let dir = dir(state).join(name);
        ensure!(dir.is_dir(), "no plugin named {name}; install it on the server's machine with `expmgr plugin add <folder>`");
        Self::read(&dir, python)
    }

    /// The installed plugins by name, each or why it cannot be used
    pub fn all(state: &Path, python: &Path) -> Vec<(String, Result<Self>)> {
        let entries = std::fs::read_dir(dir(state)).into_iter().flatten().flatten();
        let mut names: Vec<String> = entries.filter_map(|e| e.file_name().into_string().ok()).filter(|n| is_name(n)).collect();
        names.sort();
        names.into_iter().map(|n| (n.clone(), Self::installed(state, &n, python))).collect()
    }

    /// Copy the plugin in `source` to the server's own; `replace`: in place of the one it has. The copy is what runs: a
    /// later change of `source` has no effect until the next update
    pub fn install(state: &Path, source: &Path, replace: bool, python: &Path) -> Result<Self> {
        let source = crate::files::canonicalize(source).with_context(|| format!("no folder {}", source.display()))?;
        let name = Self::read(&source, python)?.name;
        let home = dir(state);
        let target = home.join(&name);
        match (target.exists(), replace) {
            (true, false) => bail!("the plugin {name} is installed; replace it with `expmgr plugin update {}`", source.display()),
            (false, true) => bail!("no plugin named {name} is installed; add it with `expmgr plugin add {}`", source.display()),
            _ => {}
        }
        ensure!(!target.starts_with(&source) && !source.starts_with(&home), "{} is the server's own copy: give the plugin's source", source.display());
        std::fs::create_dir_all(&home)?;
        // Beside it first (no plugin's name starts with a dot), then renamed: never half a plugin
        let (new, old) = (home.join(format!(".{name}.new")), home.join(format!(".{name}.old")));
        for left in [&new, &old] {
            if left.exists() {
                std::fs::remove_dir_all(left)?;
            }
        }
        crate::files::copy_tree(&source, &new)?;
        if target.exists() {
            crate::files::rename_retrying(&target, &old)?;
        }
        crate::files::rename_retrying(&new, &target)?;
        let _ = std::fs::remove_dir_all(&old);
        Self::installed(state, &name, python)
    }

    /// Whether `fields` are what the plugin asks for
    pub fn check_fields(&self, fields: &Fields) -> Result<()> {
        let known = || self.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ");
        if let Some(name) = fields.keys().find(|k| !self.fields.iter().any(|f| &f.name == *k)) {
            bail!("the plugin {} has no field {name} (it has: {})", self.name, known());
        }
        if let Some(f) = self.fields.iter().find(|f| f.required && fields.get(&f.name).is_none_or(|v| v.trim().is_empty())) {
            bail!("the plugin {} needs {} ({}): `--set {}=VALUE`", self.name, f.name, f.label, f.name);
        }
        for (name, value) in fields {
            ensure!(!value.starts_with('-') && !value.contains(char::is_control), "{name} {value:?}: no leading '-' and no control characters");
        }
        Ok(())
    }

    /// The command lines for a host's fields: of the protocol's program, or of status, start and stop
    fn argvs(&self, fields: &Fields) -> Result<Vec<Vec<String>>> {
        let mut vars: HashMap<String, String> = self.fields.iter().map(|f| (f.name.clone(), String::new())).collect();
        vars.extend(fields.clone());
        let templates: Vec<&Vec<String>> = match &self.program {
            Program::Protocol(argv) => {
                vars.clear();
                vec![argv]
            }
            Program::Commands(c) => vec![&c.status, &c.start, &c.stop],
        };
        vars.insert("python".into(), self.python.display().to_string());
        vars.insert("plugin".into(), self.dir.display().to_string());
        templates.into_iter().map(|t| crate::jobs::expand_all(t, &vars)).collect()
    }

    /// Whether it is a program with the JSON protocol, not commands of the user
    pub fn speaks_protocol(&self) -> bool {
        matches!(self.program, Program::Protocol(_))
    }

    /// What it runs, for the user who installs it
    pub fn describe(&self) -> Value {
        let runs = match &self.program {
            Program::Protocol(argv) => json!({"command": argv}),
            Program::Commands(c) => json!({"status": c.status, "start": c.start, "stop": c.stop}),
        };
        json!({"name": self.name, "version": self.version, "runs": runs, "machine": self.machine, "fields": self.fields, "dir": self.dir})
    }

    /// The state of each machine (by its host's alias), asked in one call where the plugin speaks the protocol. An
    /// error for all of them if it gave no answer that is understood
    pub async fn status(&self, machines: &[(String, Fields)]) -> Result<Vec<(String, Result<Status>)>> {
        let mut said = vec![];
        match &self.program {
            Program::Protocol(_) => {
                let list: Vec<Value> = machines.iter().map(|(id, fields)| json!({"id": id, "fields": fields})).collect();
                let answer = self.ask("status", json!({"protocol": PROTOCOL, "machines": list}), STATUS_TIMEOUT).await?;
                for (id, _) in machines {
                    said.push((id.clone(), parse_status(&answer["machines"][id]).with_context(|| format!("the plugin {} on {id}", self.name))));
                }
            }
            Program::Commands(_) => {
                for (id, fields) in machines {
                    let status = async { parse_line(&self.run(self.argvs(fields)?.swap_remove(0), None, STATUS_TIMEOUT).await?) };
                    said.push((id.clone(), status.await.with_context(|| format!("the plugin {} on {id}", self.name))));
                }
            }
        }
        Ok(said)
    }

    /// Ask for a start; it may still be starting when this returns
    pub async fn start(&self, id: &str, fields: &Fields) -> Result<()> {
        self.change("start", id, fields).await
    }

    /// Ask for a stop; it may still be stopping when this returns
    pub async fn stop(&self, id: &str, fields: &Fields) -> Result<()> {
        self.change("stop", id, fields).await
    }

    /// In a task of its own, which goes on if the caller gives up or the time is over
    async fn change(&self, verb: &'static str, id: &str, fields: &Fields) -> Result<()> {
        let (plugin, id, fields) = (self.clone(), id.to_string(), fields.clone());
        let change = tokio::spawn(async move {
            let forever = Duration::from_secs(24 * 3600);
            match &plugin.program {
                Program::Protocol(_) => {
                    let request = json!({"protocol": PROTOCOL, "machine": {"id": id, "fields": fields}});
                    let answer = plugin.ask(verb, request, forever).await?;
                    ensure!(answer["ok"] == true, "{verb}: neither `ok` nor an error in its answer");
                }
                Program::Commands(_) => {
                    plugin.run(plugin.argvs(&fields)?.swap_remove(if verb == "start" { 1 } else { 2 }), None, forever).await?;
                }
            }
            Ok(())
        });
        let done = tokio::time::timeout(CHANGE_TIMEOUT, change).await;
        let done = done.with_context(|| format!("the {verb} did not end within {} min; it goes on", CHANGE_TIMEOUT.as_secs() / 60))?;
        done?.with_context(|| format!("the plugin {}", self.name))
    }

    /// One call of the protocol: the answer, or the error it gives
    async fn ask(&self, verb: &str, request: Value, timeout: Duration) -> Result<Value> {
        let mut argv = self.argvs(&Fields::new())?.swap_remove(0);
        argv.push(verb.into());
        let said = self.run(argv, Some(request.to_string()), timeout).await?;
        let answer: Value = serde_json::from_str(said.trim()).with_context(|| format!("{verb}: no JSON in its answer: {:?}", crate::procs::tail(said.trim(), 200)))?;
        refused(&answer)?;
        Ok(answer)
    }

    /// Run a command to its end: its stdout. Exit codes other than 0 are an error, unless it says why in JSON
    async fn run(&self, argv: Vec<String>, stdin: Option<String>, timeout: Duration) -> Result<String> {
        use tokio::io::AsyncWriteExt;
        let program = argv.first().context("an empty command")?;
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(&argv[1..]).current_dir(&self.dir).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() });
        let mut child = cmd.spawn().with_context(|| format!("start {program}"))?;
        let pipe = child.stdin.take();
        let request = async {
            if let (Some(mut pipe), Some(text)) = (pipe, stdin) {
                // One that does not read its request has still an exit code and an answer
                let _ = pipe.write_all(text.as_bytes()).await;
            }
        };
        // Both at once and under one limit: a request larger than the pipe waits for a plugin that reads it
        let ends = async { tokio::join!(request, child.wait_with_output()).1 };
        let out = tokio::time::timeout(timeout, ends).await;
        let out = out.with_context(|| format!("{program} did not answer within {} s", timeout.as_secs()))??;
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr));
        if !stderr.trim().is_empty() {
            tracing::debug!("plugin {}: {}", self.name, crate::procs::tail(stderr.trim(), 2000));
        }
        if !out.status.success() {
            if let Ok(answer) = serde_json::from_str::<Value>(stdout.trim()) {
                refused(&answer)?;
            }
            let said = format!("{stdout}{stderr}");
            bail!("{program} failed ({}): {}", out.status, crate::procs::tail(said.trim(), 400));
        }
        Ok(stdout)
    }
}

/// The error an answer holds
fn refused(answer: &Value) -> Result<()> {
    match answer.get("error") {
        Some(e) => Err(serde_json::from_value::<PluginError>(e.clone()).with_context(|| format!("an error not understood: {e}"))?.into()),
        None => Ok(()),
    }
}

fn parse_status(answer: &Value) -> Result<Status> {
    ensure!(!answer.is_null(), "no answer for it");
    refused(answer)?;
    let status: Status = serde_json::from_value(answer.clone()).with_context(|| format!("its state is not understood: {answer}"))?;
    checked(status)
}

/// `<state> [address]` of the user's own `status` command
fn parse_line(said: &str) -> Result<Status> {
    let words: Vec<&str> = said.split_whitespace().collect();
    let [state, address @ ..] = words.as_slice() else { bail!("status printed nothing: print `<state> [address]`") };
    ensure!(address.len() <= 1, "status printed {:?}: print `<state> [address]`", crate::procs::tail(said.trim(), 200));
    let state = serde_json::from_value(json!(state)).with_context(|| format!("state {state:?}: one of running, stopped, starting, stopping, unknown"))?;
    checked(Status { state, address: address.first().map(|a| a.to_string()), since: None, details: Default::default() })
}

fn checked(status: Status) -> Result<Status> {
    if let Some(a) = status.address.as_deref() {
        ensure!(is_address(a), "address {a:?}: give a host name or an IP address");
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "name = \"p\"\nprotocol = 1\ncommand = [\"{python}\", \"{plugin}/p.py\"]\n[fields]\nzone = { label = \"Zone\", required = true, help = \"as in the list\" }\napp = { label = \"App\", help = \"its name\" }\n";

    fn parse(text: &str) -> Result<Plugin> {
        Plugin::parse(text, Path::new("/p"), Path::new("/py"))
    }

    fn why<T>(r: Result<T>) -> String {
        format!("{:#}", r.err().expect("an error"))
    }

    #[test]
    fn a_plugin_file() {
        let p = parse(GOOD).unwrap();
        assert_eq!(p.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["zone", "app"], "the file's order");
        assert_eq!(p.argvs(&Fields::new()).unwrap(), [["/py", "/p/p.py"]]);
        let careful = Traits { disk: Disk::Persistent, guest_shutdown_ends_billing: false };
        assert_eq!(p.machine, careful);
        assert!(why(parse(&GOOD.replace("protocol = 1", "protocol = 2\nnew = 1"))).contains("update expmgr"));
        assert!(why(parse(&GOOD.replace("protocol = 1", ""))).contains("protocol = 1"));
        assert!(why(parse(&GOOD.replace("\"p\"", "\"../p\""))).contains("lower-case"));
        assert!(why(parse(&GOOD.replace("{plugin}", "{plugni}"))).contains("plugni"));
        assert!(why(parse(&format!("typo = 1\n{GOOD}"))).contains("typo"));
        assert!(why(parse("name = \"p\"\nprotocol = 1\n")).contains("either"));
        for without in [GOOD.replace(", help = \"its name\"", ""), GOOD.replace("its name", " ")] {
            assert!(why(parse(&without)).contains("fields.app has no `help`"), "{without}");
        }
    }

    #[test]
    fn own_commands_take_the_fields_as_single_arguments() {
        let p = parse("name = \"p\"\nprotocol = 1\n[commands]\nstatus = [\"s\", \"{vm}\"]\nstart = [\"a\"]\nstop = [\"o\"]\n[fields]\nvm = { label = \"VM\", help = \"its name\" }\n").unwrap();
        let fields = Fields::from([("vm".to_string(), "a b; rm".to_string())]);
        assert_eq!(p.argvs(&fields).unwrap()[0], ["s", "a b; rm"]);
    }

    #[test]
    fn fields_are_checked() {
        let p = parse(GOOD).unwrap();
        let with = |k: &str, v: &str| Fields::from([("zone".to_string(), "z".to_string()), (k.to_string(), v.to_string())]);
        p.check_fields(&with("app", "x")).unwrap();
        assert!(why(p.check_fields(&with("zone", " "))).contains("needs zone"));
        assert!(why(p.check_fields(&with("other", "x"))).contains("no field other"));
        assert!(why(p.check_fields(&with("app", "--project=x"))).contains("leading"));
    }

    #[test]
    fn only_an_understood_answer_is_a_state() {
        assert_eq!(parse_line("running 10.0.0.1\n").unwrap().address.as_deref(), Some("10.0.0.1"));
        assert_eq!(parse_line("stopped").unwrap().state, State::Stopped);
        for bad in ["", "off", "running a b", "running -oProxyCommand=x", "TERMINATED"] {
            assert!(parse_line(bad).is_err(), "{bad:?}");
        }
        assert_eq!(parse_status(&json!({"state": "stopping", "later": 1})).unwrap().state, State::Stopping);
        for bad in [json!(null), json!({}), json!({"state": "gone"}), json!({"state": "running", "address": "a b"})] {
            assert!(parse_status(&bad).is_err(), "{bad}");
        }
        let err = parse_status(&json!({"error": {"code": "config", "message": "no such VM"}})).unwrap_err();
        assert_eq!(code_of(&err), Some(Code::Config));
        assert_eq!(code_of(&parse_status(&json!({"error": {"code": "new", "message": "m"}})).unwrap_err()), Some(Code::Other));
    }

    /// A plugin that never reads a request larger than the pipe is given up in time, like one that never answers
    #[cfg(unix)]
    #[tokio::test]
    async fn a_request_that_is_not_read_ends_with_the_timeout() {
        let mut p = parse(GOOD).unwrap();
        p.dir = std::env::temp_dir();
        let run = p.run(vec!["sleep".into(), "30".into()], Some("x".repeat(1 << 20)), Duration::from_millis(300));
        let said = tokio::time::timeout(Duration::from_secs(10), run).await.expect("its own limit");
        assert!(why(said).contains("did not answer"));
    }

    #[test]
    fn installing_copies_the_plugin() {
        let d = tempfile::tempdir().unwrap();
        let (source, state) = (d.path().join("source"), d.path().join("state"));
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("plugin.toml"), GOOD).unwrap();
        let install = |replace| Plugin::install(&state, &source, replace, Path::new("/py"));
        assert!(why(install(true)).contains("plugin add"));
        install(false).unwrap();
        assert!(why(install(false)).contains("plugin update"));
        std::fs::write(source.join("plugin.toml"), format!("version = \"2\"\n{GOOD}")).unwrap();
        let version = || Plugin::installed(&state, "p", Path::new("/py")).unwrap().version;
        assert_eq!(version(), "", "a change of the source has no effect yet");
        install(true).unwrap();
        assert_eq!(version(), "2");
        assert_eq!(Plugin::all(&state, Path::new("/py")).len(), 1);
        assert!(why(Plugin::installed(&state, "../p", Path::new("/py"))).contains("no plugin"));
    }

    /// A coding agent has only this page: its example is the tested one, and it has the words and numbers of the code
    #[test]
    fn the_spec_says_what_the_code_does() {
        let [spec, toml, program] =
            [SPEC, include_str!("../plugin-spec/cloud/plugin.toml"), include_str!("../plugin-spec/cloud/cloud.py")].map(|text| text.replace("\r\n", "\n"));
        for (language, file) in [("toml", &toml), ("python", &program)] {
            assert!(spec.contains(&format!("\n```{language}\n{file}```\n")), "plugin-spec/SKILL.md shows another {language} file than plugin-spec/cloud has");
        }
        let front: BTreeMap<String, String> = serde_yaml::from_str(spec.split("---\n").nth(1).unwrap()).unwrap();
        assert!(front.keys().eq(["description", "name"]));
        for block in spec.split("```toml\n").skip(1) {
            parse(block.split("```").next().unwrap()).unwrap();
        }

        // Every key and word that serde knows: it lists them in its errors
        let listed = |err: String| -> Vec<String> { err.split_once("expected").unwrap_or_else(|| panic!("serde words its errors another way now, adapt `listed`: {err}")).1.split('`').skip(1).step_by(2).map(String::from).collect() };
        let keys = |text: &str| listed(toml::from_str::<File>(text).err().unwrap().to_string());
        let mut words = keys("x = 1");
        words.extend(keys("name = \"p\"\nprotocol = 1\n[machine]\nx = 1"));
        words.extend(listed(toml::from_str::<Field>("x = 1").unwrap_err().to_string()).into_iter().filter(|k| k != "name"));
        words.extend(listed(serde_json::from_value::<State>(json!("x")).unwrap_err().to_string()));
        words.extend(listed(serde_json::from_value::<Disk>(json!("x")).unwrap_err().to_string()));
        assert!(words.len() > 15, "{words:?}");
        for word in words {
            assert!(spec.contains(&word), "plugin-spec/SKILL.md does not name {word}");
        }
        for code in spec.split("| `code` of an error |").nth(1).unwrap().split("\n\n").next().unwrap().lines().skip(2) {
            let (names, reaction) = (code.split('|').nth(1).unwrap(), code.rsplit('|').nth(1).unwrap());
            for name in names.split('`').skip(1).step_by(2) {
                let code: Code = serde_json::from_value(json!(name)).unwrap();
                assert_eq!(code == Code::Other, name == "other", "{name}");
                assert_eq!(code.needs_the_user(), reaction.contains("fails at once"), "{name}");
            }
        }
        let flat = spec.split_whitespace().collect::<Vec<_>>().join(" ");
        for fact in [
            format!("all within {} s", STATUS_TIMEOUT.as_secs()),
            format!("for up to {} min", crate::executor::ssh_host::provided::SETTLES_IN.as_secs() / 60),
            format!("still `stopped` {} s after", crate::executor::ssh_host::provided::GIVES_UP_IN.as_secs()),
            format!("tries {} times", crate::app::recovery::START_ATTEMPTS),
            format!("{{\"protocol\": {PROTOCOL}, "),
        ] {
            assert!(flat.contains(&fact), "plugin-spec/SKILL.md does not say: {fact}");
        }
    }
}
