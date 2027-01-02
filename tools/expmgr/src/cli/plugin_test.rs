//! `expmgr plugin test`: whether the plugin in a folder keeps to what `plugin-spec/SKILL.md` says, asked of the real
//! provider. For whoever writes one, before it is installed: it needs no server and no repository.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use clap::Args;
use serde_json::Value;

use crate::executor::ssh_host::provided::{GIVES_UP_IN, SETTLES_IN};
use crate::plugins::{Code, Fields, Plugin, State, Status, code_of};

/// The machine that no provider has
const NOWHERE: &str = "expmgr-no-such-machine";
const PAUSE: Duration = Duration::from_secs(3);

#[derive(Args)]
pub struct PluginTest {
    /// The folder with its plugin.toml
    folder: PathBuf,
    /// A value for a field of the plugin, NAME=value (repeat it): together a machine that exists
    #[arg(long = "set", value_name = "NAME=VALUE", value_parser = super::host::env_pair)]
    fields: Vec<(String, String)>,
    /// Also start the machine and stop it again. It has to be stopped now, and may cost money
    #[arg(long)]
    start_stop: bool,
}

/// What was found, printed as it is found
#[derive(Default)]
struct Report {
    failed: usize,
}

impl Report {
    fn ok(&self, said: impl std::fmt::Display) {
        println!("ok    {said}");
    }

    fn note(&self, said: impl std::fmt::Display) {
        println!("note  {said}");
    }

    fn fail(&mut self, said: impl std::fmt::Display) {
        println!("FAIL  {said}");
        self.failed += 1;
    }
}

impl PluginTest {
    /// An error (exit code 1) if a check failed
    pub async fn run(self, python: &Path) -> Result<()> {
        let mut r = Report::default();
        self.check(python, &mut r).await;
        match r.failed {
            0 => Ok(()),
            n => bail!("{n} failed; `expmgr plugin-spec` says what a plugin has to do"),
        }
    }

    async fn check(&self, python: &Path, r: &mut Report) {
        let fields: Fields = self.fields.iter().cloned().collect();
        let read = crate::files::canonicalize(&self.folder).map_err(|e| anyhow::anyhow!("no folder {}: {e}", self.folder.display()));
        let plugin = match read.and_then(|dir| Plugin::read(&dir, python)) {
            Ok(p) => p,
            Err(e) => return r.fail(format!("{e:#}")),
        };
        r.ok(format!("plugin.toml: {}", plugin.name));
        if let Err(e) = plugin.check_fields(&fields) {
            return r.fail(format!("{e:#}"));
        }

        let asked = Instant::now();
        let now = match ask(&plugin, &fields).await {
            Ok(s) => s,
            Err(e) => return r.fail(format!("status: {}", reason(&e))),
        };
        r.ok(format!("status: {} ({:.1} s)", shown(&now), asked.elapsed().as_secs_f64()));
        facts(&now, r);
        strangers(&plugin, &fields, &now, r).await;

        match (self.start_stop, now.state) {
            (false, _) => r.note("start and stop are not tested: --start-stop does it, for real (it may cost money)"),
            (true, State::Stopped) => start_stop(&plugin, &fields, r).await,
            (true, state) => r.fail(format!("start and stop are not tested: the machine is {}, and someone may use it. Stop it first", state.as_str())),
        }
    }
}

async fn ask(plugin: &Plugin, fields: &Fields) -> Result<Status> {
    plugin.status(&[("a".into(), fields.clone())]).await?.swap_remove(0).1
}

/// An error with the code that the server would see
fn reason(err: &anyhow::Error) -> String {
    match code_of(err) {
        Some(code) => format!("{err:#} (code: {})", format!("{code:?}").to_lowercase()),
        None => format!("{err:#}"),
    }
}

fn shown(s: &Status) -> String {
    let address = s.address.as_deref().map(|a| format!(" at {a}")).unwrap_or_default();
    format!("{}{address}", s.state.as_str())
}

/// The optional parts of an answer
fn facts(s: &Status, r: &mut Report) {
    match s.state {
        State::Running if s.address.is_none() => r.note("it gives no address: ssh uses the HostName of ~/.ssh/config, which must not change then"),
        State::Unknown => r.note("its state is unknown: nothing starts or stops it until the plugin knows better"),
        _ => {}
    }
    if let Some(since) = s.since {
        let now = crate::db::now();
        // 2001 to now: milliseconds are far in the future, a duration is far in the past
        if (1e9..now + 300.0).contains(&since) {
            r.ok(format!("since: {:.1} h ago", (now - since).max(0.0) / 3600.0));
        } else {
            r.fail(format!("since {since}: give the time of its start in unix seconds (now: {now:.0})"));
        }
    }
    for (name, value) in &s.details {
        if matches!(value, Value::Array(_) | Value::Object(_)) {
            r.fail(format!("details.{name} is {value}: the Hosts page shows texts and numbers only"));
        }
    }
}

/// Machines that do not exist, asked for beside the real one: each is an error and spoils no other. One required field is
/// wrong at a time: with all of them wrong, a wrong project would hide what the plugin says of a wrong name
async fn strangers(plugin: &Plugin, fields: &Fields, now: &Status, r: &mut Report) {
    let names: Vec<&str> = plugin.fields.iter().filter(|f| f.required).map(|f| f.name.as_str()).collect();
    if names.is_empty() {
        return r.note("no field is required, so a machine that does not exist was not asked for");
    }
    let wrong = names.iter().map(|name| (format!("no-{name}"), Fields::from_iter(fields.clone().into_iter().chain([(name.to_string(), NOWHERE.to_string())]))));
    let asked: Vec<(String, Fields)> = std::iter::once(("a".to_string(), fields.clone())).chain(wrong).collect();
    let mut said = match plugin.status(&asked).await {
        Ok(said) => said.into_iter().map(|(_, said)| said),
        Err(e) => return r.fail(format!("one machine that does not exist ({NOWHERE}) spoils the answer for all: {}. Give the error in its entry of `machines`", reason(&e))),
    };
    let real = said.next();
    let mut unused = vec![];
    for (name, said) in names.iter().zip(said) {
        let what = format!("{name} = {NOWHERE}");
        match said {
            Err(e) if code_of(&e) == Some(Code::Other) => {
                r.ok(format!("{what}: {}", reason(&e)));
                r.note("with the code `config` a training that waits for it would fail at once, and show this to the user");
            }
            Err(e) if code_of(&e).is_none() && plugin.speaks_protocol() => r.fail(format!("{what}: no `error` with a code: {e:#}")),
            // Own commands: any other exit code is an error
            Err(e) => r.ok(format!("{what}: {}", reason(&e))),
            Ok(s) if s.state == State::Unknown => r.ok(format!("{what}: unknown")),
            // Not a name of anything at the provider, or not looked at
            Ok(s) if s.state == State::Running && (now.state, &now.address) == (s.state, &s.address) => unused.push(*name),
            Ok(s) => r.fail(format!("{what} is said to be {}. Give an error for what does not exist, or trainings are given up for lost", s.state.as_str())),
        }
    }
    if unused.len() == names.len() {
        r.fail(format!("a machine that does not exist ({NOWHERE}) is said to be running: no required field says which machine it is"));
    } else if !unused.is_empty() {
        r.note(format!("the answer is the same whatever is given for {}: right only if it does not name the machine", unused.join(", ")));
    }
    match real {
        Some(Ok(s)) if s.state == now.state => r.ok("several machines in one request: each has its own answer"),
        Some(Ok(s)) => r.note(format!("asked again beside other machines it is {}, before {}", s.state.as_str(), now.state.as_str())),
        Some(Err(e)) => r.fail(format!("asked beside a machine that does not exist, the real one has no state: {}", reason(&e))),
        None => r.fail("the real machine has no answer"),
    }
}

async fn start_stop(plugin: &Plugin, fields: &Fields, r: &mut Report) {
    r.note("starting it; if you interrupt this, stop the machine yourself");
    match plugin.start("a", fields).await {
        Ok(()) => {
            if let Some(s) = settles(plugin, fields, State::Running, r).await {
                facts(&s, r);
            }
        }
        Err(e) if code_of(&e) == Some(Code::Capacity) => r.fail(format!("start: {}. The provider has none free: try again later", reason(&e))),
        Err(e) => r.fail(format!("start: {}", reason(&e))),
    }
    // Whatever came of the start: one that failed half-way may have left it running
    match plugin.stop("a", fields).await {
        Ok(()) => {
            if settles(plugin, fields, State::Stopped, r).await.is_some() {
                return;
            }
        }
        Err(e) => {
            r.fail(format!("stop: {}", reason(&e)));
            if matches!(ask(plugin, fields).await, Ok(s) if s.state == State::Stopped) {
                return;
            }
        }
    }
    r.note("THE MACHINE MAY STILL RUN AND COST MONEY: look at the provider and stop it there");
}

/// Ask until it is `to`, as the server does
async fn settles(plugin: &Plugin, fields: &Fields, to: State, r: &mut Report) -> Option<Status> {
    let from = Instant::now();
    loop {
        let said = ask(plugin, fields).await;
        let now = match said {
            Ok(s) if s.state == to => {
                r.ok(format!("{} after {:.0} s", shown(&s), from.elapsed().as_secs_f64()));
                return Some(s);
            }
            Err(e) if code_of(&e).is_some_and(Code::needs_the_user) => {
                r.fail(format!("waiting for {}: {}", to.as_str(), reason(&e)));
                return None;
            }
            // As the server: the start did nothing, or the provider took it back at once (a Spot VM)
            Ok(s) if to == State::Running && s.state == State::Stopped && from.elapsed() > GIVES_UP_IN => {
                r.fail(format!("start: it said `ok`, but the machine is still stopped, or again, after {} s", GIVES_UP_IN.as_secs()));
                return None;
            }
            Ok(s) => s.state.as_str().to_string(),
            Err(e) => reason(&e),
        };
        if from.elapsed() > SETTLES_IN {
            r.fail(format!("not {} after {} min, but: {now}", to.as_str(), SETTLES_IN.as_secs() / 60));
            return None;
        }
        tokio::time::sleep(PAUSE).await;
    }
}
