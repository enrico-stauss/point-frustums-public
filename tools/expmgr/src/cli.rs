//! Client subcommands: thin wrappers around the HTTP API that print JSON (or plain text for config/log/diff).

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use serde_json::{Value, json};

mod group_delete;
mod host;
pub mod init;
pub mod login;
mod plugin;
mod plugin_test;
mod submit;
pub use host::HostCommand;
pub use plugin::PluginCommand;
pub use plugin_test::PluginTest;

#[derive(Subcommand)]
pub enum ClientCommand {
    /// Paired devices and the CLI key (id, label, last use)
    Devices,
    /// End the session of a paired device
    Revoke { id: String },
    /// List experiments (name, status, progress, key metrics)
    Ls {
        /// Include archived experiments
        #[arg(long)]
        all: bool,
        /// Full JSON instead of the table
        #[arg(long)]
        json: bool,
    },
    /// Show one experiment (JSON)
    Show { name: String },
    /// Create an experiment `<group>/<name>`: a worktree and branch exp/<group>/<name>, and its complete config
    New {
        /// `<group>/<name>`, or `<name>` with --group or a parent (whose group it joins)
        name: String,
        #[arg(long)]
        group: Option<String>,
        /// Fork this experiment (code and config)
        #[arg(long)]
        from: Option<String>,
        /// Branch/commit of the server's repository to start from (default: the parent's, else main)
        #[arg(long)]
        base: Option<String>,
        /// Start from this branch, tag or full commit id of the repository's git remote: the server fetches it
        #[arg(long, value_name = "REF", conflicts_with = "base")]
        fetch: Option<String>,
        /// Start from the working tree of the clone you are in, uncommitted changes included: they are sent to the server;
        /// nothing changes in the clone
        #[arg(long, conflicts_with_all = ["base", "fetch"])]
        here: bool,
        /// With --here: what to do with files that git neither tracks nor ignores (without it they are refused)
        #[arg(long, requires = "here")]
        untracked: Option<submit::Untracked>,
        /// Overlay config files (relative to the repository; of the code given by --here or --fetch) resolved onto the base
        /// config (train.base_config)
        #[arg(long = "config")]
        configs: Vec<String>,
        #[arg(long, default_value = "")]
        description: String,
        /// Launcher options KEY=VALUE (EXPMGR_VAL_SAMPLES=0,500 EXPMGR_TRAIN_PC_EVERY=2000 EXPMGR_MAX_POINTS=60000)
        #[arg(long = "option")]
        options: Vec<String>,
        /// Wait until the creation has finished
        #[arg(long)]
        wait: bool,
    },
    /// Print the config (the complete file)
    Config { name: String },
    /// Replace the config with the content of a file ('-' for stdin)
    SetConfig {
        name: String,
        file: String,
        #[command(flatten)]
        force: Force,
    },
    /// Validate the config (waits for the result)
    Validate { name: String },
    /// Start: validate the config and append the experiment to the queue
    Start {
        name: String,
        /// Queue without validating
        #[arg(long)]
        no_validate: bool,
        /// Wait for the validation
        #[arg(long)]
        wait: bool,
        /// Start even while a training outside of expmgr is running (e.g. a small CPU debug run)
        #[arg(long)]
        ignore_external: bool,
        /// Run it on this host (an alias of `expmgr host ls`), `local`, or `any-remote` (the first free host that is
        /// enabled and answers); kept for later starts
        #[arg(long)]
        on: Option<String>,
    },
    /// Change where a draft or queued experiment runs: a host's alias, `local` or `any-remote` (a queued one keeps its
    /// place in the queue)
    Place { name: String, on: String },
    /// Move the base of a draft or queued experiment (or of all in --group) onto a newer commit, keeping its uncommitted
    /// changes and its config; reports conflicts, the default config values that changed and the validation
    Rebase {
        name: Option<String>,
        /// Rebase every draft and queued experiment of this group
        #[arg(long, conflicts_with = "name")]
        group: Option<String>,
        /// The branch/commit to rebase onto
        #[arg(long, default_value = "main")]
        onto: String,
        #[command(flatten)]
        force: Force,
    },
    /// Stop a running experiment (the adapter's stop signal, SIGINT by default), or take a queued one back to draft
    Stop {
        name: String,
        #[command(flatten)]
        force: Force,
    },
    /// Continue an interrupted, failed or stopped training from its newest checkpoint (first in the queue)
    Resume {
        name: String,
        /// Resume here (`local`) from the newest checkpoint pulled from its host, e.g. when the host is gone
        #[arg(long)]
        on: Option<String>,
        #[command(flatten)]
        force: Force,
    },
    /// Copy a run's checkpoints (last, best, all or a path of `checkpoints`) and TensorBoard files from its host into
    /// its local run directory, in the background
    Pull {
        name: String,
        #[arg(long)]
        ckpt: Option<String>,
        #[arg(long)]
        tb: bool,
    },
    /// Start an interrupted, failed or stopped training over: its run is kept aside, the experiment is a draft again
    Restart {
        name: String,
        #[command(flatten)]
        force: Force,
    },
    /// Show the queue, or set its order (all queued experiments, in the new order)
    Queue { order: Vec<String> },
    /// Hold the queue: nothing new starts (the running training goes on)
    Hold,
    /// Continue the queue after a hold; with --resume the interrupted trainings of the hold are resumed first
    Continue {
        #[arg(long)]
        resume: bool,
    },
    /// Scalar tags with their last values
    Tags { name: String },
    /// Scalar series (JSON: tag -> [[step, wall_time, value], ...])
    Scalars {
        name: String,
        /// Comma separated tags
        #[arg(long)]
        tags: String,
        #[arg(long, default_value_t = 500)]
        max_points: usize,
    },
    /// The tail of the console log, or of the log of the preparation before it
    Log {
        name: String,
        /// The preparation (the extension's build, the host's setup): why no training started
        #[arg(long)]
        build: bool,
        #[arg(long, default_value_t = 20000)]
        bytes: u64,
    },
    /// Code changes against the base and config changes against the parent
    Diff { name: String },
    /// Render point clouds from a checkpoint (path relative to the run directory, see `checkpoints`)
    Render {
        name: String,
        #[arg(long)]
        ckpt: String,
        /// Dataset indices, the dataset's sample tokens or `random` (comma separated); default: a random sample
        #[arg(long, default_value = "")]
        indices: String,
        #[arg(long, default_value = "val")]
        split: String,
        /// The worktree on the server to run with, for this job only (default: the experiment's own; an imported run: the
        /// one chosen before or named by the queue scripts)
        #[arg(long)]
        code: Option<String>,
    },
    /// List the checkpoints of a run
    Checkpoints { name: String },
    /// Set description, options, archived flag or owner
    Edit {
        name: String,
        #[arg(long)]
        description: Option<String>,
        /// Set an option KEY=VALUE, or remove it with KEY= (not while it runs); the others are kept
        #[arg(long = "option")]
        options: Vec<String>,
        #[arg(long)]
        archive: bool,
        #[arg(long)]
        unarchive: bool,
        /// Hand it over to this user ("": to nobody, so that it is everybody's)
        #[arg(long, value_name = "USER")]
        owner: Option<String>,
        #[command(flatten)]
        force: Force,
    },
    /// Delete an experiment that is not running: its worktree (with uncommitted changes!), optionally its run
    /// directory; the branch is kept
    Delete {
        name: String,
        #[arg(long)]
        with_run: bool,
        #[arg(long)]
        yes: bool,
        #[command(flatten)]
        force: Force,
    },
    /// Import the legacy TensorBoard runs (all, or the given ones)
    Import { runs: Vec<String> },
    /// Recent jobs (creation, validation, rendering, import)
    Jobs {
        #[arg(long)]
        experiment: Option<String>,
    },
    /// The jobs of the project (`[[jobs]]` in expmgr.toml) with their parameters
    JobKinds,
    /// Check a job without running it (its parameters, and the project's check if it has one)
    JobCheck {
        kind: String,
        #[command(flatten)]
        target: JobTarget,
    },
    /// Queue a job of the project (it starts when its slot is free)
    JobRun {
        kind: String,
        #[command(flatten)]
        target: JobTarget,
        /// Wait until it has ended
        #[arg(long)]
        wait: bool,
    },
    /// Cancel a job: a waiting one never starts, a running one is stopped
    JobCancel {
        id: i64,
        #[command(flatten)]
        force: Force,
    },
    /// The tail of a job's log (also while it runs)
    JobLog {
        id: i64,
        #[arg(long, default_value_t = 20000)]
        tail: u64,
    },
    /// The datasets (their descriptors: coverage per copy and split), or one with its snapshots
    Datasets {
        /// `<family>/<version>`
        id: Option<String>,
    },
    /// Run the project's describe command ([datasets].describe) to refresh the descriptors
    DatasetsRefresh {
        /// Also the slow statistics (with [datasets].describe_full)
        #[arg(long)]
        full: bool,
        /// Wait until it has ended
        #[arg(long)]
        wait: bool,
    },
    /// Print events as they happen, one JSON line each: status changes of experiments (`experiment.finished`,
    /// `experiment.failed`, ...) and jobs (`job.failed`, ...), `queue.held`, `queue.released`. Kinds are names or
    /// patterns (`experiment.*`, `*.failed`). Rides out server restarts
    Watch {
        /// Comma separated kinds to print (default: those of --until, else all)
        #[arg(long)]
        kinds: Option<String>,
        /// Exit after the first event of these kinds (comma separated), printing it
        #[arg(long)]
        until: Option<String>,
        /// Only the events of this experiment
        #[arg(long)]
        experiment: Option<String>,
        /// Start after this event id (the `id` of a printed event) instead of now, to catch up after a gap
        #[arg(long)]
        after: Option<i64>,
        /// Give up after this many seconds without a matching --until event (exit code 3)
        #[arg(long)]
        timeout: Option<u64>,
    },
    /// Remote machines, by their alias in ~/.ssh/config: add, change, list, check, remove
    Host {
        #[command(subcommand)]
        command: HostCommand,
    },
    /// Scheduler and machine state, and the project (expmgr.toml)
    System,
    /// Read expmgr.toml again ([project] paths need a restart of the server)
    Reload,
    /// Groups with their baselines
    Groups,
    /// Create an (empty) group
    GroupNew {
        name: String,
        #[arg(long, default_value = "")]
        description: String,
    },
    /// Delete a group. One with experiments (archived ones included) is only listed, with a code; `--yes CODE` then
    /// deletes exactly what was listed, one experiment after the other, and the group
    GroupDelete {
        name: String,
        /// Also the run directories (logs, checkpoints, metrics)
        #[arg(long)]
        with_run: bool,
        /// The code of the listing
        #[arg(long, value_name = "CODE")]
        yes: Option<String>,
        /// Wait until it has ended
        #[arg(long, requires = "yes")]
        wait: bool,
        #[command(flatten)]
        force: Force,
    },
    /// Disk use per experiment (worktree, run, checkpoints)
    Storage,
    /// Show a legacy run removed from expmgr again
    Restore { run: String },
    /// Object ledgers: of an experiment, or of all experiments
    Ledgers { name: Option<String> },
    /// Build an object ledger of a checkpoint (path relative to the run directory, see `checkpoints`)
    Ledger {
        name: String,
        #[arg(long)]
        ckpt: String,
        #[arg(long, default_value = "val")]
        split: String,
        #[arg(long, default_value_t = 600)]
        frames: u32,
        /// Without the per-object probes
        #[arg(long)]
        no_probes: bool,
        /// The worktree on the server to run with, for this job only (default: as for `render`)
        #[arg(long)]
        code: Option<String>,
        /// Wait until it has been built
        #[arg(long)]
        wait: bool,
    },
    /// Delete the point clouds of a tag of an experiment's run
    PointcloudsDelete {
        name: String,
        #[arg(long)]
        tag: String,
        #[command(flatten)]
        force: Force,
    },
    /// Delete the artifacts of a media type of an experiment's run
    ArtifactsDelete {
        name: String,
        #[arg(long)]
        media_type: String,
        #[command(flatten)]
        force: Force,
    },
    /// Set (or with --clear unset) the baseline of the experiment's group
    Baseline {
        id: String,
        #[arg(long)]
        clear: bool,
    },
    /// The config values that differ from another experiment (default: the group's baseline)
    ConfigDiff {
        id: String,
        #[arg(long)]
        against: Option<String>,
    },
}

#[derive(clap::Args)]
pub struct Force {
    /// Also if it belongs to another user of the server (on one with admins: only they can)
    #[arg(long)]
    force: bool,
}

impl Force {
    /// The path of a request, with `force=1` if it is forced
    fn on(&self, path: &str) -> String {
        let more = if path.contains('?') { '&' } else { '?' };
        if self.force { format!("{path}{more}force=1") } else { path.into() }
    }
}

#[derive(clap::Args)]
pub struct JobTarget {
    /// The experiment (scopes experiment and checkpoint)
    #[arg(long)]
    experiment: Option<String>,
    /// The checkpoint, relative to the run directory (scope checkpoint)
    #[arg(long)]
    ckpt: Option<String>,
    /// A parameter NAME=VALUE (a multi: comma separated)
    #[arg(long = "param")]
    params: Vec<String>,
}

impl JobTarget {
    fn body(&self, kind: &str) -> Result<Value> {
        let mut params = serde_json::Map::new();
        for p in &self.params {
            let (k, v) = p.split_once('=').with_context(|| format!("--param {p}: NAME=VALUE"))?;
            params.insert(k.to_string(), json!(v));
        }
        Ok(json!({"kind": kind, "experiment": self.experiment, "ckpt": self.ckpt, "params": params}))
    }
}

pub struct Client {
    base: String,
    token: String,
    agent: ureq::Agent,
    /// How long `--wait` waits for a job (None: until it ends)
    wait_timeout: Option<std::time::Duration>,
}

impl Client {
    pub fn new(base: &str, token: &str) -> Self {
        let config = ureq::Agent::config_builder().http_status_as_error(false).build();
        Self { base: base.trim_end_matches('/').to_string(), token: token.to_string(), agent: config.into(), wait_timeout: None }
    }

    pub fn with_wait_timeout(mut self, seconds: Option<u64>) -> Self {
        self.wait_timeout = seconds.map(std::time::Duration::from_secs);
        self
    }

    fn handle(&self, response: Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<String> {
        let mut response = response.with_context(|| format!("request to {} failed (is `expmgr serve` running?)", self.base))?;
        let status = response.status();
        let text = response.body_mut().read_to_string()?;
        if !status.is_success() {
            let msg = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v.get("error").and_then(Value::as_str).map(String::from))
                .unwrap_or(text);
            if status == 401 {
                if let Some(how) = login::refused(&self.base) {
                    bail!("{status}: {how}");
                }
            }
            bail!("{status}: {msg}");
        }
        Ok(text)
    }

    pub fn get_text(&self, path: &str) -> Result<String> {
        let r = self.agent.get(&format!("{}{path}", self.base)).header("Authorization", &format!("Bearer {}", self.token)).call();
        self.handle(r)
    }

    pub fn get(&self, path: &str) -> Result<Value> {
        Ok(serde_json::from_str(&self.get_text(path)?)?)
    }

    pub fn send(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        let url = format!("{}{path}", self.base);
        let auth = format!("Bearer {}", self.token);
        let body = body.unwrap_or(json!({})).to_string();
        let r = match method {
            "POST" => self.agent.post(&url).header("Authorization", &auth).content_type("application/json").send(body.as_bytes()),
            "PUT" => self.agent.put(&url).header("Authorization", &auth).content_type("application/json").send(body.as_bytes()),
            "PATCH" => self.agent.patch(&url).header("Authorization", &auth).content_type("application/json").send(body.as_bytes()),
            "DELETE" => self.agent.delete(&url).header("Authorization", &auth).call(),
            _ => bail!("method {method}"),
        };
        Ok(serde_json::from_str(&self.handle(r)?)?)
    }

    pub fn put_text(&self, path: &str, text: &str) -> Result<Value> {
        let r = self
            .agent
            .put(&format!("{}{path}", self.base))
            .header("Authorization", &format!("Bearer {}", self.token))
            .content_type("text/plain")
            .send(text.as_bytes());
        Ok(serde_json::from_str(&self.handle(r)?)?)
    }

    /// Poll a job until it ends, or until the wait timeout; rides out a server restart (connection errors for up
    /// to two minutes; the job itself is adopted or failed by the new server)
    pub fn wait_job(&self, id: i64) -> Result<Value> {
        let start = std::time::Instant::now();
        let mut unreachable_since = None;
        loop {
            match self.get(&format!("/api/jobs/{id}")) {
                Ok(job) if job["status"] != "running" => return Ok(job),
                Ok(_) => unreachable_since = None,
                Err(e) if e.downcast_ref::<ureq::Error>().is_some() => {
                    let since = *unreachable_since.get_or_insert_with(std::time::Instant::now);
                    if since.elapsed() > std::time::Duration::from_secs(120) {
                        return Err(e.context(format!("job {id}: the server stayed unreachable for 2 minutes; `expmgr jobs` shows it once the server is back")));
                    }
                }
                Err(e) => return Err(e),
            }
            if let Some(t) = self.wait_timeout.filter(|t| start.elapsed() > *t) {
                bail!("job {id} is still running after {} s (it goes on; `expmgr job-log {id}` shows it, `expmgr job-cancel {id}` stops it)", t.as_secs());
            }
            std::thread::sleep(std::time::Duration::from_millis(700));
        }
    }
}

/// `expmgr watch`: long-poll the event feed and print each matching event as one JSON line; exit after the first
/// --until event, or with code 3 after the timeout. A server restart is ridden out for up to ten minutes (the events
/// are in the DB, so none is lost: the cursor goes on where it was)
fn watch(c: &Client, kinds: Option<&str>, until: Option<&str>, experiment: Option<&str>, after: Option<i64>, timeout: Option<u64>) -> Result<()> {
    use std::io::Write;
    use std::time::{Duration, Instant};
    let until: Vec<&str> = until.unwrap_or("").split(',').map(str::trim).filter(|k| !k.is_empty()).collect();
    let mut query = String::new();
    if let Some(k) = kinds {
        query += &format!("&kinds={}", enc(k));
    }
    if let Some(e) = experiment {
        query += &format!("&experiment={}", enc(e));
    }
    let start = Instant::now();
    let mut cursor = after;
    let mut unreachable_since: Option<Instant> = None;
    loop {
        let after_q = cursor.map(|a| format!("&after={a}")).unwrap_or_default();
        let left = timeout.map_or(50.0, |t| (t as f64 - start.elapsed().as_secs_f64()).clamp(0.0, 50.0));
        match c.get(&format!("/api/events?wait={left:.1}{after_q}{query}")) {
            Ok(v) => {
                unreachable_since = None;
                for e in v["events"].as_array().into_iter().flatten() {
                    println!("{e}");
                    let kind = e["kind"].as_str().unwrap_or("");
                    if until.iter().any(|u| crate::db::kind_matches(u, kind)) {
                        return Ok(());
                    }
                }
                std::io::stdout().flush()?;
                cursor = v["last"].as_i64().or(cursor);
            }
            Err(e) if e.downcast_ref::<ureq::Error>().is_some() => {
                let since = *unreachable_since.get_or_insert_with(Instant::now);
                if since.elapsed() > Duration::from_secs(600) {
                    return Err(e.context("the server stayed unreachable for 10 minutes; `expmgr watch --after <last id>` catches up"));
                }
                std::thread::sleep(Duration::from_secs(2));
            }
            Err(e) => return Err(e),
        }
        if let Some(t) = timeout.filter(|t| start.elapsed() > Duration::from_secs(*t)) {
            eprintln!("no matching event within {t} s");
            std::process::exit(3);
        }
    }
}

/// An experiment id `<group>/<name>` as a URL path (each part encoded)
fn id_path(id: &str) -> String {
    id.split('/').map(enc).collect::<Vec<_>>().join("/")
}

fn log_path(name: &str, build: bool, bytes: u64) -> String {
    let file = if build { "build" } else { "run" };
    format!("/api/experiments/{}/log?file={file}&bytes={bytes}", id_path(name))
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn print(v: &Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}

/// A table's column with the user in `key` of its rows: its head (None) or a row's cell, "" if no row names one
fn user_column(rows: &[Value], key: &'static str, head: &'static str) -> impl Fn(Option<&Value>) -> String {
    let width = rows.iter().filter_map(|r| r[key].as_str()).map(|u| u.len().max(head.len())).max();
    move |row| width.map(|w| format!("{:<w$} ", row.map_or(head, |r| r[key].as_str().unwrap_or("-")))).unwrap_or_default()
}

fn fmt_eta(eta: Option<f64>) -> String {
    let Some(eta) = eta else { return "-".into() };
    let left = eta - crate::db::now();
    if left <= 0.0 {
        return "now".into();
    }
    let (h, m) = ((left / 3600.0) as i64, ((left % 3600.0) / 60.0) as i64);
    format!("{h}h{m:02}m")
}

impl ClientCommand {
    pub fn run(self, c: &Client) -> Result<()> {
        match self {
            ClientCommand::Devices => {
                let v = c.get("/api/sessions")?;
                let sessions = v["sessions"].as_array().map_or(&[][..], Vec::as_slice);
                match (v["user"].as_str(), v["admin"] == true) {
                    (Some(me), admin) => println!("you are {me}{}\n", if admin { " (admin)" } else { "" }),
                    (None, true) => println!("you are an admin: this is the server's own CLI key\n"),
                    (None, false) => {}
                }
                let user = user_column(sessions, "user", "USER");
                println!("{:<14} {:<34} {}{:<17} {}", "ID", "DEVICE", user(None), "LAST USED", "FROM");
                for d in sessions {
                    let ago = crate::db::now() - d["last_seen"].as_f64().unwrap_or(0.0);
                    let ago = if ago < 3600.0 { format!("{:.0} min ago", ago / 60.0) } else if ago < 86400.0 { format!("{:.0} h ago", ago / 3600.0) } else { format!("{:.0} d ago", ago / 86400.0) };
                    println!("{:<14} {:<34} {}{:<17} {}", d["id"].as_str().unwrap_or(""), d["label"].as_str().unwrap_or(""), user(Some(d)), ago, d["last_ip"].as_str().unwrap_or("this machine"));
                }
            }
            ClientCommand::Revoke { id } => print(&c.send("DELETE", &format!("/api/sessions/{}", enc(&id)), None)?),
            ClientCommand::Ls { all, json } => {
                let list = c.get(&format!("/api/experiments{}", if all { "?archived=1" } else { "" }))?;
                if json {
                    print(&list);
                    return Ok(());
                }
                // The key metrics of the project (the manifest's [[summary]]), one column each
                let system = c.get("/api/system")?;
                let defs: Vec<(String, String, usize, usize)> = system["project"]["summary"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|d| {
                        let key = d["key"].as_str()?.to_string();
                        let label = d["label"].as_str().unwrap_or(&key).to_string();
                        let digits = d["digits"].as_u64().unwrap_or(4) as usize;
                        // The column fits the label and a value 0.<digits>
                        let width = label.chars().count().max(digits + 3);
                        Some((key, label, digits, width))
                    })
                    .collect();
                let rows = list.as_array().map_or(&[][..], Vec::as_slice);
                let owner = user_column(rows, "owner", "OWNER");
                let mut head = format!("{:<28} {}{:<10} {:<11} {:>6} {:>8}", "NAME", owner(None), "KIND", "STATUS", "DONE", "ETA");
                for (_, label, _, width) in &defs {
                    head += &format!(" {label:>width$}");
                }
                head += "  BEHIND";
                println!("{head}");
                for e in rows {
                    let p = &e["progress"];
                    let pct = p["fraction"].as_f64().map_or("-".into(), |f| format!("{:.0}%", f * 100.0));
                    let status = if e["kind"] == "imported" { p["phase"].as_str().unwrap_or("imported") } else { e["status"].as_str().unwrap_or("") };
                    let behind = match e["behind"]["commits"].as_u64() {
                        Some(n) if n > 0 => format!("{n} ({})", e["behind"]["ref"].as_str().unwrap_or("")),
                        _ => String::new(),
                    };
                    let mut line = format!(
                        "{:<28} {}{:<10} {:<11} {:>6} {:>8}",
                        e["name"].as_str().unwrap_or(""),
                        owner(Some(e)),
                        e["kind"].as_str().unwrap_or(""),
                        status,
                        pct,
                        fmt_eta(p["eta"].as_f64())
                    );
                    for (key, _, digits, width) in &defs {
                        let v = e["summary"][key]["last"].as_f64().map_or("-".into(), |v| format!("{v:.digits$}"));
                        line += &format!(" {v:>width$}");
                    }
                    println!("{line}  {behind}");
                }
            }
            ClientCommand::Show { name } => print(&c.get(&format!("/api/experiments/{}", id_path(&name)))?),
            ClientCommand::New { name, group, from, base, fetch, here, untracked, configs, description, options, wait } => {
                let (group, name) = match name.split_once('/') {
                    Some((g, n)) => (Some(g.to_string()), n.to_string()),
                    None => (group, name),
                };
                let opts = parse_options(&options)?;
                let body = json!({"name": name, "group": group, "parent": from, "base_ref": fetch.as_ref().or(base.as_ref()),
                                  "fetch": fetch.is_some(), "config_files": configs, "description": description, "options": opts});
                let r = if here { submit::submit(c, &body, untracked)? } else { c.send("POST", "/api/experiments", Some(body))? };
                if fetch.is_some() && r["commit"].is_null() {
                    bail!("this server is too old for --fetch: it started from its own branch of that name; delete the experiment");
                }
                if wait {
                    let job = c.wait_job(r["job"].as_i64().context("no job")?)?;
                    print(&job);
                    if job["status"] != "done" {
                        bail!("creation failed");
                    }
                } else {
                    print(&r);
                }
            }
            ClientCommand::Config { name } => print!("{}", c.get_text(&format!("/api/experiments/{}/config", id_path(&name)))?),
            ClientCommand::SetConfig { name, file, force } => {
                let text = if file == "-" {
                    std::io::read_to_string(std::io::stdin())?
                } else {
                    std::fs::read_to_string(&file)?
                };
                print(&c.put_text(&force.on(&format!("/api/experiments/{}/config", id_path(&name))), &text)?);
            }
            ClientCommand::Validate { name } => {
                let r = c.send("POST", &format!("/api/experiments/{}/validate", id_path(&name)), None)?;
                let job = c.wait_job(r["job"].as_i64().context("no job")?)?;
                println!("{}", job["log"].as_str().unwrap_or(""));
                if job["status"] != "done" {
                    bail!("invalid config");
                }
            }
            ClientCommand::Start { name, no_validate, wait, ignore_external, on } => {
                let mut q: Vec<String> = vec![];
                if no_validate {
                    q.push("validate=0".into());
                }
                if ignore_external {
                    q.push("ignore_external=1".into());
                }
                if let Some(on) = on {
                    q.push(format!("on={}", enc(&on)));
                }
                let q = if q.is_empty() { String::new() } else { format!("?{}", q.join("&")) };
                let r = c.send("POST", &format!("/api/experiments/{}/start{q}", id_path(&name)), None)?;
                if let (true, Some(id)) = (wait, r["job"].as_i64()) {
                    let job = c.wait_job(id)?;
                    if job["status"] != "done" {
                        println!("{}", job["log"].as_str().unwrap_or(""));
                        bail!("not started: the config is invalid");
                    }
                    if job["result"]["valid"].is_null() {
                        println!("{}", job["log"].as_str().unwrap_or(""));
                    }
                    println!("queued");
                } else {
                    print(&r);
                }
            }
            ClientCommand::Rebase { name, group, onto, force } => {
                let path = match (&name, &group) {
                    (_, Some(g)) => format!("/api/groups/{}/rebase", enc(g)),
                    (Some(n), None) => format!("/api/experiments/{}/rebase", id_path(n)),
                    (None, None) => bail!("give an experiment or --group"),
                };
                let r = c.send("POST", &force.on(&path), Some(json!({"onto": onto})))?;
                let job = c.wait_job(r["job"].as_i64().context("no job")?)?;
                print!("{}", job["log"].as_str().unwrap_or(""));
                if job["status"] != "done" {
                    bail!("rebase failed or incomplete (see above)");
                }
            }
            ClientCommand::Place { name, on } => {
                print(&c.send("POST", &format!("/api/experiments/{}/place", id_path(&name)), Some(json!({"on": on})))?)
            }
            ClientCommand::Stop { name, force } => {
                print(&c.send("POST", &force.on(&format!("/api/experiments/{}/stop", id_path(&name))), None)?)
            }
            ClientCommand::Resume { name, on, force } => {
                let on = on.map(|o| format!("?on={}", enc(&o))).unwrap_or_default();
                print(&c.send("POST", &force.on(&format!("/api/experiments/{}/resume{on}", id_path(&name))), None)?)
            }
            ClientCommand::Pull { name, ckpt, tb } => {
                print(&c.send("POST", &format!("/api/experiments/{}/pull", id_path(&name)), Some(json!({"ckpt": ckpt, "tb": tb})))?)
            }
            ClientCommand::Restart { name, force } => {
                print(&c.send("POST", &force.on(&format!("/api/experiments/{}/restart", id_path(&name))), None)?)
            }
            ClientCommand::Queue { order } => {
                if order.is_empty() {
                    let system = c.get("/api/system")?;
                    let owners = system["queue_owners"].as_object().filter(|o| !o.is_empty());
                    let owned = |id: &Value| json!({"name": id, "owner": owners.and_then(|o| o.get(id.as_str()?))});
                    let queue = system["queue"].as_array().map_or(&[][..], Vec::as_slice);
                    // Names alone, as long as no user has one queued
                    print(&json!(queue.iter().map(|id| if owners.is_some() { owned(id) } else { id.clone() }).collect::<Vec<_>>()));
                } else {
                    print(&c.send("PUT", "/api/queue", Some(json!({"order": order})))?);
                }
            }
            ClientCommand::Tags { name } => print(&c.get(&format!("/api/experiments/{}/tags", id_path(&name)))?),
            ClientCommand::Scalars { name, tags, max_points } => print(&c.get(&format!(
                "/api/experiments/{}/scalars?tags={}&max_points={max_points}",
                id_path(&name),
                enc(&tags)
            ))?),
            ClientCommand::Log { name, build, bytes } => {
                let r = c.get(&log_path(&name, build, bytes))?;
                println!("{}", r["text"].as_str().unwrap_or(""));
            }
            ClientCommand::Diff { name } => {
                let r = c.get(&format!("/api/experiments/{}/diff", id_path(&name)))?;
                if let Some(code) = r["code"].as_str() {
                    println!("### code (against {})\n{code}", r["base_commit"].as_str().unwrap_or("?"));
                }
                if let Some(config) = r["config"].as_str() {
                    println!("### config (against the parent)\n{config}");
                }
            }
            ClientCommand::Render { name, ckpt, indices, split, code } => {
                let r = c.send(
                    "POST",
                    &format!("/api/experiments/{}/render", id_path(&name)),
                    Some(json!({"ckpt": ckpt, "indices": indices, "split": split, "code": code})),
                )?;
                print(&c.wait_job(r["job"].as_i64().context("no job")?)?);
            }
            ClientCommand::Checkpoints { name } => print(&c.get(&format!("/api/experiments/{}/checkpoints", id_path(&name)))?),
            ClientCommand::Edit { name, description, options, archive, unarchive, owner, force } => {
                let mut body = serde_json::Map::new();
                if let Some(d) = description {
                    body.insert("description".into(), json!(d));
                }
                if !options.is_empty() {
                    let mut opts = parse_options(&options)?;
                    // An empty value removes the option (null in the PATCH)
                    opts.values_mut().filter(|v| *v == "").for_each(|v| *v = Value::Null);
                    body.insert("options".into(), Value::Object(opts));
                }
                if archive || unarchive {
                    body.insert("archived".into(), json!(archive));
                }
                if let Some(owner) = owner {
                    body.insert("owner".into(), json!(owner));
                }
                let handed = body.contains_key("owner");
                let r = c.send("PATCH", &force.on(&format!("/api/experiments/{}", id_path(&name))), Some(Value::Object(body)))?;
                if handed && r.get("owner").is_none() {
                    bail!("this server is too old for --owner: it knows no owners");
                }
                print(&r);
            }
            ClientCommand::Delete { name, with_run, yes, force } => {
                if !yes {
                    bail!("deleting removes the worktree (and with --with-run the run directory); pass --yes");
                }
                let q = if with_run { "?run=1" } else { "" };
                print(&c.send("DELETE", &force.on(&format!("/api/experiments/{}{q}", id_path(&name))), None)?);
            }
            ClientCommand::Import { runs } => {
                let body = if runs.is_empty() { json!({}) } else { json!({"runs": runs}) };
                print(&c.send("POST", "/api/import", Some(body))?);
            }
            ClientCommand::Jobs { experiment } => {
                let q = experiment.map(|e| format!("?experiment={}", enc(&e))).unwrap_or_default();
                print(&c.get(&format!("/api/jobs{q}"))?);
            }
            ClientCommand::JobKinds => print(&c.get("/api/job-kinds")?),
            ClientCommand::JobCheck { kind, target } => {
                print(&c.send("POST", &format!("/api/job-kinds/{}/check", enc(&kind)), Some(target.body(&kind)?))?)
            }
            ClientCommand::JobRun { kind, target, wait } => {
                let r = c.send("POST", "/api/jobs", Some(target.body(&kind)?))?;
                let id = r["job"].as_i64().context("no job")?;
                if wait { print(&c.wait_job(id)?) } else { print(&r) }
            }
            ClientCommand::JobCancel { id, force } => print(&c.send("POST", &force.on(&format!("/api/jobs/{id}/cancel")), None)?),
            ClientCommand::Hold => print(&c.send("POST", "/api/queue/hold", None)?),
            ClientCommand::Continue { resume } => {
                print(&c.send("DELETE", &format!("/api/queue/hold{}", if resume { "?resume=1" } else { "" }), None)?)
            }
            ClientCommand::GroupNew { name, description } => {
                print(&c.send("POST", "/api/groups", Some(json!({"name": name, "description": description})))?)
            }
            ClientCommand::GroupDelete { name, with_run, yes, wait, force } => {
                group_delete::run(c, &name, with_run, yes.as_deref(), wait, &force)?
            }
            ClientCommand::Storage => print(&c.get("/api/storage")?),
            ClientCommand::Restore { run } => print(&c.send("DELETE", &format!("/api/ignored-runs/{}", enc(&run)), None)?),
            ClientCommand::Ledgers { name } => match name {
                Some(name) => print(&c.get(&format!("/api/experiments/{}/ledgers", id_path(&name)))?),
                None => print(&c.get("/api/ledgers")?),
            },
            ClientCommand::Ledger { name, ckpt, split, frames, no_probes, code, wait } => {
                let body = json!({"ckpt": ckpt, "split": split, "frames": frames, "probes": !no_probes, "code": code});
                let r = c.send("POST", &format!("/api/experiments/{}/ledgers", id_path(&name)), Some(body))?;
                let id = r["job"].as_i64().context("no job")?;
                if wait { print(&c.wait_job(id)?) } else { print(&r) }
            }
            ClientCommand::ArtifactsDelete { name, media_type, force } => {
                let path = format!("/api/experiments/{}/artifacts?media_type={}", id_path(&name), enc(&media_type));
                print(&c.send("DELETE", &force.on(&path), None)?)
            }
            ClientCommand::PointcloudsDelete { name, tag, force } => {
                let path = format!("/api/experiments/{}/pointclouds?tag={}", id_path(&name), enc(&tag));
                print(&c.send("DELETE", &force.on(&path), None)?)
            }
            ClientCommand::JobLog { id, tail } => {
                print!("{}", c.get(&format!("/api/jobs/{id}/log?tail={tail}"))?["text"].as_str().unwrap_or(""))
            }
            ClientCommand::Datasets { id } => match id {
                Some(id) => print(&c.get(&format!("/api/datasets/{}", id_path(&id)))?),
                None => print(&c.get("/api/datasets")?),
            },
            ClientCommand::DatasetsRefresh { full, wait } => {
                let r = c.send("POST", &format!("/api/datasets/refresh{}", if full { "?full=1" } else { "" }), None)?;
                let id = r["job"].as_i64().context("no job")?;
                if wait { print(&c.wait_job(id)?) } else { print(&r) }
            }
            ClientCommand::Watch { kinds, until, experiment, after, timeout } => {
                watch(c, kinds.or(until.clone()).as_deref(), until.as_deref(), experiment.as_deref(), after, timeout)?
            }
            ClientCommand::Host { command } => command.run(c)?,
            ClientCommand::System => print(&c.get("/api/system")?),
            ClientCommand::Reload => print(&c.send("POST", "/api/reload", None)?),
            ClientCommand::Groups => print(&c.get("/api/groups")?),
            ClientCommand::Baseline { id, clear } => {
                let group = id.split_once('/').context("ids are <group>/<name>")?.0;
                let baseline = if clear { String::new() } else { id.clone() };
                print(&c.send("PATCH", &format!("/api/groups/{}", enc(group)), Some(json!({"baseline": baseline})))?);
            }
            ClientCommand::ConfigDiff { id, against } => {
                let against = match against {
                    Some(a) => a,
                    None => {
                        let group = id.split_once('/').context("ids are <group>/<name>")?.0;
                        let groups = c.get("/api/groups")?;
                        groups
                            .as_array()
                            .into_iter()
                            .flatten()
                            .find(|g| g["name"] == group)
                            .and_then(|g| g["baseline"].as_str().map(String::from))
                            .context("the group has no baseline; pass --against")?
                    }
                };
                let r = c.send("POST", "/api/config-tree", Some(json!({"id": id, "against": against})))?;
                println!("{} differences against {against}", r["tree"]["n"]);
                fn leaves(n: &Value) {
                    if n["n"].as_u64().unwrap_or(0) == 0 {
                        return;
                    }
                    match n["c"].as_array() {
                        Some(children) if !children.is_empty() => children.iter().for_each(leaves),
                        _ => println!("{} {}: {} -> {}", n["s"].as_str().unwrap_or(""), n["p"].as_str().unwrap_or(""), n["o"], n["v"]),
                    }
                }
                leaves(&r["tree"]);
            }
        }
        Ok(())
    }
}

/// The `--option KEY=VALUE` arguments as a JSON object
fn parse_options(options: &[String]) -> Result<serde_json::Map<String, Value>> {
    let pair = |o: &String| {
        let pair = o.split_once('=').filter(|(k, _)| !k.is_empty());
        let (k, v) = pair.with_context(|| format!("{o}: options are KEY=VALUE"))?;
        Ok((k.to_string(), Value::String(v.to_string())))
    };
    options.iter().map(pair).collect()
}

#[cfg(test)]
mod tests {
    use clap::{FromArgMatches, Subcommand};

    #[test]
    fn log_asks_for_the_training_or_its_preparation() {
        for (args, query) in [
            (vec!["log", "g/a b"], "file=run&bytes=20000"),
            (vec!["log", "g/a b", "--build"], "file=build&bytes=20000"),
            (vec!["log", "--build", "--bytes", "5", "g/a b"], "file=build&bytes=5"),
        ] {
            let cmd = super::ClientCommand::augment_subcommands(clap::Command::new("expmgr").no_binary_name(true));
            let parsed = super::ClientCommand::from_arg_matches(&cmd.try_get_matches_from(args).unwrap()).unwrap();
            let super::ClientCommand::Log { name, build, bytes } = parsed else { panic!("another command") };
            assert_eq!(super::log_path(&name, build, bytes), format!("/api/experiments/g/a%20b/log?{query}"));
        }
    }

    #[test]
    fn options_are_pairs() {
        let of = |o: &[&str]| super::parse_options(&o.iter().map(|o| o.to_string()).collect::<Vec<_>>());
        assert_eq!(serde_json::Value::Object(of(&["a=1", "b=x=y", "c="]).unwrap()), serde_json::json!({"a": "1", "b": "x=y", "c": ""}));
        for wrong in ["a", "=1", "="] {
            assert!(of(&[wrong]).unwrap_err().to_string().contains("KEY=VALUE"), "{wrong}");
        }
    }

    /// Every action of the web UI has a CLI command (agents work through the CLI and the API, A7). A new UI action
    /// adds its command here and in `ClientCommand`
    #[test]
    fn every_ui_action_has_a_command() {
        let ui_actions = [
            "new", "new --fetch", "start", "stop", "resume", "restart", "rebase", "delete", "edit", "config", "set-config", "validate",
            "queue", "hold", "continue", "job-run", "job-check", "job-cancel", "job-log", "render", "ledger", "ledgers",
            // What the UI asks to force when it is somebody else's, and the hand-over
            "stop --force", "resume --force", "restart --force", "rebase --force", "delete --force", "set-config --force",
            "edit --force", "group-delete --force", "job-cancel --force", "pointclouds-delete --force",
            "artifacts-delete --force", "edit --owner",
            "checkpoints", "storage", "restore", "groups", "group-new", "group-delete", "baseline", "config-diff",
            "import", "reload", "datasets", "datasets-refresh", "pointclouds-delete", "artifacts-delete", "devices", "revoke", "pull", "place",
            "host add", "host set", "host check", "host rm", "host ls", "host start", "host stop",
        ];
        let cmd = super::ClientCommand::augment_subcommands(clap::Command::new("expmgr"));
        let has = |action: &str| {
            let (command, option) = action.split_once(" --").unwrap_or((action, ""));
            let command = command.split(' ').try_fold(&cmd, |c, w| c.find_subcommand(w));
            command.is_some_and(|c| option.is_empty() || c.get_arguments().any(|a| a.get_long() == Some(option)))
        };
        let missing: Vec<&str> = ui_actions.into_iter().filter(|a| !has(a)).collect();
        assert!(missing.is_empty(), "UI actions without a CLI command: {missing:?}");
    }
}
