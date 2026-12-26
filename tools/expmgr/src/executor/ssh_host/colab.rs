//! A colab host's runtime through the Colab CLI (`colab`, a uv tool of the user): whether its session runs, start and
//! stop, and the account's compute units.
//!
//! The ProxyCommand of a colab alias (`colab ssh --proxy-mode -s NAME`) creates a runtime when the session is missing,
//! which spends compute units. So no connection is opened to a colab host without asking the CLI first, fresh, that its
//! session runs (`SshHost::host`); runtimes start only by `host start` or a recovery. A small window remains: a runtime
//! that ends between that answer and the connect is created anew by it. The CLI runs with `BROWSER=true`, so it
//! never opens a browser tab on this machine.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// How long a call of the CLI may take (`colab new` waits for a runtime)
const CLI_TIMEOUT: Duration = Duration::from_secs(300);

/// The session of a colab host is not running (the CLI said so): its runtime and every process on it are gone
#[derive(Debug)]
pub struct SessionMissing(pub String);

impl std::fmt::Display for SessionMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the colab session {} is not running (no connection opened, which would create a billed runtime)", self.0)
    }
}

impl std::error::Error for SessionMissing {}

/// Whether an error says that the host's session is gone (rather than that the host did not answer)
pub fn session_missing(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<SessionMissing>())
}

#[derive(Clone, Debug)]
pub struct Colab {
    cli: PathBuf,
    pub session: String,
    gpu: Option<String>,
}

impl Colab {
    pub fn new(s: &crate::settings::Settings, session: &str, gpu: Option<&str>) -> Self {
        Self {
            cli: s.colab_cli.clone(),
            session: session.into(),
            gpu: gpu.map(str::to_string),
        }
    }

    fn command(&self, args: &[&str]) -> tokio::process::Command {
        command(&self.cli, args)
    }

    /// Whether the session runs: `colab sessions` lists it (asked now, not the list the views reuse). An error if the
    /// CLI could not tell
    pub async fn running(&self) -> Result<bool> {
        Ok(ask_sessions(&self.cli).await?.contains(&self.session))
    }

    /// Whether the session runs by the list the views reuse (at most `SESSIONS_FOR` old): for waiting, never before a
    /// connection
    pub async fn listed(&self) -> Result<bool> {
        Ok(sessions(&self.cli).await?.contains(&self.session))
    }

    /// Before a new connection: an error (`SessionMissing`) unless the session runs, by a fresh answer of the CLI
    pub async fn guard(&self) -> Result<()> {
        if !self.running().await? {
            return Err(SessionMissing(self.session.clone()).into());
        }
        Ok(())
    }

    /// Start the session's runtime (`colab new -s NAME --gpu GPU`); nothing if it runs. Whether it started one. Given up
    /// (dropped, e.g. by a Stop) before `colab new` it starts none; a `colab new` under way goes on to its end, since a
    /// killed one could leave a billed runtime that no session list names
    pub async fn start(&self) -> Result<bool> {
        let changing = CHANGING.clone().lock_owned().await;
        let sessions = ask_sessions(&self.cli).await?;
        if sessions.contains(&self.session) {
            return Ok(false);
        }
        let mut args = vec!["new", "-s", &self.session];
        if let Some(gpu) = &self.gpu {
            args.extend(["--gpu", gpu]);
        }
        forget_sessions();
        let new = self.command(&args);
        let started = tokio::spawn(async move {
            let _changing = changing;
            let started = run(new, "colab new").await;
            forget_sessions();
            started
        });
        started.await?.with_context(|| match sessions.is_empty() {
            true => format!("session {} did not start", self.session),
            false => format!(
                "session {} did not start; the account runs {} already, and Colab may allow no more (`colab stop -s NAME` ends one)",
                self.session,
                sessions.join(", ")
            ),
        })?;
        tracing::info!("colab session {} started ({})", self.session, self.gpu.as_deref().unwrap_or("CPU"));
        Ok(true)
    }

    /// Stop the session's runtime (`colab stop -s NAME`), which ends its billing; nothing if it does not run
    pub async fn stop(&self) -> Result<bool> {
        let _changing = CHANGING.lock().await;
        if !self.running().await? {
            return Ok(false);
        }
        forget_sessions();
        run(self.command(&["stop", "-s", &self.session]), "colab stop").await?;
        forget_sessions();
        tracing::info!("colab session {} stopped", self.session);
        Ok(true)
    }
}

/// The CLI with `args`, never opening a browser, without a terminal
fn command(cli: &std::path::Path, args: &[&str]) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(cli);
    cmd.args(args).env("BROWSER", "true").stdin(Stdio::null()).kill_on_drop(true);
    cmd
}

/// Run a CLI command to its end: its stdout, or an error with what it said
async fn run(mut cmd: tokio::process::Command, what: &str) -> Result<String> {
    let out = tokio::time::timeout(CLI_TIMEOUT, cmd.output())
        .await
        .with_context(|| format!("{what} did not end within {} s", CLI_TIMEOUT.as_secs()))?
        .with_context(|| format!("{what}: is the Colab CLI installed (`uv tool install google-colab-cli`)?"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.status.success() {
        let said = format!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
        bail!("{what} failed ({}): check `colab sessions` in a terminal (signed in?)", crate::procs::tail(said.trim(), 300));
    }
    Ok(stdout)
}

/// How long the account's session list is reused: the guard of every new connection and the Hosts page ask for it
const SESSIONS_FOR: Duration = Duration::from_secs(15);

/// The last session list per CLI, and when (one account per CLI): `start` and `stop` drop it
static SESSIONS: std::sync::Mutex<Vec<(PathBuf, std::time::Instant, Vec<String>)>> = std::sync::Mutex::new(vec![]);

/// Bumped by each `forget_sessions`: a list asked for before it is not cached
static FORGOTTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One start or stop of a runtime at a time: a second start finds the session of the first, and a stop comes after a
/// start under way
static CHANGING: std::sync::LazyLock<std::sync::Arc<tokio::sync::Mutex<()>>> = std::sync::LazyLock::new(Default::default);

/// Ask the CLI again at the next call (tests: after a fake's sessions changed)
pub fn forget_sessions() {
    let mut cache = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    FORGOTTEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    cache.clear();
}

/// The running sessions of the account (`colab sessions`: one `[name] endpoint | ...` line each), at most
/// `SESSIONS_FOR` old
pub async fn sessions(cli: &std::path::Path) -> Result<Vec<String>> {
    let cached = {
        let cache = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        cache.iter().find(|(c, at, _)| c == cli && at.elapsed() < SESSIONS_FOR).map(|x| x.2.clone())
    };
    match cached {
        Some(names) => Ok(names),
        None => ask_sessions(cli).await,
    }
}

/// The running sessions of the account, asked now (the guard, start and stop): the answer is kept for `sessions`
async fn ask_sessions(cli: &std::path::Path) -> Result<Vec<String>> {
    let asked = FORGOTTEN.load(std::sync::atomic::Ordering::Acquire);
    let names = parse_sessions(&run(command(cli, &["sessions"]), "colab sessions").await?)?;
    let mut cache = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    // A start or stop since it was asked: the answer may be from before it
    if FORGOTTEN.load(std::sync::atomic::Ordering::Acquire) == asked {
        cache.retain(|(c, ..)| c != cli);
        cache.push((cli.to_path_buf(), std::time::Instant::now(), names.clone()));
    }
    Ok(names)
}

/// The session names in the CLI's answer; none only with its "No active sessions" line, else output not understood is an
/// error (an empty list would declare every run on the account's hosts lost)
fn parse_sessions(stdout: &str) -> Result<Vec<String>> {
    let names: Vec<String> =
        stdout.lines().filter_map(|l| l.strip_prefix('[')?.split_once("] ").map(|(name, _)| name.to_string())).filter(|n| n != "colab").collect();
    if names.is_empty() && !stdout.contains("No active sessions") {
        bail!("colab sessions: answer not understood: {:?}", crate::procs::tail(stdout.trim(), 200));
    }
    Ok(names)
}

/// The account's compute units (`colab usage`): `{balance, rate_per_hour, assignments}`
pub async fn usage(cli: &std::path::Path) -> Result<Value> {
    Ok(parse_usage(&run(command(cli, &["usage"]), "colab usage").await?))
}

fn parse_usage(stdout: &str) -> Value {
    let number = |label: &str| {
        let line = stdout.lines().find(|l| l.trim_start().starts_with(label))?;
        line.split(':').nth(1)?.split_whitespace().next()?.trim_end_matches("/hr").parse::<f64>().ok()
    };
    json!({"balance": number("Current balance"), "rate_per_hour": number("Usage rate"), "assignments": number("Active assignments")})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CLI's answers as of google-colab-cli 2026-12
    #[test]
    fn sessions_and_usage_parse() {
        let listed = "[pf-test] gpu-t4-s-usc1f2-1ftx | Hardware: T4 | Shape: Standard | Variant: GPU\n[other] cpu-x | Hardware: None\n";
        assert_eq!(parse_sessions(listed).unwrap(), ["pf-test", "other"]);
        assert!(parse_sessions("[colab] No active sessions found on server.\n").unwrap().is_empty());
        for not_understood in ["", "\n", "Warning: a new version is available\n", "name | endpoint\npf-test | gpu-t4\n"] {
            assert!(parse_sessions(not_understood).is_err(), "{not_understood:?}");
        }
        let usage = "Current balance: 195.06 compute units\nUsage rate: 1.32/hr\nActive assignments: 1\n";
        assert_eq!(parse_usage(usage), json!({"balance": 195.06, "rate_per_hour": 1.32, "assignments": 1.0}));
        assert_eq!(parse_usage("nothing")["balance"], Value::Null);
    }
}
