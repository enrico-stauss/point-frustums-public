//! `expmgr host`: remote machines, by their alias in ~/.ssh/config (routes `/api/hosts`)

use anyhow::Result;
use clap::{Args, Subcommand};
use serde_json::{Map, Value, json};

use super::{Client, enc, print};

#[derive(Subcommand)]
pub enum HostCommand {
    /// Add a host: only its alias is stored (user, key and port stay in ~/.ssh/config)
    Add {
        alias: String,
        /// Absolute path on the host under which expmgr keeps its files
        #[arg(long)]
        workdir: String,
        /// How many GPUs a training there uses
        #[arg(long)]
        gpus: Option<i64>,
        /// A variable of the extension's build there, NAME=value (repeat it), e.g. FORCE_CUDA=1
        #[arg(long, value_parser = env_pair)]
        build_env: Vec<(String, String)>,
        /// How many trainings it runs at once (one N-GPU DDP run takes one; default 1)
        #[arg(long)]
        slots: Option<i64>,
        /// ssh (default), or colab: a Colab runtime started and stopped with the Colab CLI (`host start`, `host stop`)
        #[arg(long, default_value = "ssh", value_parser = ["ssh", "colab"])]
        kind: String,
        /// A colab host's session (`colab new -s NAME`; the ProxyCommand of the alias names the same)
        #[arg(long)]
        session: Option<String>,
        /// A colab host's GPU for `host start` (T4, L4, A100, ...)
        #[arg(long)]
        gpu: Option<String>,
        #[command(flatten)]
        provider: ProviderArgs,
        #[command(flatten)]
        costs: CostArgs,
        #[command(flatten)]
        data: DataArgs,
    },
    /// Change a host: only the options given change
    Set {
        alias: String,
        /// Absolute path on the host under which expmgr keeps its files
        #[arg(long)]
        workdir: Option<String>,
        /// How many GPUs a training there uses
        #[arg(long, conflicts_with = "clear_gpus")]
        gpus: Option<i64>,
        /// Forget the GPU count (unknown)
        #[arg(long)]
        clear_gpus: bool,
        /// The variables of the extension's build there, NAME=value (repeat it); replaces the earlier set
        #[arg(long, value_parser = env_pair, conflicts_with = "clear_build_env")]
        build_env: Vec<(String, String)>,
        /// Forget the build variables
        #[arg(long)]
        clear_build_env: bool,
        /// How many trainings it runs at once (one N-GPU DDP run takes one)
        #[arg(long)]
        slots: Option<i64>,
        /// Take new trainings again
        #[arg(long, conflicts_with = "disable")]
        enable: bool,
        /// Take no new trainings (the running ones go on): a hold of this host only
        #[arg(long)]
        disable: bool,
        /// A colab host's session
        #[arg(long)]
        session: Option<String>,
        /// A colab host's GPU for `host start`; "" forgets it
        #[arg(long)]
        gpu: Option<String>,
        #[command(flatten)]
        provider: ProviderArgs,
        #[command(flatten)]
        costs: CostArgs,
        #[command(flatten)]
        data: DataArgs,
    },
    /// The hosts with what their last check found
    Ls,
    /// Probe a host over ssh (GPUs, CUDA, git, uv, python3, rsync, free disk) and record the result
    Check { alias: String },
    /// Remove a host; its machine is stopped first where expmgr can
    Rm {
        alias: String,
        /// Do not stop the machine (it stays billed until you stop it at its provider)
        #[arg(long)]
        leave_runtime: bool,
    },
    /// Start a host's machine (billed): a Colab runtime (`colab new`), or what its plugin starts
    Start { alias: String },
    /// Stop a host's machine: its R2 credentials deleted there first
    Stop { alias: String },
}

/// The plugin that starts and stops the host's machine (`expmgr plugin ls`)
#[derive(Args)]
pub struct ProviderArgs {
    /// The plugin of its machine: `host start`, `host stop`, the idle stop and recoveries use it
    #[arg(long)]
    provider: Option<String>,
    /// A value for a field of the plugin, NAME=value (repeat it); with `host set` an empty value removes it
    #[arg(long = "set", value_name = "NAME=VALUE", value_parser = env_pair)]
    fields: Vec<(String, String)>,
}

impl ProviderArgs {
    fn into_body(self, body: &mut Map<String, Value>) {
        if let Some(p) = self.provider {
            body.insert("provider".into(), json!(p));
        }
        if !self.fields.is_empty() {
            body.insert("provider_fields".into(), self.fields.into_iter().map(|(k, v)| (k, json!(v))).collect());
        }
    }
}

/// How the host's trainings read data; with `host set`, "" clears one
#[derive(Args)]
pub struct DataArgs {
    /// The stream cache directory on the host, sized to keep every chunk (colab default: <workdir>/cache)
    #[arg(long)]
    stream_cache: Option<String>,
}

impl DataArgs {
    fn into_body(self, body: &mut Map<String, Value>) {
        if let Some(v) = self.stream_cache {
            body.insert("stream_cache".into(), if v.is_empty() { Value::Null } else { json!(v) });
        }
    }
}

/// The bandwidth of pulls and the idle watchdog; with `host set`, 0 (or an empty command) goes back to the default
#[derive(Args)]
pub struct CostArgs {
    /// The bandwidth of a pull from the host, KiB/s
    #[arg(long)]
    bwlimit_kbps: Option<i64>,
    /// Shut the host down after this many minutes without a training of expmgr (and --idle-poll-hours without a poll)
    #[arg(long)]
    idle_shutdown_min: Option<i64>,
    /// The hours without a poll of this server before the watchdog shuts the host down (default 2)
    #[arg(long)]
    idle_poll_hours: Option<f64>,
    /// How the watchdog shuts the host down, its words split at spaces (default "sudo shutdown -h now")
    #[arg(long)]
    shutdown_cmd: Option<String>,
}

impl CostArgs {
    /// The keys given, a 0 or "" as null (the default)
    fn into_body(self, body: &mut Map<String, Value>) {
        let mut put = |k: &str, v: Option<Value>, unset: bool| {
            if let Some(v) = v {
                body.insert(k.into(), if unset { Value::Null } else { v });
            }
        };
        put("bwlimit_kbps", self.bwlimit_kbps.map(|v| json!(v)), self.bwlimit_kbps == Some(0));
        put("idle_shutdown_min", self.idle_shutdown_min.map(|v| json!(v)), self.idle_shutdown_min == Some(0));
        put("idle_poll_hours", self.idle_poll_hours.map(|v| json!(v)), self.idle_poll_hours == Some(0.0));
        let words = self.shutdown_cmd.as_deref().map(|c| c.split_whitespace().collect::<Vec<_>>());
        put("shutdown_cmd", words.as_ref().map(|w| json!(w)), words.as_ref().is_some_and(Vec::is_empty));
    }
}

impl HostCommand {
    pub(super) fn run(self, c: &Client) -> Result<()> {
        match self {
            HostCommand::Add { alias, workdir, gpus, build_env, slots, kind, session, gpu, provider, costs, data } => {
                let env: Map<String, Value> = build_env.into_iter().map(|(k, v)| (k, json!(v))).collect();
                let mut body = json!({"alias": alias, "workdir": workdir, "gpus": gpus, "build_env": env, "slots": slots, "kind": kind,
                                      "colab_session": session, "colab_gpu": gpu});
                provider.into_body(body.as_object_mut().expect("an object"));
                costs.into_body(body.as_object_mut().expect("an object"));
                data.into_body(body.as_object_mut().expect("an object"));
                print(&c.send("POST", "/api/hosts", Some(body))?)
            }
            HostCommand::Set { alias, workdir, gpus, clear_gpus, build_env, clear_build_env, slots, enable, disable, session, gpu, provider, costs, data } => {
                let mut body = Map::new();
                provider.into_body(&mut body);
                costs.into_body(&mut body);
                data.into_body(&mut body);
                if let Some(v) = session {
                    body.insert("colab_session".into(), json!(v));
                }
                if let Some(v) = gpu {
                    body.insert("colab_gpu".into(), json!((!v.is_empty()).then_some(v)));
                }
                if let Some(w) = workdir {
                    body.insert("workdir".into(), json!(w));
                }
                if gpus.is_some() || clear_gpus {
                    body.insert("gpus".into(), json!(gpus));
                }
                if !build_env.is_empty() || clear_build_env {
                    let env: Map<String, Value> = build_env.into_iter().map(|(k, v)| (k, json!(v))).collect();
                    body.insert("build_env".into(), Value::Object(env));
                }
                if let Some(n) = slots {
                    body.insert("slots".into(), json!(n));
                }
                if enable || disable {
                    body.insert("enabled".into(), json!(enable));
                }
                print(&c.send("PATCH", &format!("/api/hosts/{}", enc(&alias)), Some(Value::Object(body)))?)
            }
            HostCommand::Ls => print(&c.get("/api/hosts")?),
            HostCommand::Check { alias } => print(&c.send("POST", &format!("/api/hosts/{}/check", enc(&alias)), None)?),
            HostCommand::Rm { alias, leave_runtime } => print(&c.send("DELETE", &format!("/api/hosts/{}?leave_runtime={leave_runtime}", enc(&alias)), None)?),
            HostCommand::Start { alias } => print(&c.send("POST", &format!("/api/hosts/{}/start", enc(&alias)), None)?),
            HostCommand::Stop { alias } => print(&c.send("POST", &format!("/api/hosts/{}/stop", enc(&alias)), None)?),
        }
        Ok(())
    }
}

/// `NAME=value` of `--build-env` and `--set`
pub(super) fn env_pair(text: &str) -> Result<(String, String), String> {
    let (k, v) = text.split_once('=').ok_or_else(|| format!("{text:?}: give NAME=value"))?;
    Ok((k.to_string(), v.to_string()))
}
