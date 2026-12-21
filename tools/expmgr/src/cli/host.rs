//! `expmgr host`: remote machines, by their alias in ~/.ssh/config (routes `/api/hosts`)

use anyhow::Result;
use clap::Subcommand;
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
    },
    /// The hosts with what their last check found
    Ls,
    /// Probe a host over ssh (GPUs, CUDA, git, uv, python3, rsync, free disk) and record the result
    Check { alias: String },
    /// Remove a host
    Rm { alias: String },
}

impl HostCommand {
    pub(super) fn run(self, c: &Client) -> Result<()> {
        match self {
            HostCommand::Add { alias, workdir, gpus, build_env } => {
                let env: Map<String, Value> = build_env.into_iter().map(|(k, v)| (k, json!(v))).collect();
                print(&c.send("POST", "/api/hosts", Some(json!({"alias": alias, "workdir": workdir, "gpus": gpus, "build_env": env})))?)
            }
            HostCommand::Set { alias, workdir, gpus, clear_gpus, build_env, clear_build_env } => {
                let mut body = Map::new();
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
                print(&c.send("PATCH", &format!("/api/hosts/{}", enc(&alias)), Some(Value::Object(body)))?)
            }
            HostCommand::Ls => print(&c.get("/api/hosts")?),
            HostCommand::Check { alias } => print(&c.send("POST", &format!("/api/hosts/{}/check", enc(&alias)), None)?),
            HostCommand::Rm { alias } => print(&c.send("DELETE", &format!("/api/hosts/{}", enc(&alias)), None)?),
        }
        Ok(())
    }
}

/// `NAME=value` of `--build-env`
fn env_pair(text: &str) -> Result<(String, String), String> {
    let (k, v) = text.split_once('=').ok_or_else(|| format!("{text:?}: give NAME=value"))?;
    Ok((k.to_string(), v.to_string()))
}
