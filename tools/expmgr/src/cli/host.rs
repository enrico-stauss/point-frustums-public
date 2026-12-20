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
            HostCommand::Add { alias, workdir, gpus } => {
                print(&c.send("POST", "/api/hosts", Some(json!({"alias": alias, "workdir": workdir, "gpus": gpus})))?)
            }
            HostCommand::Set { alias, workdir, gpus, clear_gpus } => {
                let mut body = Map::new();
                if let Some(w) = workdir {
                    body.insert("workdir".into(), json!(w));
                }
                if gpus.is_some() || clear_gpus {
                    body.insert("gpus".into(), json!(gpus));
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
