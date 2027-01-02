//! `expmgr plugin`: the plugins that start and stop hosts' machines (`plugins.rs`). On the server's machine only, without
//! the server: a plugin runs with the rights of the server's user, so no request can install one.

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Subcommand;
use serde_json::json;

use super::print;
use crate::executor::ssh_host::provided::{Provided, ask_all};
use crate::plugins::{self, Plugin};
use crate::settings::Settings;

#[derive(Subcommand)]
pub enum PluginCommand {
    /// Install the plugin in a folder (a copy of it: later changes of the folder need `update`), and print what it runs
    Add { folder: PathBuf },
    /// Replace an installed plugin by the one in this folder
    Update { folder: PathBuf },
    /// Remove an installed plugin; refused while a host uses it
    Remove { name: String },
    /// The installed plugins, what they run and the fields a host gives
    Ls,
    /// Ask a plugin for the state of the machines of its hosts; starts nothing
    Check { name: String },
    /// Check the plugin in a folder before it is installed, against a machine of the provider; needs no server and no
    /// repository. How to write one: `expmgr plugin-spec`
    Test(super::PluginTest),
}

impl PluginCommand {
    pub async fn run(self, s: &Settings) -> Result<()> {
        match self {
            Self::Test(test) => test.run(&s.python).await?,
            Self::Add { folder } => print(&Plugin::install(&s.state, &folder, false, &s.python)?.describe()),
            Self::Update { folder } => print(&Plugin::install(&s.state, &folder, true, &s.python)?.describe()),
            Self::Remove { name } => {
                // Also one that cannot be read: its folder is what counts
                if !Plugin::all(&s.state, &s.python).iter().any(|(n, _)| *n == name) {
                    bail!("no plugin named {name} (see `expmgr plugin ls`)");
                }
                let hosts: Vec<String> = hosts(s, &name)?.iter().map(|p| p.alias().to_string()).collect();
                if let Some(first) = hosts.first() {
                    bail!("the plugin {name} is used by {}: remove them first (`expmgr host rm {first}`)", hosts.join(", "));
                }
                std::fs::remove_dir_all(plugins::dir(&s.state).join(&name))?;
                print(&json!({"removed": name}));
            }
            Self::Ls => {
                let all = Plugin::all(&s.state, &s.python).into_iter();
                print(&all.map(|(name, p)| p.map_or_else(|e| json!({"name": name, "error": format!("{e:#}")}), |p| p.describe())).collect());
            }
            Self::Check { name } => {
                let plugin = Plugin::installed(&s.state, &name, &s.python)?;
                let said = ask_all(&hosts(s, &name)?).await.into_iter().map(|(alias, status)| {
                    let said = match status {
                        Ok(s) => json!({"state": s.state, "address": s.address, "since": s.since, "details": s.details}),
                        Err(e) => json!({"error": format!("{e:#}")}),
                    };
                    (alias, said)
                });
                print(&json!({"plugin": plugin.describe(), "hosts": said.collect::<serde_json::Map<_, _>>()}));
            }
        }
        Ok(())
    }
}

/// The machines of the server's hosts that use the plugin
fn hosts(s: &Settings, name: &str) -> Result<Vec<Provided>> {
    let hosts = crate::db::Db::hosts_beside_a_server(&s.db_path())?;
    Ok(hosts.iter().filter(|h| h.provider.as_deref() == Some(name)).map(|h| Provided::new(s, &h.alias, name, &h.provider_fields)).collect())
}
