//! Hosts as places to run: each row of the hosts table is an executor of the registry under its alias, made again
//! whenever the row changes; an experiment names its host in `experiments.executor`

use super::*;

impl App {
    /// The host's executor made again from its row (it was added or changed, or a check succeeded: `answered`, which
    /// also ends the wait of an unreachable host). What the previous executor knew of the host goes on
    pub fn refresh_host(&self, alias: &str, answered: bool) -> Result<()> {
        if let Some(h) = self.db().host(alias)? {
            let state = self.host_states.lock().unwrap_or_else(|e| e.into_inner()).entry(alias.to_string()).or_default().clone();
            if answered {
                state.answered();
            }
            self.executors.set(crate::executor::ssh_host::for_host(&h, &self.settings, state));
        }
        Ok(())
    }

    /// Remove a host; refused while an experiment is queued or runs there (its runs would have no executor)
    pub fn remove_host(&self, alias: &str) -> Result<bool> {
        let db = self.db();
        let busy = |e: &Experiment| matches!(e.status, Status::Queued | Status::Preparing | Status::Running | Status::Stopping);
        let using: Vec<String> = db.list(true)?.into_iter().filter(|e| e.executor == alias && busy(e)).map(|e| e.name).collect();
        if let Some(first) = using.first() {
            bail!(
                "host {alias} has queued or running trainings ({}); stop or unqueue them first (`expmgr stop {first}`), \
                 then remove the host",
                using.join(", ")
            );
        }
        let removed = db.delete_host(alias)?;
        self.executors.remove(alias);
        self.host_states.lock().unwrap_or_else(|e| e.into_inner()).remove(alias);
        Ok(removed)
    }

    /// Where an experiment's next training runs: `local` or a host's alias. Only before it is queued
    pub fn place(&self, name: &str, on: &str) -> Result<()> {
        if on != "local" && !self.executors.contains(on) {
            bail!("no host named {on}; add it with `expmgr host add {on} --workdir <path>`, or start without --on to run here");
        }
        let db = self.db();
        if cfg!(windows) && db.host(on)?.is_some() {
            bail!(crate::executor::ssh_host::WINDOWS_SERVER);
        }
        let e = db.must_get(name)?;
        if e.kind != "managed" || !e.status.editable() || e.status == Status::Queued {
            bail!("{name} cannot be placed in status {}: only before it is queued (unqueue it with `expmgr stop {name}`)", e.status.as_str());
        }
        db.update(name, &[("executor", s(on))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host that does not answer keeps waiting, and since when, across a new executor of its row (a failed check
    /// makes none; `host set` does); a check that succeeds ends the wait
    #[tokio::test]
    async fn the_wait_of_an_unreachable_host_survives_a_refresh() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        s.hosts_local_root = Some(dir.path().join("no-such-host"));
        let app = App::new(s).unwrap();
        app.db().add_host("gpu1", "/w", None, &Default::default()).unwrap();
        let handle = Handle::new("gpu1", 0.0, json!({"alias": "gpu1", "pid": 1, "boot_id": "b", "run_dir": "/w/r"})).unwrap();
        let since = async || match app.executors.get("gpu1").unwrap().poll(&handle).await.state {
            RunState::Unreachable { since } => since,
            other => panic!("{other:?}"),
        };
        app.refresh_host("gpu1", false).unwrap();
        let first = since().await;
        app.refresh_host("gpu1", false).unwrap();
        assert_eq!(since().await, first, "still waiting, since the first failure");
        app.refresh_host("gpu1", true).unwrap();
        assert!(since().await > first, "asked again at once, a new failure");
    }
}
