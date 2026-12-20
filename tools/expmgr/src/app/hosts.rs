//! Hosts as places to run: each row of the hosts table is an executor of the registry under its alias, made again
//! whenever the row changes; an experiment names its host in `experiments.executor`

use super::*;

impl App {
    /// The host's executor made again from its row (it was added, changed or checked)
    pub fn refresh_host(&self, alias: &str) -> Result<()> {
        if let Some(h) = self.db().host(alias)? {
            self.executors.set(crate::executor::ssh_host::for_host(&h, &self.settings));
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
        Ok(removed)
    }

    /// Where an experiment's next training runs: `local` or a host's alias. Only before it is queued
    pub fn place(&self, name: &str, on: &str) -> Result<()> {
        if on != "local" && !self.executors.contains(on) {
            bail!("no host named {on}; add it with `expmgr host add {on} --workdir <path>`, or start without --on to run here");
        }
        let db = self.db();
        let e = db.must_get(name)?;
        if e.kind != "managed" || !e.status.editable() || e.status == Status::Queued {
            bail!("{name} cannot be placed in status {}: only before it is queued (unqueue it with `expmgr stop {name}`)", e.status.as_str());
        }
        db.update(name, &[("executor", s(on))])
    }
}
