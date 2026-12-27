//! Deleting a group with all its experiments: what goes and what is in the way (shown before anything happens), then one
//! deletion after the other in the background, each as `App::delete` does it. The intent `delete_group:<group>` in the
//! scheduler state is written before the first one and says which experiments were confirmed and how far it is; at
//! startup `resume_group_deletions` goes on with what a previous server left. The job keeps its id across restarts.

use std::hash::{Hash, Hasher};

use serde::Serialize;

use super::*;
use crate::db::Job;
use crate::locks::Location;

/// The kind of its job
pub const DELETE_GROUP_JOB: &str = "delete-group";

/// An experiment as it was confirmed: one that ran, changed its status or was created anew since is not deleted
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Confirmed {
    name: String,
    stamp: String,
}

impl Confirmed {
    fn of(e: &Experiment) -> Self {
        Self { name: e.name.clone(), stamp: format!("{} {} {:?}", e.status.as_str(), e.created, e.started) }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Failure {
    name: String,
    error: String,
}

/// The intent: `next` is the first of `experiments` that is not done
#[derive(Debug, Serialize, Deserialize)]
struct GroupDeletion {
    group: String,
    job: i64,
    with_run: bool,
    experiments: Vec<Confirmed>,
    next: usize,
    failed: Vec<Failure>,
}

fn intent_key(group: &str) -> String {
    format!("delete_group:{group}")
}

/// The code that confirms exactly these experiments in their present state
fn confirm_code(experiments: &[Experiment]) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for e in experiments {
        let c = Confirmed::of(e);
        (c.name, c.stamp).hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

/// The job that deletes the group now, if one does
pub fn group_deletion_job(db: &Db, group: &str) -> Result<Option<i64>> {
    Ok(db.state(&intent_key(group))?.and_then(|v| v["job"].as_i64()))
}

/// The experiments of a group, archived ones included, by name
fn experiments_of(db: &Db, group: &str) -> Result<Vec<Experiment>> {
    let mut all: Vec<Experiment> = db.list(true)?.into_iter().filter(|e| e.group == group).collect();
    all.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(all)
}

fn plural(n: usize) -> String {
    format!("{n} experiment{}", if n == 1 { "" } else { "s" })
}

impl App {
    /// What deleting the group would take: its experiments with their disk use, what is in the way, what others lose,
    /// and the code that confirms it. Walks the run directories
    pub fn group_deletion(&self, group: &str) -> Result<Value> {
        let (experiments, deleting) = {
            let db = self.db();
            db.group(group)?.with_context(|| format!("no group {group}"))?;
            (experiments_of(&db, group)?, group_deletion_job(&db, group)?)
        };
        let mut rows = vec![];
        let (mut frees, mut frees_with_run) = (0, 0);
        for e in &experiments {
            let row = self.deletion_row(e);
            frees += row["frees"].as_u64().unwrap_or(0);
            frees_with_run += row["frees_with_run"].as_u64().unwrap_or(0);
            rows.push(row);
        }
        rows.sort_by(|a, b| b["frees_with_run"].as_u64().cmp(&a["frees_with_run"].as_u64()));
        let mut refusals = vec![];
        for e in &experiments {
            let reason = if self.is_busy(&e.name) { Some(busy_message(&e.name)) } else { self.deletion_refusal(e)? };
            refusals.extend(reason.map(|r| json!({"name": e.name, "reason": r})));
        }
        Ok(json!({
            "group": group, "confirm": confirm_code(&experiments), "deleting": deleting, "experiments": rows,
            "frees": frees, "frees_with_run": frees_with_run, "refusals": refusals,
            "affected": self.affected_by_deletion(&experiments)?,
        }))
    }

    /// An experiment's disk use, with the runs that restarts kept next to its run directory (they go with it)
    fn deletion_row(&self, e: &Experiment) -> Value {
        let mut row = self.disk_use(e);
        let (mut runs, mut bytes, mut ckpts) = (0, 0, 0);
        if e.kind == "managed" {
            let entries = std::fs::read_dir(self.settings.experiment_dir(&e.name)).into_iter().flatten().flatten();
            for dir in entries.map(|d| d.path()).filter(|p| p.is_dir() && !p.ends_with("code") && !p.ends_with("run")) {
                runs += 1;
                bytes += tree_size(&dir, &|_| true).0;
                ckpts += self.entries_in(e, &dir).len();
            }
        }
        let own = row["worktree"].as_u64().unwrap_or(0) + row["store"].as_u64().unwrap_or(0);
        let run = if self.files_deletable(e) { row["run"].as_u64().unwrap_or(0) + bytes } else { 0 };
        row["older_runs"] = json!({"n": runs, "bytes": bytes, "n_checkpoints": ckpts});
        row["frees"] = json!(own);
        row["frees_with_run"] = json!(own + run);
        // Its files on a host are not touched
        row["host"] = json!((e.kind == "managed" && e.executor != "local").then_some(&e.executor));
        row
    }

    /// The experiments of other groups that lose something: a fork its parent's config to compare with, and one whose
    /// config names a file below a run directory (a checkpoint it starts from) that file, if the run directories go
    fn affected_by_deletion(&self, experiments: &[Experiment]) -> Result<Vec<Value>> {
        let names: HashSet<&str> = experiments.iter().map(|e| e.name.as_str()).collect();
        let dir_of = |e: &Experiment| match e.kind.as_str() {
            "managed" => Some(self.settings.experiment_dir(&e.name)),
            _ => self.legacy_run_dir(e),
        };
        let dirs: Vec<PathBuf> = experiments.iter().filter_map(dir_of).map(|d| crate::locks::canonical(&d)).collect();
        let others: Vec<Experiment> = self.db().list(true)?.into_iter().filter(|e| !names.contains(e.name.as_str())).collect();
        let mut out = vec![];
        for e in others {
            if let Some(parent) = e.parent.as_deref().filter(|p| names.contains(p)) {
                let text = format!("a fork of {parent}: its code and run stay, the comparison of its config with {parent} goes");
                out.push(json!({"name": e.name, "text": text, "with_run": false}));
            }
            for location in self.experiment_reads(&e) {
                let Some(Location::Local(path)) = Location::parse(&location) else { continue };
                if dirs.iter().any(|d| path.starts_with(d)) {
                    out.push(json!({"name": e.name, "text": format!("its config names {location}"), "with_run": true}));
                }
            }
        }
        Ok(out)
    }

    /// Delete the experiments that `confirm` (of `group_deletion`) names, then the group, in the background; returns the
    /// job. Refused as a whole, with nothing deleted, if one of them cannot be deleted now or the group changed since
    pub fn delete_group_job(self: &Arc<Self>, group: &str, confirm: &str, with_run: bool, by: &Actor) -> Result<i64> {
        let experiments = {
            let db = self.db();
            db.group(group)?.with_context(|| format!("no group {group}"))?;
            confirmed_experiments(&db, group, confirm)?
        };
        ensure!(!experiments.is_empty(), "group {group} is empty: delete it with `expmgr group-delete {group}`");
        // All busy from now on, until their turn: none is started, resumed or moved meanwhile
        let (mut busy, mut refusals) = (HashMap::new(), vec![]);
        for e in &experiments {
            match self.mark_busy_for_task(&e.name) {
                Ok(mark) => {
                    busy.insert(e.name.clone(), mark);
                    refusals.extend(self.deletion_refusal(e)?);
                }
                Err(err) => refusals.push(format!("{err:#}")),
            }
        }
        ensure!(refusals.is_empty(), "group {group} is not deleted, nothing was changed:\n{}", refusals.join("\n"));
        let deletion = {
            let db = self.db();
            // Again: one may have changed or come before the marks
            let experiments = confirmed_experiments(&db, group, confirm)?;
            by.may("delete them", &experiments)?;
            let experiments = experiments.iter().map(Confirmed::of).collect();
            let tx = db.conn.unchecked_transaction()?;
            let job = db.job_start(None, DELETE_GROUP_JOB)?;
            let d = GroupDeletion { group: group.into(), job, with_run, experiments, next: 0, failed: vec![] };
            db.set_state(&intent_key(group), Some(&serde_json::to_value(&d)?))?;
            tx.commit()?;
            d
        };
        let job = deletion.job;
        tracing::info!("deleting group {group} ({}{})", plural(experiments.len()), if with_run { ", with their run directories" } else { "" });
        tokio::spawn(self.clone().run_group_deletion(deletion, busy));
        Ok(job)
    }

    /// At startup: the deletions a previous server did not finish go on, their experiments busy from the first moment
    pub(super) fn resume_group_deletions(self: &Arc<Self>) -> Result<()> {
        let keys = self.db().state_keys(&intent_key(""))?;
        for key in keys {
            let intent = self.db().state(&key)?.unwrap_or_default();
            let deletion: GroupDeletion = match serde_json::from_value(intent) {
                Ok(d) => d,
                Err(err) => {
                    tracing::error!("{key}: not understood, left as it is: {err}");
                    continue;
                }
            };
            let left = deletion.experiments.iter().skip(deletion.next);
            let busy = left.filter_map(|c| Some((c.name.clone(), self.mark_busy_for_task(&c.name).ok()?))).collect();
            tracing::warn!("group {}: its deletion goes on after a server restart", deletion.group);
            tokio::spawn(self.clone().run_group_deletion(deletion, busy));
        }
        Ok(())
    }

    /// Delete the rest of the confirmed experiments one by one; one that fails is noted and the others go on
    async fn run_group_deletion(self: Arc<Self>, mut d: GroupDeletion, mut busy: HashMap<String, TaskBusy>) {
        while let Some(c) = d.experiments.get(d.next).cloned() {
            if let Err(err) = self.delete_confirmed(&c, d.with_run, busy.remove(&c.name)).await {
                tracing::error!("group {}: {}: {err:#}", d.group, c.name);
                d.failed.push(Failure { name: c.name, error: format!("{err:#}") });
            }
            d.next += 1;
            // Not stored: a restart comes back to this experiment and finds it gone, or fails with it again
            if let Err(err) = serde_json::to_value(&d).map_err(Into::into).and_then(|v| self.db().set_state(&intent_key(&d.group), Some(&v))) {
                tracing::error!("group {}: recording its deletion: {err:#}", d.group);
            }
        }
        if let Err(err) = self.group_deletion_done(&d) {
            tracing::error!("group {}: the end of its deletion: {err:#}", d.group);
        }
    }

    /// One experiment of the group, by the code of a single deletion. Files that are not expmgr's to delete (an imported
    /// run elsewhere) stay, as the confirmation says
    async fn delete_confirmed(self: &Arc<Self>, c: &Confirmed, with_run: bool, busy: Option<TaskBusy>) -> Result<()> {
        let _busy = match busy {
            Some(mark) => mark,
            None => self.mark_busy_for_task(&c.name)?,
        };
        // Gone: a server that ended right after its deletion
        let Some(e) = self.db().get(&c.name)? else { return Ok(()) };
        ensure!(Confirmed::of(&e) == *c, "{} changed since its deletion was confirmed ({}): it stays", c.name, e.status.as_str());
        self.delete_marked(&e, with_run && self.files_deletable(&e)).await
    }

    /// The group goes if nothing is left in it; the job's end with the intent, so that a restart finds both or neither
    fn group_deletion_done(&self, d: &GroupDeletion) -> Result<()> {
        let failed: HashSet<&str> = d.failed.iter().map(|f| f.name.as_str()).collect();
        let deleted: Vec<&str> = d.experiments.iter().map(|c| c.name.as_str()).filter(|n| !failed.contains(n)).collect();
        let db = self.db();
        // One transaction from the look at what is left to the deletion
        let tx = db.conn.unchecked_transaction()?;
        let left: Vec<String> = experiments_of(&db, &d.group)?.into_iter().map(|e| e.name).collect();
        let mut log = format!("deleted {}{}\n", plural(deleted.len()), if d.with_run { " with their run directories" } else { "" });
        deleted.iter().for_each(|n| log += &format!("  {n}\n"));
        d.failed.iter().for_each(|f| log += &format!("not deleted: {}: {}\n", f.name, f.error));
        log += &match left.len() {
            0 => format!("deleted the group {}\n", d.group),
            n => format!("the group {} stays with {}: {}\n", d.group, plural(n), left.join(", ")),
        };
        let result = json!({"group": d.group, "group_deleted": left.is_empty(), "deleted": deleted, "failed": d.failed, "left": left});
        if left.is_empty() && db.group(&d.group)?.is_some() {
            db.delete_group(&d.group)?;
        }
        db.set_state(&intent_key(&d.group), None)?;
        db.job_end(d.job, d.failed.is_empty(), &log, Some(&result))?;
        tx.commit()?;
        tracing::info!("group {}: {}", d.group, log.trim_end().replace('\n', "; "));
        Ok(())
    }

    /// The progress of a running group deletion, as a detached job reports it
    pub(crate) fn group_deletion_progress(&self, j: &Job) -> Option<Value> {
        if j.kind != DELETE_GROUP_JOB {
            return None;
        }
        let db = self.db();
        let intents = db.state_keys(&intent_key("")).ok()?.into_iter().filter_map(|k| db.state(&k).ok().flatten());
        let d = intents.filter_map(|v| serde_json::from_value::<GroupDeletion>(v).ok()).find(|d| d.job == j.id)?;
        let now_at = d.experiments.get(d.next).map(|c| c.name.clone());
        Some(json!({"started": j.created, "done": d.next, "total": d.experiments.len(), "unit": "experiments", "phase": "deleting", "message": now_at}))
    }
}

/// The group's experiments if `confirm` was given for them as they are now
fn confirmed_experiments(db: &Db, group: &str, confirm: &str) -> Result<Vec<Experiment>> {
    if let Some(job) = group_deletion_job(db, group)? {
        bail!("group {group} is being deleted already (job {job})");
    }
    let experiments = experiments_of(db, group)?;
    ensure!(
        confirm_code(&experiments) == confirm,
        "group {group} is not what was confirmed: an experiment came, went, ran or changed its status since (now {}). \
         Look at it again (`expmgr group-delete {group}`), then confirm that",
        plural(experiments.len())
    );
    Ok(experiments)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code covers every experiment and what happened to it, but not what does not matter (its description)
    #[test]
    fn a_confirmation_is_for_exactly_these_experiments() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("x.db")).unwrap();
        for name in ["g/a", "g/b"] {
            db.insert_managed(name, "c.yaml", "", None, "main", "b", "/w", "/r", &json!({})).unwrap();
        }
        let code = || confirm_code(&experiments_of(&db, "g").unwrap());
        let before = code();
        db.update("g/a", &[("description", s("x")), ("archived", 1.into())]).unwrap();
        assert_eq!(code(), before);
        db.set_status("g/a", Status::Finished).unwrap();
        let finished = code();
        assert_ne!(finished, before);
        db.update("g/a", &[("started", f(5.0))]).unwrap();
        assert_ne!(code(), finished, "it ran since");
        let ran = code();
        db.insert_managed("g/c", "c.yaml", "", None, "main", "b", "/w", "/r", &json!({})).unwrap();
        assert_ne!(code(), ran, "a new one");
        db.delete("g/c").unwrap();
        assert_eq!(code(), ran);
    }
}
