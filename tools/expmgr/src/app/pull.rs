//! Pulls: the checkpoints and TensorBoard event files of a run elsewhere (a host) copied into its local run directory
//! at the same relative path, by its executor's `fetch`. One transfer per run at a time: the intent `pull:<name>` in
//! the scheduler state lists what is to come (written before a transfer, an entry removed after it), and one worker per
//! run works it off; at startup `resume_pulls` starts a worker for each intent a previous server left, and rsync goes on
//! from the part a dropped transfer left. A run's `options.ckpt_pull` adds to it: `new` each new complete checkpoint
//! while it runs, and at the end (finalize waits) `last` and `best` under every policy but `none`. The rolling one comes
//! only on request or if the run recovers by itself (`options.restart_policy`), which resumes from what is here

use super::*;
use crate::adapter::Checkpoints;
use crate::executor::Ckpt;

/// `options.ckpt_pull`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PullPolicy {
    None,
    End,
    #[default]
    New,
}

impl PullPolicy {
    pub fn of(options: &Value) -> Result<Self> {
        let Some(v) = options.get("ckpt_pull").filter(|v| !v.is_null()) else { return Ok(Self::New) };
        serde_json::from_value(v.clone()).with_context(|| format!("ckpt_pull {v}: give \"none\", \"end\" or \"new\""))
    }
}

/// The runs a worker pulls for, and each running run's last listing (a file is complete once it is unchanged)
#[derive(Default)]
pub(super) struct Pulls {
    working: Mutex<HashSet<String>>,
    seen: Mutex<HashMap<String, Vec<Ckpt>>>,
    /// Since when an ended run's checkpoints could not be listed, so that its finalize waits only so long
    unlisted: Mutex<HashMap<String, f64>>,
}

fn intent_key(name: &str) -> String {
    format!("pull:{name}")
}

/// Whether the local copy is the host's entry (rsync keeps the mtime)
fn same(a: &Ckpt, b: &Ckpt) -> bool {
    a.rel == b.rel && a.bytes == b.bytes && (a.mtime - b.mtime).abs() <= 1.0
}

fn rolling(rule: &Checkpoints, c: &Ckpt) -> bool {
    rule.rolling.as_deref().is_some_and(|r| Path::new(&c.rel).file_name().is_some_and(|n| n == r))
}

/// Whether the run recovers by itself, from the newest checkpoint here
fn recovers(e: &Experiment) -> bool {
    RestartPolicy::of(&e.options).unwrap_or_default() == RestartPolicy::RestartFromCheckpoint
}

/// The entries `which` names: `last` (the newest complete one but the rolling one), `best` (the other complete ones
/// but the rolling one: what a monitored top-k keeps), `all` (every complete one) or one entry by its path
fn select(rule: &Checkpoints, entries: &[Ckpt], which: &str) -> Result<Vec<String>> {
    let complete: Vec<Ckpt> = entries.iter().filter(|c| c.complete).cloned().collect();
    let kept: Vec<Ckpt> = complete.iter().filter(|c| !rolling(rule, c)).cloned().collect();
    let last = rule.newest(kept.clone()).map(|c| c.rel);
    let picked: Vec<String> = match which {
        "all" => complete.into_iter().map(|c| c.rel).collect(),
        "last" => last.into_iter().collect(),
        "best" => kept.into_iter().map(|c| c.rel).filter(|r| Some(r) != last.as_ref()).collect(),
        rel => complete.into_iter().map(|c| c.rel).filter(|r| r == rel).collect(),
    };
    ensure!(!picked.is_empty() || matches!(which, "best" | "all"), "no complete checkpoint {which}: give last, best, all or a path of the list");
    Ok(picked)
}

impl App {
    /// Queue a pull of the run's checkpoints (`ckpt`: see `select`) and TensorBoard event files (`tb`); what it queued
    pub async fn pull(self: &Arc<Self>, name: &str, ckpt: Option<&str>, tb: bool) -> Result<Vec<String>> {
        let e = self.get(name)?;
        let (x, h) = self.run_of(&e)?.with_context(|| format!("{name} has not run: nothing to pull"))?;
        ensure!(!x.runs_here(), "{name} ran on this machine: its files are in its run directory already");
        let adapter = self.adapter_of(&e)?;
        let mut items = vec![];
        if let Some(which) = ckpt {
            items = select(&adapter.checkpoints, &self.checkpoints(&e).await?, which)?;
        }
        if tb {
            ensure!(!adapter.events.is_empty(), "the adapter names no event files ([adapter] events)");
            let rule = Checkpoints { pattern: adapter.events.clone(), ..adapter.checkpoints.clone() };
            let rule = Checkpoints { directory: false, complete: None, ..rule };
            items.extend(x.checkpoints(&h, &rule).await?.into_iter().map(|c| c.rel));
        }
        ensure!(!items.is_empty() || ckpt.is_some() || tb, "nothing to pull: give ckpt (last, best, all or a path) or tb");
        self.queue_pull(name, &items)?;
        Ok(items)
    }

    /// Add entries to the run's intent and start its worker
    fn queue_pull(self: &Arc<Self>, name: &str, items: &[String]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        {
            let db = self.db();
            let mut intent = db.state(&intent_key(name))?.unwrap_or_else(|| json!({"items": []}));
            for item in items {
                if !intent["items"].as_array().is_some_and(|a| a.contains(&json!(item))) {
                    intent["items"].as_array_mut().context("a pull intent without items")?.push(json!(item));
                }
            }
            db.set_state(&intent_key(name), Some(&intent))?;
        }
        self.start_pull_worker(name);
        Ok(())
    }

    /// Start the run's worker unless it has one
    fn start_pull_worker(self: &Arc<Self>, name: &str) {
        if !self.pulls.working.lock().unwrap().insert(name.to_string()) {
            return;
        }
        let (app, name) = (self.clone(), name.to_string());
        tokio::spawn(async move {
            // Released also if a transfer panics, so that the next request starts a worker again
            let mut working = Working { app: app.clone(), name: Some(name.clone()) };
            while let Some(rel) = app.next_or_leave(&name, &mut working) {
                let fetched = async {
                    let e = app.get(&name)?;
                    let (x, h) = app.run_of(&e)?.context("the run has no executor any more")?;
                    x.fetch(&h, &rel, &e.run_path()?).await
                };
                let fetched = fetched.await;
                if fetched.is_ok()
                    && let Err(err) = app.made_progress(&name, &rel).await
                {
                    tracing::warn!("{name}: counting its recoveries anew: {err:#}");
                }
                if let Err(err) = app.pull_done(&name, &rel, fetched.as_ref().err()) {
                    tracing::error!("{name}: pull of {rel}: {err:#}");
                    break;
                }
            }
        });
    }

    /// The worker's next entry, or None and its mark gone, in one step under the mark's lock: an entry queued before
    /// is seen here, and one queued after finds no worker and starts one (`queue_pull` writes before it looks)
    fn next_or_leave(&self, name: &str, working: &mut Working) -> Option<String> {
        let mut marks = self.pulls.working.lock().unwrap_or_else(|e| e.into_inner());
        let next = self.next_pull(name);
        if next.is_none() {
            #[cfg(test)]
            tests::pause_while_leaving();
            marks.remove(name);
            working.name = None;
        }
        next
    }

    /// The first entry of the run's intent; None when it is done (the intent goes unless it holds a failure to show)
    fn next_pull(&self, name: &str) -> Option<String> {
        let db = self.db();
        let intent = db.state(&intent_key(name)).ok().flatten()?;
        let next = intent["items"].get(0).and_then(Value::as_str).map(String::from);
        if next.is_none() && intent["error"].is_null() || db.get(name).ok().flatten().is_none() {
            let _ = db.set_state(&intent_key(name), None);
            return None;
        }
        next
    }

    /// An entry transferred, or not: it leaves the intent either way (a policy queues it again); a failure is kept
    /// with the time of the first one in a row
    fn pull_done(&self, name: &str, rel: &str, failed: Option<&anyhow::Error>) -> Result<()> {
        let db = self.db();
        let mut intent = db.state(&intent_key(name))?.context("the intent is gone")?;
        intent["items"].as_array_mut().context("a pull intent without items")?.retain(|i| i != rel);
        match failed {
            Some(err) => {
                tracing::warn!("{name}: pull of {rel}: {err:#}");
                intent["failing_since"] = json!(intent["failing_since"].as_f64().unwrap_or_else(now));
                intent["error"] = json!(format!("{rel}: {err:#}"));
            }
            None => {
                intent["failing_since"] = Value::Null;
                intent["error"] = Value::Null;
            }
        }
        db.set_state(&intent_key(name), Some(&intent))
    }

    /// At startup: the pulls a previous server did not finish
    pub(super) fn resume_pulls(self: &Arc<Self>) -> Result<()> {
        let names = self.db().state_keys("pull:")?;
        for name in names.iter().filter_map(|k| k.strip_prefix("pull:")) {
            self.start_pull_worker(name);
        }
        Ok(())
    }

    /// Whether files of the run are being pulled or wait for it
    pub(super) fn is_pulling(&self, name: &str) -> bool {
        let working = self.pulls.working.lock().unwrap_or_else(|e| e.into_inner()).contains(name);
        working || self.pull_state(name).is_some_and(|i| i["items"].as_array().is_some_and(|a| !a.is_empty()))
    }

    /// The run's pull intent (what is to come, the last failure), for the API
    pub fn pull_state(&self, name: &str) -> Option<Value> {
        self.db().state(&intent_key(name)).ok().flatten()
    }

    /// The checkpoint entries in the run's local directory by its adapter's rule: pulled ones of a run elsewhere
    pub(super) async fn local_entries(&self, e: &Experiment, rule: &Checkpoints) -> Vec<Ckpt> {
        let (rule, run) = (rule.clone(), e.run_dir.clone());
        let listed = tokio::task::spawn_blocking(move || run.map(|r| rule.list(Path::new(&r))).unwrap_or_default());
        listed.await.unwrap_or_default()
    }

    /// Whether the run lives elsewhere, so that its files come by a pull
    pub(super) fn runs_elsewhere(&self, e: &Experiment) -> bool {
        matches!(self.run_of(e), Ok(Some((x, _))) if !x.runs_here()) || (Handle::of(e).is_some() && self.run_of(e).is_err())
    }

    /// Each entry of the run with where it is: `local` (here only), `remote` (on its host only, or the local copy
    /// differs) or `both`; the host's entries from the read's listing (`App::listing`)
    pub async fn checkpoint_places(self: &Arc<Self>, e: &Experiment) -> Result<Vec<(Ckpt, &'static str)>> {
        if !self.runs_elsewhere(e) {
            return Ok(self.listing(e).await.entries()?.into_iter().map(|c| (c, "local")).collect());
        }
        let local = self.local_entries(e, &self.adapter_of(e)?.checkpoints).await;
        // The host removed or not answering: the pulled copies alone, or why there is nothing when none is here
        let listed = match self.run_of(e) {
            Ok(_) => self.listing(e).await.entries(),
            Err(err) => Err(err),
        };
        let remote = match listed {
            Ok(remote) => remote,
            Err(err) if local.is_empty() => return Err(err),
            Err(_) => vec![],
        };
        let mut places: Vec<(Ckpt, &str)> = remote
            .into_iter()
            .map(|r| {
                let both = local.iter().any(|l| same(l, &r));
                (r, if both { "both" } else { "remote" })
            })
            .collect();
        let here_only: Vec<Ckpt> = local.into_iter().filter(|l| !places.iter().any(|(r, _)| r.rel == l.rel)).collect();
        places.extend(here_only.into_iter().map(|l| (l, "local")));
        places.sort_by(|a, b| a.0.rel.cmp(&b.0.rel));
        Ok(places)
    }

    /// Policy `new`, after a running run's listing: each complete entry (the adapter says so, a file: unchanged since
    /// the last listing) that is not here yet. The rolling one only for a run that recovers by itself: a lost machine
    /// takes everything since the newest checkpoint here with it
    pub(super) async fn pull_new(self: &Arc<Self>, e: &Experiment, remote: &[Ckpt]) {
        if PullPolicy::of(&e.options).unwrap_or_default() != PullPolicy::New || !self.runs_elsewhere(e) {
            return;
        }
        let Ok(Adapter { checkpoints: rule, .. }) = self.adapter_of(e) else { return };
        let before = self.pulls.seen.lock().unwrap().insert(e.name.clone(), remote.to_vec()).unwrap_or_default();
        let local = self.local_entries(e, &rule).await;
        let recovers = recovers(e);
        let ready = |c: &&Ckpt| c.complete && (rule.complete.is_some() || before.iter().any(|b| same(b, c)));
        let items: Vec<String> = remote
            .iter()
            .filter(ready)
            .filter(|c| (recovers || !rolling(&rule, c)) && !local.iter().any(|l| same(l, c)))
            .map(|c| c.rel.clone())
            .collect();
        if let Err(err) = self.queue_pull(&e.name, &items) {
            tracing::error!("{}: pull of new checkpoints: {err:#}", e.name);
        }
    }

    /// A run that ended: whether finalize waits for its pull of `last` and `best`, of a run that recovers by itself
    /// all complete ones with the rolling one (queued here). It does not under
    /// policy `none`, once they are here, or after its transfers failed for `FINAL_SYNC_BOUND` in a row
    pub(super) async fn pulling_at_end(self: &Arc<Self>, e: &Experiment) -> bool {
        self.pulls.seen.lock().unwrap().remove(&e.name);
        if PullPolicy::of(&e.options).unwrap_or_default() == PullPolicy::None || !self.runs_elsewhere(e) {
            return false;
        }
        // What there is to pull needs this tick's listing (`poll_all` lists an ended run): none or a failed one (a
        // host that does not answer, a server just started) holds the run until one succeeds, at most the bound
        let listing = self.cached_listing(&e.name);
        if listing.listed_at.is_none() || listing.error.is_some() {
            let since = *self.pulls.unlisted.lock().unwrap().entry(e.name.clone()).or_insert_with(now);
            if now() - since >= super::runs::FINAL_SYNC_BOUND {
                tracing::warn!("{}: its checkpoints could not be listed for {:.0} s; finished without pulling them", e.name, super::runs::FINAL_SYNC_BOUND);
                self.pulls.unlisted.lock().unwrap().remove(&e.name);
                return false;
            }
            let why = listing.error.as_deref().unwrap_or("not listed yet");
            let note = format!("finishing: listing the checkpoints to pull ({why})");
            if e.error.as_deref() != Some(note.as_str()) {
                let _ = self.db().update(&e.name, &[("error", s(note))]);
            }
            return true;
        }
        self.pulls.unlisted.lock().unwrap().remove(&e.name);
        // Listed just now, so its adapter was read
        let Ok(Adapter { checkpoints: rule, .. }) = self.adapter_of(e) else { return false };
        let remote = listing.entries;
        let local = self.local_entries(e, &rule).await;
        // With the rolling one a run stopped by hand resumes where it ended, also after its machine is gone
        let which: &[&str] = if recovers(e) { &["all"] } else { &["last", "best"] };
        let wanted = which.iter().flat_map(|w| select(&rule, &remote, w).unwrap_or_default());
        let missing: Vec<String> = wanted.filter(|rel| !local.iter().any(|l| remote.iter().any(|r| r.rel == *rel && same(l, r)))).collect();
        if missing.is_empty() {
            return false;
        }
        let failing = self.pull_state(&e.name).and_then(|i| i["failing_since"].as_f64());
        if failing.is_some_and(|t| now() - t >= super::runs::FINAL_SYNC_BOUND) {
            tracing::warn!("{}: its pull of {} failed for {:.0} s; finished without", e.name, missing.join(", "), super::runs::FINAL_SYNC_BOUND);
            return false;
        }
        let note = format!("finishing: pulling {}", missing.join(", "));
        if e.error.as_deref() != Some(note.as_str()) {
            let _ = self.db().update(&e.name, &[("error", s(note))]);
        }
        if let Err(err) = self.queue_pull(&e.name, &missing) {
            tracing::error!("{}: pull at the end: {err:#}", e.name);
        }
        true
    }
}

/// A run's worker: its mark goes when the worker ends, also if it panics (None: removed by `next_or_leave` already,
/// and maybe set again by the next worker)
struct Working {
    app: Arc<App>,
    name: Option<String>,
}

impl Drop for Working {
    fn drop(&mut self) {
        if let Some(name) = &self.name {
            self.app.pulls.working.lock().unwrap_or_else(|e| e.into_inner()).remove(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn ckpt(rel: &str, step: u64) -> Ckpt {
        Ckpt { rel: rel.into(), bytes: 1, mtime: step as f64 * 10.0, step: Some(step), complete: true }
    }

    /// `last` is the newest but the rolling one, `best` the other kept ones; an unknown path is refused
    #[test]
    fn last_best_and_all_of_a_lightning_run() {
        let rule = Checkpoints { rolling: Some("rolling.ckpt".into()), ..crate::adapter::Adapter::defaults(Default::default()).checkpoints };
        let entries = [ckpt("v/19-18700.ckpt", 1), ckpt("v/last.ckpt", 2), ckpt("v/rolling.ckpt", 3)];
        assert_eq!(select(&rule, &entries, "last").unwrap(), ["v/last.ckpt"]);
        assert_eq!(select(&rule, &entries, "best").unwrap(), ["v/19-18700.ckpt"]);
        assert_eq!(select(&rule, &entries, "all").unwrap().len(), 3);
        assert_eq!(select(&rule, &entries, "v/rolling.ckpt").unwrap(), ["v/rolling.ckpt"], "asked for by its path");
        assert!(select(&rule, &entries, "v/nope.ckpt").is_err());
        assert!(select(&rule, &[], "last").is_err() && select(&rule, &[], "best").unwrap().is_empty());
    }

    /// Where a worker that found nothing more leaves (once, for the test below): it says so and waits to go on
    static LEAVING: Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>> = Mutex::new(None);

    pub(super) fn pause_while_leaving() {
        let hook = LEAVING.lock().unwrap().take();
        if let Some((leaving, go_on)) = hook {
            leaving.send(()).unwrap();
            go_on.recv().unwrap();
        }
    }

    /// An entry queued while the run's worker leaves is not stranded: the leaving worker or a new one takes it. The
    /// worker is held at the point where it found nothing more, the entry queued then. Its transfers fail at once (the
    /// run never ran), which ends an entry as well
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pull_queued_while_its_worker_leaves_is_worked_off() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = crate::settings::Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        let app = App::new(s).unwrap();
        app.db().insert_managed("g/a", "c.yaml", "", None, "main", "exp/a", "/w", "/r", &json!({})).unwrap();
        let ((leaving, at_leave), (go_on, wait)) = (mpsc::channel(), mpsc::channel());
        *LEAVING.lock().unwrap() = Some((leaving, wait));
        app.queue_pull("g/a", &["ckpt/first".into()]).unwrap();
        tokio::task::spawn_blocking(move || at_leave.recv_timeout(Duration::from_secs(10))).await.unwrap().unwrap();
        // The second request may wait for the worker's mark: from a thread of its own
        let second = std::thread::spawn({
            let (app, rt) = (app.clone(), tokio::runtime::Handle::current());
            move || rt.block_on(async { app.queue_pull("g/a", &["ckpt/second".into()]).unwrap() })
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        go_on.send(()).unwrap();
        tokio::task::spawn_blocking(move || second.join().unwrap()).await.unwrap();
        let drained = async {
            while app.pull_state("g/a").is_some_and(|i| !i["items"].as_array().unwrap().is_empty()) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let stranded = tokio::time::timeout(Duration::from_secs(5), drained).await.is_err();
        assert!(!stranded, "stranded: {:?}", app.pull_state("g/a"));
    }

    #[test]
    fn pull_policies() {
        assert_eq!(PullPolicy::of(&json!({})).unwrap(), PullPolicy::New);
        assert_eq!(PullPolicy::of(&json!({"ckpt_pull": "end"})).unwrap(), PullPolicy::End);
        assert!(PullPolicy::of(&json!({"ckpt_pull": "always"})).is_err());
    }
}
