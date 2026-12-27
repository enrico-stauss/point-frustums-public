//! The checkpoint entries of runs, listed by their executors and cached per run, so that a read of the API never waits
//! on an executor: a host may be slow or gone. The monitor tick lists active runs after their sync (and once more when
//! they ended); a read takes a fresh listing as it is (an active run's: two ticks; an ended run's: `listing_ttl`), else
//! lists on demand (one listing per run at a time), waits for it at most `LISTING_WAIT` and else answers with the
//! cached entries and their age. Actions (resume, a checkpoint job) list afresh and wait, since they act on what they
//! find; where expmgr changes a run's checkpoints itself (resume, restart, delete) it forgets the listing

use std::time::Duration;

use tokio::sync::watch;

use super::*;
use crate::executor::Ckpt;

/// How long a read waits for a listing before it answers with the cached one
const LISTING_WAIT: Duration = Duration::from_secs(5);

/// A run's checkpoint entries as its executor last listed them
#[derive(Clone, Debug, Default)]
pub struct Listing {
    pub entries: Vec<Ckpt>,
    /// When the listing of `entries` started (unix seconds); None: never listed
    pub listed_at: Option<f64>,
    /// Why the latest listing failed, if it did (`entries` are then from before)
    pub error: Option<String>,
}

impl Listing {
    /// The entries, or the error if there are none to show because no listing succeeded yet
    pub fn entries(self) -> Result<Vec<Ckpt>> {
        match (self.listed_at, self.error) {
            (None, Some(err)) => Err(anyhow::anyhow!(err)),
            _ => Ok(self.entries),
        }
    }
}

#[derive(Default)]
pub(super) struct CkptCache {
    listings: Mutex<HashMap<String, Listing>>,
    /// Listings in flight per run: true once done
    inflight: Mutex<HashMap<String, watch::Receiver<bool>>>,
}

impl App {
    /// The checkpoint entries of an experiment's run, from its executor; a run no executor started has only its local
    /// directory. Waits for the executor; the result is cached for reads
    pub async fn checkpoints(&self, e: &Experiment) -> Result<Vec<Ckpt>> {
        let started = now();
        let listed = self.list_checkpoints(e).await;
        self.store_listing(&e.name, started, &listed);
        listed
    }

    async fn list_checkpoints(&self, e: &Experiment) -> Result<Vec<Ckpt>> {
        let rule = self.adapter_of(e)?.checkpoints;
        match self.run_of(e)? {
            Some((x, h)) => x.checkpoints(&h, &rule).await,
            None => {
                let Some(run) = e.run_dir.clone() else { return Ok(vec![]) };
                Ok(tokio::task::spawn_blocking(move || rule.list(Path::new(&run))).await?)
            }
        }
    }

    /// Keep a listing unless a later one is stored already (two listings may end out of order)
    fn store_listing(&self, name: &str, started: f64, listed: &Result<Vec<Ckpt>>) {
        let mut cache = self.ckpts.listings.lock().unwrap();
        let l = cache.entry(name.to_string()).or_default();
        if l.listed_at.is_some_and(|t| t > started) {
            return;
        }
        match listed {
            Ok(entries) => *l = Listing { entries: entries.clone(), listed_at: Some(started), error: None },
            Err(err) => l.error = Some(format!("{err:#}")),
        }
    }

    /// The cached listing of a run, without asking its executor
    pub(super) fn cached_listing(&self, name: &str) -> Listing {
        self.ckpts.listings.lock().unwrap().get(name).cloned().unwrap_or_default()
    }

    /// Forget a run's listing: expmgr changed its checkpoints (resume, restart, delete)
    pub(super) fn forget_checkpoints(&self, name: &str) {
        self.ckpts.listings.lock().unwrap().remove(name);
    }

    /// The checkpoint entries for a read: the cached ones while fresh (an active run's: listed by the tick in the last
    /// two ticks; an ended run's: within `listing_ttl`), else listed on demand, waited for at most `LISTING_WAIT`;
    /// past that, the cached entries with their age (the listing goes on and fills the cache for the next read)
    pub async fn listing(self: &Arc<Self>, e: &Experiment) -> Listing {
        let cached = self.cached_listing(&e.name);
        let ttl = if e.status.active() { 2.0 * self.settings.tick.as_secs_f64() } else { self.settings.listing_ttl.as_secs_f64() };
        if cached.listed_at.is_some_and(|t| now() - t < ttl) && cached.error.is_none() {
            return cached;
        }
        let mut done = self.list_in_background(e);
        let _ = tokio::time::timeout(LISTING_WAIT, done.wait_for(|d| *d)).await;
        self.cached_listing(&e.name)
    }

    /// The newest complete checkpoint entry for a read (see `listing`, whose error says why an adapter is not read)
    pub async fn newest_listed(self: &Arc<Self>, e: &Experiment) -> (Option<Ckpt>, Listing) {
        let l = self.listing(e).await;
        (self.adapter_of(e).ok().and_then(|a| a.checkpoints.newest(l.entries.clone())), l)
    }

    /// Start a listing of the run unless one is in flight; the receiver turns true when it is done
    fn list_in_background(self: &Arc<Self>, e: &Experiment) -> watch::Receiver<bool> {
        let mut inflight = self.ckpts.inflight.lock().unwrap();
        if let Some(rx) = inflight.get(&e.name) {
            return rx.clone();
        }
        let (tx, rx) = watch::channel(false);
        inflight.insert(e.name.clone(), rx.clone());
        let (app, e) = (self.clone(), e.clone());
        tokio::spawn(async move {
            // Cleared also if the listing panics, so that the run is listed again by the next read
            let _inflight = Inflight { app: app.clone(), name: e.name.clone() };
            let _ = app.checkpoints(&e).await;
            let _ = tx.send(true);
        });
        rx
    }

    /// The newest complete checkpoint entry of an experiment's run, listed afresh
    pub async fn newest_checkpoint(&self, e: &Experiment) -> Result<Option<Ckpt>> {
        Ok(self.adapter_of(e)?.checkpoints.newest(self.checkpoints(e).await?))
    }

    /// The checkpoint a resume continues on the run's executor: the newest there. A machine that lost the run directory
    /// (a colab runtime that was stopped, or a new one) gets the newest one pulled here, which prepare uploads
    pub(super) async fn newest_to_resume(&self, e: &Experiment) -> Result<Option<Ckpt>> {
        let gone = match self.run_of(e)? {
            Some((x, _)) => x.waiting().await.is_some_and(|w| w.startable),
            None => false,
        };
        let there = if gone { None } else { self.newest_checkpoint(e).await? };
        let rule = self.adapter_of(e)?.checkpoints;
        match there {
            Some(c) => Ok(Some(c)),
            None => Ok(rule.newest(self.local_entries(e, &rule).await)),
        }
    }

    /// A complete checkpoint entry of the run as a local path (fetched by its executor if it lies elsewhere). `rel` is
    /// checked before anything is fetched: a relative path without `..`, inside the run directory. If the run's host does
    /// not have it anymore (a colab runtime that was stopped) or does not answer, the copy pulled here counts, as in the
    /// checkpoint list (`checkpoint_places`)
    pub async fn fetch_checkpoint(&self, e: &Experiment, rel: &str) -> Result<PathBuf> {
        ensure_inside(rel).with_context(|| format!("the checkpoint {rel:?} of {}", e.name))?;
        let run_dir = e.run_path()?;
        let rule = self.adapter_of(e)?.checkpoints;
        let listed = self.checkpoints(e).await;
        let there = listed.as_ref().is_ok_and(|l| l.iter().any(|c| c.rel == rel));
        if !there && self.runs_elsewhere(e) && self.local_entries(e, &rule).await.iter().any(|c| c.rel == rel && c.complete) {
            return Ok(run_dir.join(rel));
        }
        let entry = listed?.into_iter().find(|c| c.rel == rel).with_context(|| {
            format!("{rel} is not a checkpoint of {} by the adapter's rule ([adapter.checkpoints]); pick one of \
                     GET /api/experiments/{}/checkpoints", e.name, e.name)
        })?;
        ensure!(entry.complete, "the checkpoint {rel} of {} is not complete yet; wait until it is written", e.name);
        match self.run_of(e)? {
            Some((x, h)) => x.fetch(&h, rel, &run_dir).await,
            None => Ok(run_dir.join(rel)),
        }
    }
}

/// A listing in flight: its entry goes when the listing ends, also if it panics
struct Inflight {
    app: Arc<App>,
    name: String,
}

impl Drop for Inflight {
    fn drop(&mut self) {
        self.app.ckpts.inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.name);
    }
}

/// A path relative to the run directory that stays inside it: not empty, not absolute, no `..`
fn ensure_inside(rel: &str) -> Result<()> {
    use std::path::Component;
    ensure!(!rel.is_empty(), "is empty: name an entry of the run's checkpoint list");
    let ok = Path::new(rel).components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    ensure!(ok, "must be relative to the run directory, without `..`: pick one of the run's checkpoint list");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_paths_stay_inside_the_run() {
        for ok in ["last.ckpt", "lightning_logs/version_0/checkpoints/last.ckpt", "remote/5", "./a.ckpt"] {
            assert!(ensure_inside(ok).is_ok(), "{ok}");
        }
        for bad in ["", "/etc/passwd", "../other/run/last.ckpt", "a/../../b", "a/..", "//x"] {
            assert!(ensure_inside(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_later_listing_is_not_replaced_by_an_earlier_one() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = crate::settings::Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        let app = App::new(s).unwrap();
        let ckpt = |rel: &str| Ckpt { rel: rel.into(), bytes: 1, mtime: 1.0, step: None, complete: true };
        app.store_listing("g/a", 2.0, &Ok(vec![ckpt("new")]));
        app.store_listing("g/a", 1.0, &Ok(vec![ckpt("old")]));
        app.store_listing("g/a", 1.5, &Err(anyhow::anyhow!("late failure")));
        let l = app.cached_listing("g/a");
        assert_eq!((l.entries[0].rel.as_str(), l.listed_at, l.error), ("new", Some(2.0), None));
        app.store_listing("g/a", 3.0, &Err(anyhow::anyhow!("host down")));
        let l = app.cached_listing("g/a");
        assert_eq!((l.entries.len(), l.error.as_deref()), (1, Some("host down")), "kept, with the reason");
        assert!(l.entries().is_ok());
        let none = Listing { error: Some("no executor".into()), ..Default::default() };
        assert!(none.entries().is_err(), "nothing listed yet: the error");
    }
}
