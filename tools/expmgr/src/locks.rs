//! Locks and the disk check of jobs: a job may not write what a training or another job reads or writes, and does not
//! start without the space it says it needs.
//!
//! - Locations: an absolute local path, `s3://bucket/prefix` or `ssh://<alias>/<abs path>`. Two overlap when one lies
//!   inside the other: local paths after normalising (the existing part canonicalised, so `/tmp` is `/private/tmp`),
//!   URIs by path component within the same scheme and host. Across schemes nothing overlaps.
//! - L1: a job's writes may not overlap what another started job reads or writes, nor its reads what one writes.
//! - L2: a job's writes may not overlap a location in the resolved config (or a file linked into the worktree) of an
//!   experiment that is queued, preparing, running or stopping. Absolute paths, `s3://` and `ssh://` URIs count under
//!   any key; relative paths under path-like keys (`*_root`, `*_dir`, `*_path` except `class_path`, ...), explicit
//!   `./`/`../`/`~/` paths, or existing slash-separated paths resolve against the repository root.
//! - L3: a job that writes does not start while a training outside of expmgr runs (what it reads is unknown).
//! - L4 (the scheduler, `App::queue_gate`): the queue head does not start while a started job writes what it reads.
//! - Disk: per filesystem, the job's needs plus the reservations of the started jobs plus `[locks].disk_margin_gb` must
//!   fit in the free space.
//!
//! A job that a lock holds waits (and starts when the holder ends); one without the space, or with a location that is
//! none, fails.

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use serde_json::{Value, json};

use crate::app::App;
use crate::db::{Experiment, Status};
use crate::jobs::{CheckResult, DiskNeed, Gate, JobSpec, PreStartHook};
use crate::procs;

/// Where a job or a training reads or writes
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Location {
    /// Absolute and normalised; its existing part canonicalised
    Local(PathBuf),
    /// `s3://bucket/prefix`, `ssh://alias/path`: opaque keys
    Remote { scheme: String, host: String, path: Vec<String> },
}

impl Location {
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() || s.contains('\n') {
            return None;
        }
        for scheme in ["s3", "ssh"] {
            if let Some(rest) = s.strip_prefix(scheme).and_then(|r| r.strip_prefix("://")) {
                let mut parts = rest.split('/').filter(|p| !p.is_empty() && *p != ".");
                let host = parts.next()?.to_string();
                return Some(Location::Remote { scheme: scheme.into(), host, path: parts.map(String::from).collect() });
            }
        }
        let p = Path::new(s);
        p.is_absolute().then(|| Location::Local(canonical(p)))
    }

    /// Like `parse`, also resolving a relative local path (or `~/...`) against `base`
    pub fn parse_in(s: &str, base: &Path) -> Option<Self> {
        if let Some(loc) = Self::parse(s) {
            return Some(loc);
        }
        let s = s.trim();
        if s.is_empty() || s.contains('\n') || s.contains("://") {
            return None;
        }
        let p = if let Some(rest) = s.strip_prefix("~/") {
            PathBuf::from(std::env::var_os("HOME")?).join(rest)
        } else {
            base.join(s)
        };
        p.is_absolute().then(|| Location::Local(canonical(&p)))
    }

    /// One lies inside the other, or they are the same
    pub fn overlaps(&self, other: &Self) -> bool {
        match (self, other) {
            (Location::Local(a), Location::Local(b)) => a.starts_with(b) || b.starts_with(a),
            (Location::Remote { scheme: s1, host: h1, path: p1 }, Location::Remote { scheme: s2, host: h2, path: p2 }) => {
                s1 == s2 && h1 == h2 && (p1.starts_with(p2) || p2.starts_with(p1))
            }
            _ => false,
        }
    }

    /// The root directory overlaps everything: a config that names it (a default, a separator) locks nothing
    fn is_root(&self) -> bool {
        matches!(self, Location::Local(p) if p.parent().is_none())
    }
}

/// `..` and `.` resolved lexically, then the longest existing ancestor canonicalised: a location that does not exist yet
/// (a job's output) compares like one that does
fn canonical(p: &Path) -> PathBuf {
    let mut lexical = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                lexical.pop();
            }
            Component::CurDir => {}
            c => lexical.push(c),
        }
    }
    let mut rest = vec![];
    let mut base = lexical.as_path();
    loop {
        if let Ok(real) = base.canonicalize() {
            return rest.iter().rev().fold(real, |acc, c| acc.join(c));
        }
        match (base.parent(), base.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                base = parent;
            }
            _ => return lexical,
        }
    }
}

/// Generic YAML keys whose string values name filesystem locations (excludes Python `class_path` and logger `sub_dir`)
fn is_path_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    if matches!(k.as_str(), "class_path" | "sub_dir") {
        return false;
    }
    matches!(
        k.as_str(),
        "path" | "paths" | "dir" | "dirs" | "root" | "roots" | "dirpath" | "uri" | "uris" | "location" | "locations"
    ) || ["_root", "_roots", "_dir", "_dirs", "_path", "_paths", "_uri", "_uris", "_location", "_locations"]
        .iter()
        .any(|suffix| k.ends_with(suffix))
}

/// Whether a non-absolute YAML string is a relative path rather than a metric tag (`Metric/NDS/val`) or identifier
fn is_relative_location(key: Option<&str>, s: &str, base: &Path) -> bool {
    let s = s.trim();
    if s.is_empty() || s.contains('\n') || s.contains("://") {
        return false;
    }
    if s.starts_with("./") || s.starts_with("../") || s.starts_with("~/") {
        return true;
    }
    if key.is_some_and(is_path_key) {
        return true;
    }
    // Under any other key (e.g. a map of dataset versions to directories): a slash-separated path that exists on disk
    s.contains('/') && base.join(s).exists()
}

/// The locations a config names: every absolute path, `s3://` or `ssh://` URI, plus relative path locations resolved
/// against `base` (canonicalised; `.` and ancestors of `base` are ignored so they never lock the whole repository)
pub fn locations_in(text: &str, base: &Path) -> Vec<String> {
    fn walk(
        v: &serde_yaml::Value,
        key: Option<&str>,
        base: &Path,
        base_canon: &Path,
        seen: &mut Vec<Location>,
        out: &mut Vec<String>,
    ) {
        match v {
            serde_yaml::Value::String(s) => {
                let (loc, rendered) = if let Some(loc) = Location::parse(s) {
                    (loc, s.trim().to_string())
                } else if is_relative_location(key, s, base) {
                    let Some(loc) = Location::parse_in(s, base) else { return };
                    let Location::Local(ref p) = loc else { return };
                    // A relative path resolving to `base` itself or an ancestor (`.`, `..`) would lock the whole repo
                    if base_canon.starts_with(p) {
                        return;
                    }
                    let rendered = p.display().to_string();
                    (loc, rendered)
                } else {
                    return;
                };
                if !loc.is_root() && !seen.contains(&loc) {
                    seen.push(loc);
                    out.push(rendered);
                }
            }
            serde_yaml::Value::Sequence(xs) => xs.iter().for_each(|x| walk(x, key, base, base_canon, seen, out)),
            serde_yaml::Value::Mapping(m) => {
                for (k, x) in m {
                    walk(x, k.as_str(), base, base_canon, seen, out);
                }
            }
            serde_yaml::Value::Tagged(t) => walk(&t.value, key, base, base_canon, seen, out),
            _ => {}
        }
    }
    let mut out = vec![];
    let mut seen = vec![];
    let base_canon = canonical(base);
    if let Ok(v) = serde_yaml::from_str::<serde_yaml::Value>(text) {
        walk(&v, None, base, &base_canon, &mut seen, &mut out);
    }
    out
}

/// Who holds a location
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Holder {
    Experiment(String),
    /// A started job: its id and kind
    Job(i64, String),
    /// A training outside of expmgr: its pid
    External(i64),
}

/// A lock that holds a job: who, and which of its locations (`access`: reads or writes)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Blocker {
    #[serde(flatten)]
    pub holder: Holder,
    pub location: String,
    pub access: &'static str,
}

impl std::fmt::Display for Blocker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.holder {
            Holder::Experiment(name) => write!(f, "experiment {name} reads {}", self.location),
            Holder::Job(id, kind) => write!(f, "job {id} ({kind}) {} {}", self.access, self.location),
            Holder::External(pid) => write!(f, "training {pid} outside of expmgr (what it reads is unknown)"),
        }
    }
}

/// What another job or a training reads and writes
pub struct Holding {
    pub holder: Holder,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

/// L1 and L2: the locks that hold a job reading `reads` and writing `writes` (locations that are none are ignored here;
/// see `invalid`)
pub fn blockers(reads: &[String], writes: &[String], others: &[Holding]) -> Vec<Blocker> {
    let parse = |xs: &[String]| xs.iter().filter_map(|x| Location::parse(x)).collect::<Vec<_>>();
    let (reads, writes) = (parse(reads), parse(writes));
    let mut out = vec![];
    for o in others {
        for (theirs, access, mine) in [(&o.writes, "writes", reads.iter().chain(&writes).collect::<Vec<_>>()), (&o.reads, "reads", writes.iter().collect())] {
            for t in theirs {
                if Location::parse(t).is_some_and(|l| mine.iter().any(|m| m.overlaps(&l))) {
                    out.push(Blocker { holder: o.holder.clone(), location: t.clone(), access });
                }
            }
        }
    }
    out
}

/// The locations of a job that are none
pub fn invalid(locations: &[String]) -> Vec<String> {
    locations
        .iter()
        .filter(|l| Location::parse(l).is_none())
        .map(|l| format!("{l:?} is not a location (an absolute path, s3:// or ssh://)"))
        .collect()
}

/// The space of one filesystem: what the job needs, what started jobs reserved, the margin, and what is free
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DiskCheck {
    /// The first of the job's paths on this filesystem
    pub path: String,
    pub need: u64,
    pub reserved: u64,
    pub margin: u64,
    pub free: Option<u64>,
    pub ok: bool,
}

impl std::fmt::Display for DiskCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
        let free = self.free.map_or("unknown".into(), gb);
        write!(f, "{}: needs {} + {} reserved by running jobs + {} margin, {free} free", self.path, gb(self.need), gb(self.reserved), gb(self.margin))
    }
}

/// The filesystem of a local path (of its longest existing ancestor) and that ancestor
fn filesystem(path: &str) -> Option<(u64, PathBuf)> {
    let Some(Location::Local(p)) = Location::parse(path) else { return None };
    let base = p.ancestors().find(|a| a.exists())?.to_path_buf();
    Some((std::fs::metadata(&base).ok()?.dev(), base))
}

/// The disk check of a job's needs (local paths; remote ones are not checked), the started jobs' needs reserved
pub fn disk_check(needs: &[DiskNeed], reserved: &[DiskNeed], margin: u64) -> Vec<DiskCheck> {
    let mut per_fs: BTreeMap<u64, (String, PathBuf, u64)> = BTreeMap::new();
    for n in needs {
        if let Some((dev, base)) = filesystem(&n.path) {
            per_fs.entry(dev).or_insert_with(|| (n.path.clone(), base, 0)).2 += n.bytes;
        }
    }
    let mut held: BTreeMap<u64, u64> = BTreeMap::new();
    for r in reserved {
        if let Some((dev, _)) = filesystem(&r.path) {
            *held.entry(dev).or_default() += r.bytes;
        }
    }
    per_fs
        .into_iter()
        .map(|(dev, (path, base, need))| {
            let reserved = held.get(&dev).copied().unwrap_or(0);
            let free = procs::disk_free_bytes(&base);
            let ok = free.is_some_and(|f| need.saturating_add(reserved).saturating_add(margin) <= f);
            DiskCheck { path, need, reserved, margin, free, ok }
        })
        .collect()
}

/// Why a job is refused before it is queued (HTTP 409)
#[derive(Debug)]
pub struct Refused {
    pub message: String,
    pub disk: Vec<DiskCheck>,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refused {}

/// What the locks and the disk say about a job
pub struct Verdict {
    /// Locations that are none
    pub errors: Vec<String>,
    pub blocked_by: Vec<Blocker>,
    pub disk: Vec<DiskCheck>,
}

impl Verdict {
    fn disk_errors(&self) -> Vec<String> {
        self.disk.iter().filter(|d| !d.ok).map(|d| format!("not enough disk space: {d}")).collect()
    }
}

/// The locks as a pre-start hook: a lock holds the job, a missing location or missing space fails it
pub fn hook(app: &Arc<App>) -> PreStartHook {
    let app = Arc::downgrade(app);
    Arc::new(move |spec, others| {
        let Some(app) = app.upgrade() else { return Gate::Go };
        let v = app.lock_verdict(spec, others);
        if !v.errors.is_empty() {
            return Gate::Fail(v.errors.join("; "));
        }
        // A holder's reservation may be what is missing: wait for it first
        if !v.blocked_by.is_empty() {
            return Gate::Wait(v.blocked_by.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "));
        }
        let disk = v.disk_errors();
        if !disk.is_empty() {
            return Gate::Fail(disk.join("; "));
        }
        Gate::Go
    })
}

impl App {
    /// The locations an experiment's training reads: its resolved config and the files linked into its worktree
    /// (machine-local data roots)
    pub fn experiment_reads(&self, e: &Experiment) -> Vec<String> {
        let Ok(config) = self.config_path(e) else { return vec![] };
        let mut texts: Vec<String> = std::fs::read_to_string(&config).into_iter().collect();
        if let Some(worktree) = e.worktree.as_deref() {
            for link in &self.manifest().worktree.link {
                texts.extend(std::fs::read_to_string(Path::new(worktree).join(link)));
            }
        }
        let mut seen = vec![];
        let mut out = vec![];
        for l in texts.iter().flat_map(|t| locations_in(t, &self.settings.repo)) {
            if let Some(loc) = Location::parse(&l) {
                if !seen.contains(&loc) {
                    seen.push(loc);
                    out.push(l);
                }
            }
        }
        out
    }

    /// The experiments the locks consider (queued or active) with what they read
    fn experiment_holdings(&self) -> Vec<Holding> {
        let Ok(all) = self.db().list(true) else { return vec![] };
        all.into_iter()
            .filter(|e| e.kind == "managed" && (e.status.active() || e.status == Status::Queued))
            .map(|e| Holding { reads: self.experiment_reads(&e), writes: vec![], holder: Holder::Experiment(e.name) })
            .collect()
    }

    /// L1 to L3 and the disk check for a job, against the other started jobs (`others`: id and spec)
    pub fn lock_verdict(&self, spec: &JobSpec, others: &[(i64, JobSpec)]) -> Verdict {
        let mut errors = invalid(&spec.reads);
        errors.extend(invalid(&spec.writes));
        let mut holdings: Vec<Holding> = others
            .iter()
            .map(|(id, o)| Holding { holder: Holder::Job(*id, o.kind.clone()), reads: o.reads.clone(), writes: o.writes.clone() })
            .collect();
        let mut blocked_by = vec![];
        if !spec.writes.is_empty() {
            holdings.extend(self.experiment_holdings());
            if self.settings.block_on_external {
                blocked_by.extend(
                    self.external_processes().into_iter().map(|p| Blocker { holder: Holder::External(p.pid), location: String::new(), access: "reads" }),
                );
            }
        }
        blocked_by.splice(0..0, blockers(&spec.reads, &spec.writes, &holdings));
        let margin = (self.manifest().locks.disk_margin_gb * 1e9) as u64;
        let reserved: Vec<DiskNeed> = others.iter().flat_map(|(_, o)| o.disk.clone()).collect();
        Verdict { errors, blocked_by, disk: disk_check(&spec.disk, &reserved, margin) }
    }

    /// Before a job is queued: its locations must be locations and its needs must fit now (locks only make it wait)
    pub fn refuse_job(&self, spec: &JobSpec) -> anyhow::Result<()> {
        let v = self.lock_verdict(spec, &self.active_jobs(-1)?);
        anyhow::ensure!(v.errors.is_empty(), "{}", v.errors.join("; "));
        let disk = v.disk_errors();
        if !disk.is_empty() {
            return Err(Refused { message: disk.join("; "), disk: v.disk }.into());
        }
        Ok(())
    }

    /// A check result with the verdict of the locks (`blocked_by`: it would wait for them) and the disk
    /// (`disk_check`); missing space or a location that is none make it not ok
    pub fn check_with_locks(&self, r: CheckResult) -> anyhow::Result<Value> {
        let mut v = json!(r);
        if !r.ok {
            return Ok(v);
        }
        let spec = JobSpec { reads: r.reads, writes: r.writes, disk: r.disk, ..Default::default() };
        let verdict = self.lock_verdict(&spec, &self.active_jobs(-1)?);
        let mut errors = verdict.errors.clone();
        errors.extend(verdict.disk_errors());
        if !errors.is_empty() {
            v["ok"] = json!(false);
            v["errors"].as_array_mut().expect("errors").extend(errors.into_iter().map(Value::from));
        }
        v["blocked_by"] = json!(verdict.blocked_by.iter().map(|b| {
            let mut x = json!(b);
            x["reason"] = json!(b.to_string());
            x
        }).collect::<Vec<_>>());
        v["disk_check"] = json!(verdict.disk);
        Ok(v)
    }

    /// L4: why the queue head waits (a started job writes what it reads), if it does
    pub fn queue_gate(&self, e: &Experiment) -> Option<String> {
        let reads = self.experiment_reads(e);
        // Unknown which jobs hold what (a DB error): wait, rather than start while a job may write the data
        let jobs = match self.active_jobs(-1) {
            Ok(jobs) => jobs,
            Err(err) => return Some(format!("waiting: the jobs could not be read ({err:#})")),
        };
        let holdings: Vec<Holding> =
            jobs.into_iter().map(|(id, o)| Holding { holder: Holder::Job(id, o.kind), reads: vec![], writes: o.writes }).collect();
        let b = blockers(&reads, &[], &holdings);
        (!b.is_empty()).then(|| format!("waiting for {}", b.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loc(s: &str) -> Location {
        Location::parse(s).unwrap_or_else(|| panic!("{s}"))
    }

    #[test]
    fn locations_overlap_by_prefix_within_scheme_and_host() {
        assert!(loc("/data/litdata").overlaps(&loc("/data/litdata/")));
        assert!(loc("/data/litdata").overlaps(&loc("/data/litdata/part-4")));
        assert!(loc("/data/litdata/part-4").overlaps(&loc("/data")));
        assert!(!loc("/data/litdata").overlaps(&loc("/data/litdata-v2")), "by component, not by character");
        assert!(loc("/data/x/../litdata/./a").overlaps(&loc("/data/litdata")));
        assert!(!loc("/data/x/../litdata").overlaps(&loc("/data/x")));

        assert!(loc("s3://bucket/streams/nuscenes").overlaps(&loc("s3://bucket/streams/nuscenes/")));
        assert!(loc("s3://bucket").overlaps(&loc("s3://bucket/streams")));
        assert!(!loc("s3://bucket/streams/a").overlaps(&loc("s3://bucket/streams/ab")));
        assert!(!loc("s3://bucket/a").overlaps(&loc("s3://other/a")));
        assert!(loc("ssh://gpu1/data/a").overlaps(&loc("ssh://gpu1/data")));
        assert!(!loc("ssh://gpu1/data").overlaps(&loc("ssh://gpu2/data")), "another host");
        assert!(!loc("ssh://gpu1/data").overlaps(&loc("/data")), "another scheme");
        assert!(!loc("s3://data/x").overlaps(&loc("ssh://data/x")));

        for none in ["relative/path", "", "http://host/x", "s3://", "/a\n/b"] {
            assert!(Location::parse(none).is_none(), "{none:?}");
        }
    }

    #[test]
    fn local_paths_are_canonical_where_they_exist() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, dir.path().join("link")).unwrap();
        // Through a symlink, and below it where nothing exists yet
        let via_link = format!("{}/link/stream/part-4", dir.path().display());
        assert!(loc(&via_link).overlaps(&loc(real.to_str().unwrap())));
        assert_eq!(loc(&via_link), Location::Local(real.canonicalize().unwrap().join("stream/part-4")));
    }

    /// A resolved config of a real point-frustums training (cmp/vert32, its paths moved to /work/pf)
    const RESOLVED: &str = include_str!("../tests/data/resolved_config.yaml");

    #[test]
    fn locations_are_collected_from_a_resolved_config() {
        let base = Path::new("/work/pf");
        let found = locations_in(RESOLVED, base);
        assert_eq!(
            found,
            ["/work/pf/training_logs/experiments/cmp/vert32/run", "/work/pf/litdata/nuscenes-trainval-lidar"],
            "each once; class paths, tags (Metric/NDS/val) and sizes are no locations"
        );
        assert!(
            locations_in("a: [s3://b/p, {x: ssh://h/d}, /]\nb: !tag /tagged\nc: 3\n", base)
                == ["s3://b/p", "ssh://h/d", "/tagged"]
        );
        assert!(locations_in("not: [yaml", base).is_empty());

        // A build of part 4 into the stream the training reads waits; one into another stream does not
        let exp = [Holding { holder: Holder::Experiment("cmp/vert32".into()), reads: found, writes: vec![] }];
        let b = blockers(&["/work/pf/data/nuscenes".into()], &["/work/pf/litdata/nuscenes-trainval-lidar".into()], &exp);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].to_string(), "experiment cmp/vert32 reads /work/pf/litdata/nuscenes-trainval-lidar");
        assert_eq!(json!(b[0]), json!({"experiment": "cmp/vert32", "location": "/work/pf/litdata/nuscenes-trainval-lidar", "access": "reads"}));
        assert!(blockers(&[], &["/work/pf/litdata/nuscenes-trainval-v2".into()], &exp).is_empty());
        // Reading what a training reads is fine
        assert!(blockers(&["/work/pf/litdata/nuscenes-trainval-lidar".into()], &[], &exp).is_empty());
    }

    #[test]
    fn relative_streaming_data_root_locks_against_absolute_job_write() {
        let base = Path::new("/work/pf");
        let rel = RESOLVED.replace("/work/pf/litdata/nuscenes-trainval-lidar", "litdata/nuscenes-trainval-lidar");
        let found = locations_in(&rel, base);
        assert_eq!(
            found,
            ["/work/pf/training_logs/experiments/cmp/vert32/run", "/work/pf/litdata/nuscenes-trainval-lidar"]
        );
        let exp = [Holding { holder: Holder::Experiment("cmp/vert32".into()), reads: found, writes: vec![] }];
        let b = blockers(&[], &["/work/pf/litdata/nuscenes-trainval-lidar".into()], &exp);
        assert_eq!(b.len(), 1, "relative streaming_data_root must lock against absolute job write");
        assert_eq!(b[0].to_string(), "experiment cmp/vert32 reads /work/pf/litdata/nuscenes-trainval-lidar");
    }

    #[test]
    fn relative_locations_normalise_and_ignore_non_paths() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(repo.join("litdata/stream")).unwrap();
        std::fs::create_dir_all(repo.join("test")).unwrap();
        std::os::unix::fs::symlink(repo.join("litdata/stream"), repo.join("litdata/link")).unwrap();

        let yaml = format!(
            concat!(
                "streaming_data_root: litdata/./foo/../stream\n",
                "data_root: {}/litdata/link\n",
                "other_dir: ../shared/ds\n",
                "data_roots: [litdata/other, ./rel/dir]\n",
                "NuScenes:\n  v1.0-trainval: litdata/stream\n",
                "monitor: Metric/NDS/val\n",
                "class_path: point_frustums.models.PointFrustums\n",
                "version: v1.0-mini\n",
                "coos: LIDAR_TOP\n",
                "predict_split: test\n",
                "sub_dir: v1\n",
                "url_uri: https://example.com/a/b\n",
                "bad_root: .\n",
                "parent_root: ..\n",
                "escape_root: a/..\n",
            ),
            repo.display()
        );
        let found = locations_in(&yaml, dir.path());
        assert_eq!(
            found,
            [
                repo.join("litdata/stream").display().to_string(),
                repo.parent().unwrap().join("shared/ds").display().to_string(),
                repo.join("litdata/other").display().to_string(),
                repo.join("rel/dir").display().to_string(),
            ]
        );
        // Existing slash-separated path under an arbitrary key (e.g. .data-root.yaml or ToyData.stream)
        let custom = "stream: litdata/stream\nmissing: litdata/not-there\nsingle: test\n";
        assert_eq!(locations_in(custom, dir.path()), [repo.join("litdata/stream").display().to_string()]);
        // parse_in rejects non-s3/ssh URLs and relative bases
        assert!(Location::parse_in("https://example.com/x", &repo).is_none());
        assert!(Location::parse_in("litdata/stream", Path::new("rel-base")).is_none());
        assert_eq!(
            Location::parse_in("litdata/link/part-1", dir.path()),
            Some(Location::Local(repo.join("litdata/stream/part-1")))
        );
    }

    #[test]
    fn jobs_lock_each_other() {
        let sync = [Holding { holder: Holder::Job(7, "stream.sync".into()), reads: vec!["/l/stream".into()], writes: vec!["s3://b/stream".into()] }];
        // Writing what it reads, reading what it writes, writing what it writes
        assert_eq!(blockers(&[], &["/l/stream/x".into()], &sync)[0].to_string(), "job 7 (stream.sync) reads /l/stream");
        assert_eq!(blockers(&["s3://b/stream".into()], &[], &sync)[0].to_string(), "job 7 (stream.sync) writes s3://b/stream");
        assert_eq!(blockers(&[], &["s3://b".into()], &sync).len(), 1);
        // Both only read
        assert!(blockers(&["/l/stream".into()], &[], &sync).is_empty());
        assert_eq!(invalid(&["/ok".into(), "s3://b/k".into(), "rel".into()]), ["\"rel\" is not a location (an absolute path, s3:// or ssh://)"]);
    }

    #[test]
    fn disk_needs_are_summed_per_filesystem() {
        let dir = tempfile::tempdir().unwrap();
        let p = |s: &str| dir.path().join(s).display().to_string();
        let free = procs::disk_free_bytes(dir.path()).unwrap();
        let need = |path: String, bytes: u64| DiskNeed { path, bytes };
        // Two paths on one filesystem (one does not exist yet) are one check; remote paths are not checked
        let c = disk_check(&[need(p("a"), 1000), need(p("b/c"), 2000), need("s3://b/x".into(), u64::MAX)], &[], 0);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].path.clone(), c[0].need, c[0].ok), (p("a"), 3000, true));
        // Reservations of started jobs and the margin count. Other processes change the free space between two reads,
        // so the sums stay 2 GB away from it
        let half = free / 2 + (1 << 30);
        assert!(free > 4 << 30, "the test needs some free space");
        let half_fits = free / 2 - (1 << 30);
        assert!(disk_check(&[need(p("a"), half_fits)], &[], 0)[0].ok);
        assert!(!disk_check(&[need(p("a"), half)], &[need(p("z"), half)], 0)[0].ok);
        let c = &disk_check(&[need(p("a"), half)], &[], half)[0];
        assert!(!c.ok && c.to_string().contains("margin"), "{c}");
        assert!(disk_check(&[], &[need(p("z"), u64::MAX)], 0).is_empty(), "nothing needed, nothing checked");
    }

    #[test]
    fn the_margin_is_a_manifest_key() {
        use crate::manifest::Manifest;
        assert_eq!(Manifest::default().locks.disk_margin_gb, 10.0);
        let train = "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n";
        assert_eq!(Manifest::parse(&format!("{train}[locks]\ndisk_margin_gb = 2.5\n")).unwrap().locks.disk_margin_gb, 2.5);
        assert!(Manifest::parse("[locks]\ndisk_margin_gb = -1\n").is_err());
        assert!(Manifest::parse("[locks]\nmargin = 1\n").is_err());
    }
}
