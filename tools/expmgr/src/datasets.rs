//! Datasets: the descriptors (`expmgr.dataset/1`, see schema/dataset-1.json) that the project's describe command
//! writes, one per dataset version. expmgr only reads and shows them: it knows no dataset and touches no bucket.
//!
//! - Discovery: the files `[datasets].descriptors` names (default `litdata/*/dataset.json`) and every file read before.
//! - A file is read again when its mtime or size changed, on request (no polling). One with an unknown major version
//!   (or that is no JSON, or gone) is listed with the reason; its last valid content stays.
//! - Every split of a stream copy that a descriptor reports as read (`status: ok`) is a snapshot (its fingerprint, the
//!   sha1 of the split's index.json). The history is kept, so that a run stays resolvable after the stream grew.
//! - Refresh: `[datasets].describe` runs as the built-in job `datasets.describe` in the slot `meta` (a refresh never
//!   waits behind a build in `data`), on request and after any job whose `writes` touch a copy a descriptor names.
//!   It declares no reads or writes: the descriptor is informational, and locks would make it wait for the very build
//!   whose progress it shows. The files it reports are read at once.
//! - Locks: a copy that a job writes (or waits to write) shows that job; the page warns, the locks decide (locks.rs).
//! - Runs: the ExpmgrCallback records the streams a run trains on (store meta `datasets`: id, stream, splits with their
//!   fingerprints, weight; `expmgr/rundata.py`). They are resolved here, on request: an entry without id by its
//!   fingerprints, each split with whether it is still the current snapshot of the dataset. Nothing is stored.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::{Map, Value, json};

use crate::app::App;
use crate::db::{DatasetRow, DatasetSnapshot, now};
use crate::jobs::{JobSpec, Target};
use crate::locks::Location;

pub const SCHEMA: &str = "expmgr.dataset/1";
/// The kind of the built-in job that runs `[datasets].describe`
pub const DESCRIBE: &str = "datasets.describe";

/// The content of a descriptor if this expmgr can show it, else why not. Unknown fields are ignored (minor versions)
pub fn parse(bytes: &[u8]) -> Result<Value, String> {
    let d: Value = serde_json::from_slice(bytes).map_err(|e| format!("not JSON: {e}"))?;
    let schema = d["schema"].as_str().ok_or("no schema")?;
    if schema != SCHEMA {
        return Err(match schema.strip_prefix("expmgr.dataset/") {
            Some(major) => format!("unknown major version {major} of the descriptor schema (this expmgr reads {SCHEMA})"),
            None => format!("schema {schema:?} is no dataset descriptor"),
        });
    }
    for key in ["id", "family", "version", "title"] {
        d[key].as_str().ok_or(format!("{key}: a string"))?;
    }
    let id = d["id"].as_str().unwrap_or_default();
    if id.split('/').count() != 2 || id.split('/').any(str::is_empty) {
        return Err(format!("id {id:?}: <family>/<version>"));
    }
    for s in d["streams"].as_array().ok_or("streams: a list")? {
        s["id"].as_str().ok_or("streams[].id: a string")?;
        for l in s["locations"].as_array().ok_or("streams[].locations: a list")? {
            for key in ["id", "uri"] {
                l[key].as_str().ok_or(format!("streams[].locations[].{key}: a string"))?;
            }
        }
    }
    Ok(d)
}

/// The splits of the stream copies that were read (`status: ok`): what a descriptor says about each snapshot
pub fn snapshots(d: &Value, seen: f64) -> Vec<DatasetSnapshot> {
    let mut out = vec![];
    for s in d["streams"].as_array().into_iter().flatten() {
        for l in s["locations"].as_array().into_iter().flatten().filter(|l| l["status"] == "ok") {
            let parts: Vec<String> = l["parts"].as_array().into_iter().flatten().filter_map(|p| p.as_str().map(String::from)).collect();
            for (split, x) in l["splits"].as_object().into_iter().flatten() {
                let Some(fingerprint) = x["fingerprint"].as_str() else { continue };
                out.push(DatasetSnapshot {
                    dataset: d["id"].as_str().unwrap_or_default().into(),
                    stream: s["id"].as_str().unwrap_or_default().into(),
                    location: l["id"].as_str().unwrap_or_default().into(),
                    split: split.clone(),
                    fingerprint: fingerprint.into(),
                    items: x["items"].as_i64(),
                    parts: parts.clone(),
                    first_seen: seen,
                    last_seen: seen,
                });
            }
        }
    }
    out
}

/// What the list shows of a descriptor: per stream its terms, per stream copy its fields and per split what is built of
/// the whole split
pub fn summary(d: &Value) -> Value {
    let totals = &d["splits"];
    let mut locations = vec![];
    for s in d["streams"].as_array().into_iter().flatten() {
        for l in s["locations"].as_array().into_iter().flatten() {
            let mut splits = Map::new();
            for (split, x) in l["splits"].as_object().into_iter().flatten() {
                splits.insert(
                    split.clone(),
                    json!({
                        "items": x["items"], "scenes": x["scenes"], "bytes": x["bytes"], "fingerprint": x["fingerprint"],
                        "frames_total": totals[split]["frames"], "scenes_total": totals[split]["scenes"],
                    }),
                );
            }
            // Every field of the producer passes (compare, note, fields expmgr does not know yet) but the per-chunk
            // list: the list is polled, and the dataset page reads the chunks from the descriptor
            let mut v = l.clone();
            if let Some(o) = v.as_object_mut() {
                o.remove("chunks");
            }
            v["stream"] = s["id"].clone();
            v["splits"] = Value::Object(splits);
            locations.push(v);
        }
    }
    let streams = d["streams"].as_array().into_iter().flatten();
    let streams: Vec<Value> = streams.map(|s| json!({"id": s["id"], "terms": s["terms"]})).collect();
    json!({
        "id": d["id"], "title": d["title"], "family": d["family"], "version": d["version"], "generated": d["generated"],
        "streams": streams,
        "parts": d["parts"].as_array().map(|p| p.iter().map(|x| x["id"].clone()).collect::<Vec<_>>()),
        "splits": totals.as_object().map(|t| t.iter().map(|(k, v)| (k.clone(), json!({"frames": v["frames"], "scenes": v["scenes"]}))).collect::<Map<_, _>>()),
        "locations": locations,
        "warnings": d["warnings"].as_array().cloned().unwrap_or_default(),
    })
}

/// A run's record of its datasets (store meta `datasets`) as shown: an entry without id gets the dataset and stream of a
/// snapshot with one of its fingerprints (`resolved`); `current` says per split whether its fingerprint is a current
/// snapshot of the dataset (null: the dataset is not described here). Null for a run without the record
pub fn run_datasets(record: Option<&Value>, current: &[DatasetSnapshot], seen: &[DatasetSnapshot]) -> Value {
    let Some(entries) = record.and_then(Value::as_array) else { return Value::Null };
    let entries = entries.iter().map(|entry| {
        let mut e = entry.clone();
        let fps: Vec<(String, String)> =
            entry["splits"].as_object().into_iter().flatten().filter_map(|(s, f)| Some((s.clone(), f.as_str()?.to_string()))).collect();
        if e["id"].is_null()
            && let Some(s) = seen.iter().find(|s| fps.iter().any(|(_, f)| *f == s.fingerprint))
        {
            (e["id"], e["stream"], e["resolved"]) = (json!(s.dataset), json!(s.stream), json!(true));
        }
        let (id, stream) = (e["id"].as_str().unwrap_or_default().to_string(), e["stream"].as_str().map(String::from));
        let ours = |c: &&DatasetSnapshot| c.dataset == id && stream.as_ref().is_none_or(|s| *s == c.stream);
        let known = current.iter().any(|c| ours(&c));
        let flags = fps.iter().map(|(split, fp)| {
            let now = current.iter().filter(ours).any(|c| c.split == *split && c.fingerprint == *fp);
            (split.clone(), if known { json!(now) } else { Value::Null })
        });
        e["current"] = Value::Object(flags.collect());
        e
    });
    Value::Array(entries.collect())
}

/// The descriptors a describe job wrote: `descriptors` of its result, else the lines of its output that are absolute
/// paths of JSON files
pub fn described_paths(log: &str, result: Option<&Value>) -> Vec<PathBuf> {
    if let Some(xs) = result.and_then(|r| r["descriptors"].as_array()) {
        return xs.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect();
    }
    log.lines().map(str::trim).filter(|l| l.starts_with('/') && l.ends_with(".json")).map(PathBuf::from).collect()
}

/// The copies (`uri`) every location of a descriptor names
fn uris(d: &Value) -> Vec<String> {
    let locations = d["streams"].as_array().into_iter().flatten().flat_map(|s| s["locations"].as_array().into_iter().flatten());
    locations.filter_map(|l| l["uri"].as_str().map(String::from)).collect()
}

/// A job that writes, or waits to write, somewhere
struct Writer {
    id: i64,
    kind: String,
    started: bool,
    writes: Vec<Location>,
}

/// The files a pattern names: relative to the repository or absolute
fn expand(repo: &Path, pattern: &str) -> Vec<PathBuf> {
    match pattern.strip_prefix('/') {
        Some(rest) => crate::manifest::expand(Path::new("/"), rest),
        None => crate::manifest::expand(repo, pattern),
    }
}

/// mtime (ns) and size of a file
fn stamp(path: &Path) -> Option<(i64, i64)> {
    let m = std::fs::metadata(path).ok()?;
    let mtime = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos() as i64;
    Some((mtime, m.len() as i64))
}

/// `(mtime_ns, size)` of a metrics store and its WAL (`(0, 0)` if absent)
pub(crate) type MetricsStamp = ((i64, i64), (i64, i64));

fn metrics_stamp(path: &str) -> Option<MetricsStamp> {
    let db = stamp(Path::new(path))?;
    let wal = stamp(Path::new(&format!("{path}-wal"))).filter(|(_, sz)| *sz > 0).unwrap_or((0, 0));
    Some((db, wal))
}

/// A row as the API lists it: the summary of its last valid content (if any), where it is and why it is not read
fn listed(row: &DatasetRow) -> Value {
    let mut v = row.descriptor.as_ref().map(summary).unwrap_or_else(|| json!({"id": row.id}));
    v["path"] = json!(row.path);
    v["error"] = json!(row.error);
    // Its file was deleted: listed for its history (snapshots, runs), apart from the described ones
    v["gone"] = json!(!std::path::Path::new(&row.path).exists());
    v["ingested"] = json!(row.ingested);
    v
}

/// Each copy with the jobs that write it (`locks`: job, kind, started)
fn with_locks(mut v: Value, writers: &[Writer]) -> Value {
    for l in v["locations"].as_array_mut().into_iter().flatten() {
        let Some(uri) = l["uri"].as_str().and_then(Location::parse) else { continue };
        let locks: Vec<Value> = writers
            .iter()
            .filter(|w| w.writes.iter().any(|x| x.overlaps(&uri)))
            .map(|w| json!({"job": w.id, "kind": w.kind, "started": w.started}))
            .collect();
        l["locks"] = json!(locks);
    }
    v
}

impl App {
    /// Read the descriptor files that are new or changed (and note the ones that are gone); `extra`: files a describe
    /// job reported
    pub fn datasets_scan(&self, extra: &[PathBuf]) -> Result<()> {
        let repo = &self.settings.repo;
        let mut paths: Vec<PathBuf> = self.manifest().datasets.descriptors.iter().flat_map(|p| expand(repo, p)).filter(|p| p.is_file()).collect();
        paths.extend(extra.iter().filter(|p| p.is_absolute() && p.is_file()).cloned());
        // One row per file, whichever way it was found
        let mut paths: Vec<String> = paths.iter().map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()).display().to_string()).collect();
        let known = self.db().datasets()?;
        for row in &known {
            if !paths.contains(&row.path) {
                paths.push(row.path.clone());
            }
        }
        for path in paths {
            let row = known.iter().find(|r| r.path == path);
            let Some(stamp) = stamp(Path::new(&path)) else {
                if row.is_some_and(|r| r.mtime.is_some()) {
                    self.db().dataset_read(&path, None, None, Some("the descriptor file is gone"))?;
                }
                continue;
            };
            if row.is_some_and(|r| (r.mtime, r.size) == (Some(stamp.0), Some(stamp.1))) {
                continue;
            }
            match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| parse(&b)) {
                Ok(d) => {
                    let db = self.db();
                    db.dataset_read(&path, Some(&d), Some(stamp), None)?;
                    for s in snapshots(&d, now()) {
                        db.dataset_snapshot_seen(&s)?;
                    }
                }
                Err(e) => {
                    tracing::warn!("dataset descriptor {path}: {e}");
                    self.db().dataset_read(&path, None, Some(stamp), Some(&e))?;
                }
            }
        }
        Ok(())
    }

    /// The descriptors (summaries), changed files read again first
    pub fn datasets_list(&self) -> Result<Value> {
        self.datasets_scan(&[])?;
        let writers = self.writers()?;
        Ok(Value::Array(self.db().datasets()?.iter().map(|r| with_locks(listed(r), &writers)).collect()))
    }

    /// The detached jobs that write (started or waiting)
    fn writers(&self) -> Result<Vec<Writer>> {
        Ok(self
            .db()
            .detached_jobs()?
            .into_iter()
            .filter_map(|j| {
                let spec = App::job_spec(&j)?;
                let writes: Vec<Location> = spec.writes.iter().filter_map(|w| Location::parse(w)).collect();
                (!writes.is_empty()).then(|| Writer { id: j.id, kind: j.kind.clone(), started: j.executor_state.is_some(), writes })
            })
            .collect())
    }

    /// Queue a describe (`full`: with `[datasets].describe_full`); one that is queued alike and has not started yet
    /// is the answer
    pub fn refresh_datasets(&self, full: bool) -> Result<i64> {
        let m = self.manifest();
        let describe = m.datasets.describe.clone().ok_or_else(|| anyhow::anyhow!("no [datasets].describe in {}", crate::manifest::FILE))?;
        let vars = [("python", &self.settings.python), ("repo", &self.settings.repo)].map(|(k, v)| (k.to_string(), v.display().to_string())).into();
        let mut argv = describe.iter().map(|a| crate::jobs::expand(a, &vars)).collect::<Result<Vec<_>>>()?;
        if full {
            argv.extend(m.datasets.describe_full.iter().map(|a| crate::jobs::expand(a, &vars)).collect::<Result<Vec<_>>>()?);
        }
        let starting = self.job_starting.lock().unwrap().clone();
        for j in self.db().detached_jobs()? {
            if j.kind == DESCRIBE && j.executor_state.is_none() && !starting.contains(&j.id) && App::job_spec(&j).is_some_and(|s| s.argv == argv) {
                return Ok(j.id);
            }
        }
        let mut env = self.job_base_env(&Target::default());
        // The profile a remote copy is read with (a name, never a secret), if the descriptors agree on one
        let rows = self.db().datasets()?;
        let mut profiles: Vec<&str> = rows
            .iter()
            .filter_map(|r| r.descriptor.as_ref())
            .flat_map(|d| d["streams"].as_array().into_iter().flatten().flat_map(|s| s["locations"].as_array().into_iter().flatten()))
            .filter_map(|l| l["profile"].as_str())
            .collect();
        profiles.sort();
        profiles.dedup();
        if let [profile] = profiles[..] {
            env.push(("AWS_PROFILE".into(), profile.into()));
        }
        self.submit_job(JobSpec {
            kind: DESCRIBE.into(),
            slot: Some("meta".into()),
            argv,
            cwd: self.settings.repo.clone(),
            env,
            kill_after_s: 5,
            ..Default::default()
        })
    }

    /// After a job ended: a describe's descriptors are read; a job that wrote a known copy is followed by a describe
    pub fn datasets_after_job(&self, spec: &JobSpec, status: &str, log: &str, result: Option<&Value>) -> Result<()> {
        if spec.kind == DESCRIBE {
            if status == "done" {
                self.datasets_scan(&described_paths(log, result))?;
            }
            return Ok(());
        }
        if spec.writes.is_empty() || self.manifest().datasets.describe.is_none() {
            return Ok(());
        }
        let writes: Vec<Location> = spec.writes.iter().filter_map(|w| Location::parse(w)).collect();
        let rows = self.db().datasets()?;
        let copies: Vec<Location> = rows.iter().filter_map(|r| r.descriptor.as_ref()).flat_map(uris).filter_map(|u| Location::parse(&u)).filter(|u| writes.iter().any(|w| w.overlaps(u))).collect();
        // A run of jobs on the same copies (a sync per split, several clicks) is described once, after the last
        let more = self.writers()?.iter().any(|w| w.writes.iter().any(|x| copies.iter().any(|u| x.overlaps(u))));
        if more && !copies.is_empty() {
            tracing::info!("job {} wrote a dataset: describe waits for the other jobs writing it", spec.kind);
        } else if !copies.is_empty() {
            let id = self.refresh_datasets(false)?;
            tracing::info!("job {} wrote a dataset: describe queued (job {id})", spec.kind);
        }
        Ok(())
    }

    /// One dataset: the newest descriptor with this id, its content and the history of its snapshots
    pub fn dataset(&self, id: &str) -> Result<Option<Value>> {
        self.datasets_scan(&[])?;
        let rows = self.db().datasets()?;
        let generated = |r: &DatasetRow| r.descriptor.as_ref().and_then(|d| d["generated"]["at"].as_str().map(String::from));
        let Some(row) = rows.iter().filter(|r| r.id.as_deref() == Some(id) && r.descriptor.is_some()).max_by_key(|r| generated(r)) else {
            return Ok(None);
        };
        let mut v = with_locks(listed(row), &self.writers()?);
        v["descriptor"] = row.descriptor.clone().unwrap_or_default();
        v["snapshots"] = serde_json::to_value(self.db().dataset_snapshots(id)?)?;
        // Other files with the same id (a copy, an old output path)
        v["also_at"] = json!(rows.iter().filter(|r| r.id.as_deref() == Some(id) && r.path != row.path).map(|r| &r.path).collect::<Vec<_>>());
        v["runs"] = json!(self.runs_on(id, &rows)?);
        Ok(Some(v))
    }

    /// The snapshots of already-loaded descriptors as they are now, and every snapshot seen so far
    fn snapshot_sets_from(&self, rows: &[DatasetRow]) -> Result<(Vec<DatasetSnapshot>, Vec<DatasetSnapshot>)> {
        let current = rows.iter().filter_map(|r| r.descriptor.as_ref()).flat_map(|d| snapshots(d, 0.0)).collect();
        let mut ids: Vec<&String> = rows.iter().filter_map(|r| r.id.as_ref()).collect();
        ids.sort();
        ids.dedup();
        let db = self.db();
        let mut seen = vec![];
        for id in ids {
            seen.extend(db.dataset_snapshots(id)?);
        }
        Ok((current, seen))
    }

    /// The snapshots of the descriptors as they are now, and every snapshot seen so far
    fn snapshot_sets(&self) -> Result<(Vec<DatasetSnapshot>, Vec<DatasetSnapshot>)> {
        self.datasets_scan(&[])?;
        let rows = self.db().datasets()?;
        self.snapshot_sets_from(&rows)
    }

    /// A run's datasets as shown (see `run_datasets`), from the meta of its store
    pub fn run_datasets(&self, record: Option<&Value>) -> Result<Value> {
        let (current, seen) = self.snapshot_sets()?;
        Ok(run_datasets(record, &current, &seen))
    }

    /// One run's `datasets` meta entry, opened read-only and cached per metrics-store stamp
    fn run_datasets_meta(&self, e: &crate::db::Experiment) -> Option<Value> {
        let path = e.metrics_db.as_deref()?;
        let Some(stamp) = metrics_stamp(path) else {
            self.run_datasets_cache.lock().unwrap().remove(path);
            return None;
        };
        if let Some((cached, value)) = self.run_datasets_cache.lock().unwrap().get(path)
            && *cached == stamp
        {
            return value.clone();
        }
        let value = crate::metrics::read_meta_key(Path::new(path), "datasets").ok()?;
        self.run_datasets_cache.lock().unwrap().insert(path.to_string(), (stamp, value.clone()));
        value
    }

    /// The runs that trained on a dataset: name and the fingerprints of its splits per stream entry
    fn runs_on(&self, id: &str, rows: &[DatasetRow]) -> Result<Vec<Value>> {
        let (current, seen) = self.snapshot_sets_from(rows)?;
        let experiments = self.db().list(true)?;
        let mut out = vec![];
        for e in experiments {
            let record = self.run_datasets_meta(&e);
            for entry in run_datasets(record.as_ref(), &current, &seen).as_array().into_iter().flatten() {
                if entry["id"] == id {
                    out.push(json!({"name": e.name, "stream": entry["stream"], "splits": entry["splits"]}));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_describe_names_its_descriptors() {
        let log = "cwd: /r\n$ python -m describe\nloading\n/r/litdata/a/dataset.json\n  /x/b.json \nrelative.json\n";
        assert_eq!(described_paths(log, None), [PathBuf::from("/r/litdata/a/dataset.json"), PathBuf::from("/x/b.json")]);
        assert_eq!(described_paths(log, Some(&json!({"descriptors": ["/c.json"]}))), [PathBuf::from("/c.json")]);
    }

    #[test]
    fn a_run_record_is_resolved_against_the_snapshots() {
        let snap = |dataset: &str, split: &str, fp: &str| DatasetSnapshot {
            dataset: dataset.into(), stream: "lidar".into(), location: "local".into(), split: split.into(), fingerprint: fp.into(),
            items: None, parts: vec![], first_seen: 0.0, last_seen: 0.0,
        };
        let current = [snap("a/v1", "train", "sha1:new"), snap("a/v1", "val", "sha1:val")];
        let seen = [current[0].clone(), current[1].clone(), snap("a/v1", "train", "sha1:old")];
        assert_eq!(run_datasets(None, &current, &seen), Value::Null, "not recorded");
        let record = json!([
            {"id": "a/v1", "stream": "lidar", "splits": {"train": "sha1:old", "val": "sha1:val"}, "weight": 1.0},
            {"id": null, "stream": null, "splits": {"train": "sha1:new"}, "weight": 1.0},
            {"id": "b/v1", "stream": "lidar", "splits": {"train": "sha1:x"}, "weight": 1.0},
        ]);
        let shown = run_datasets(Some(&record), &current, &seen);
        assert_eq!(shown[0]["current"], json!({"train": false, "val": true}));
        assert_eq!((&shown[1]["id"], &shown[1]["stream"], &shown[1]["resolved"]), (&json!("a/v1"), &json!("lidar"), &json!(true)));
        assert_eq!(shown[1]["current"], json!({"train": true}));
        assert_eq!(shown[2]["current"], json!({"train": null}), "a dataset not described here");
    }

    #[test]
    fn the_summary_passes_the_copies_fields_through_but_their_chunk_lists() {
        let terms = json!({"license": "CC BY-NC-SA 4.0", "restriction": "non-commercial", "url": "https://x"});
        let d = json!({"id": "a/b", "splits": {"train": {"frames": 30}}, "streams": [{"id": "s", "terms": terms,
            "catalog": {"train": [{"name": "c0.bin", "group": "1", "items": 15, "bytes": 1, "sha256": "aaaaaaaaaaaa"}]},
            "locations": [{"id": "r2", "kind": "s3", "uri": "s3://b/p", "status": "ok", "note": "no catalog",
                "compare": {"train": {"same": 1, "only_here": 0, "only_local": 0, "conflicts": []}}, "future": 1,
                "chunks": {"train": {"c0.bin": "aaaaaaaaaaaa"}},
                "splits": {"train": {"fingerprint": "sha256:00", "items": 15, "chunks": {"n": 1}}}}]}]});
        let v = summary(&d);
        let l = &v["locations"][0];
        assert_eq!((&l["stream"], &l["note"], &l["future"]), (&json!("s"), &json!("no catalog"), &json!(1)));
        assert_eq!(l["compare"], d["streams"][0]["locations"][0]["compare"]);
        assert!(l.get("chunks").is_none(), "the per-chunk list stays in the descriptor: {l}");
        assert_eq!((&l["splits"]["train"]["items"], &l["splits"]["train"]["frames_total"]), (&json!(15), &json!(30)));
        assert_eq!(v["streams"], json!([{"id": "s", "terms": terms}]));
    }

    #[test]
    fn only_major_version_1_is_read() {
        let ok = json!({"schema": SCHEMA, "id": "a/b", "family": "a", "version": "b", "title": "A", "streams": [], "new": 1});
        assert!(parse(ok.to_string().as_bytes()).is_ok(), "unknown fields are ignored");
        let mut v2 = ok.clone();
        v2["schema"] = json!("expmgr.dataset/2");
        assert_eq!(parse(v2.to_string().as_bytes()).unwrap_err(), "unknown major version 2 of the descriptor schema (this expmgr reads expmgr.dataset/1)");
        let mut bad = ok.clone();
        bad["id"] = json!("a");
        assert!(parse(bad.to_string().as_bytes()).unwrap_err().contains("<family>/<version>"));
        let mut bad = ok.clone();
        bad["streams"] = json!([{"id": "s", "locations": [{"id": "l"}]}]);
        assert!(parse(bad.to_string().as_bytes()).unwrap_err().contains("uri"));
        assert!(parse(b"{\"schema\": ").unwrap_err().starts_with("not JSON"));
        assert!(parse(b"{\"schema\": \"other/1\"}").unwrap_err().contains("no dataset descriptor"));
    }

    #[cfg(unix)]
    #[test]
    fn runs_on_reads_readonly_stores_and_caches_unchanged_stores() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o644));
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(
            root.join("expmgr.toml"),
            "[train]\nmodule = \"toy\"\nbase_config = \"configs/toy.yaml\"\n[datasets]\ndescriptors = [\"litdata/*/dataset.json\"]\n",
        )
        .unwrap();
        let stream = root.join("litdata/a");
        std::fs::create_dir_all(&stream).unwrap();
        let desc = json!({
            "schema": SCHEMA, "id": "a/v1", "family": "a", "version": "v1", "title": "A v1",
            "streams": [{"id": "lidar", "locations": [{"id": "local", "uri": stream, "status": "ok",
                "splits": {"train": {"fingerprint": "sha1:111", "items": 10}}}]}]
        });
        std::fs::write(stream.join("dataset.json"), desc.to_string()).unwrap();

        // Include `?` and `#` in the store path so URI parsing would break it if SQLITE_OPEN_URI were enabled
        let run_dir = root.join("training_logs/run?v=1#hash");
        std::fs::create_dir_all(&run_dir).unwrap();
        let db_path = run_dir.join("metrics.db");
        let _restore = RestoreMode(db_path.clone());
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);").unwrap();
            let rec = json!([{"id": "a/v1", "stream": "lidar", "splits": {"train": "sha1:111"}, "weight": 1.0}]);
            conn.execute("INSERT INTO meta VALUES ('datasets', ?)", [rec.to_string()]).unwrap();
        }
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o444)).unwrap();

        // Untracked archived run (no `datasets` meta entry) to verify None results are cached too
        let arch_dir = root.join("training_logs/archived-run");
        std::fs::create_dir_all(&arch_dir).unwrap();
        let arch_db = arch_dir.join("metrics.db");
        let _restore_arch = RestoreMode(arch_db.clone());
        {
            let conn = rusqlite::Connection::open(&arch_db).unwrap();
            conn.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);").unwrap();
        }
        std::fs::set_permissions(&arch_db, std::fs::Permissions::from_mode(0o444)).unwrap();

        let settings = crate::settings::Settings::new(&root).unwrap();
        let app = App::new(settings).unwrap();
        let name = app.db().upsert_imported("ro-run", &run_dir.display().to_string(), &db_path.display().to_string()).unwrap();
        let arch_name = app.db().upsert_imported("arch-run", &arch_dir.display().to_string(), &arch_db.display().to_string()).unwrap();
        app.db().update(&arch_name, &[("archived", 1.into())]).unwrap();
        app.db().upsert_imported("missing-db", "/nonexistent", "/nonexistent/metrics.db").unwrap();

        // 1. Read-only WAL store (0444) with `?`/`#` in path must be readable without creating -wal/-shm sidecars
        let d = app.dataset("a/v1").unwrap().unwrap();
        assert_eq!(d["runs"], json!([{"name": name, "stream": "lidar", "splits": {"train": "sha1:111"}}]));
        assert!(!run_dir.join("metrics.db-wal").exists() && !run_dir.join("metrics.db-shm").exists(), "no WAL/SHM created");
        assert_eq!(app.run_datasets_cache.lock().unwrap().len(), 2, "both existing stores cached (including None)");

        // 2. Make both stores unreadable without changing mtime or size: repeated poll must hit memory cache
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::set_permissions(&arch_db, std::fs::Permissions::from_mode(0o000)).unwrap();
        let d2 = app.dataset("a/v1").unwrap().unwrap();
        assert_eq!(d2["runs"], json!([{"name": name, "stream": "lidar", "splits": {"train": "sha1:111"}}]));

        // 3. Updating the store invalidates the cache on the next poll
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            let rec = json!([{"id": "a/v1", "stream": "lidar", "splits": {"train": "sha1:222222"}, "weight": 1.0}]);
            conn.execute("UPDATE meta SET value = ? WHERE key = 'datasets'", [rec.to_string()]).unwrap();
        }
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o444)).unwrap();
        let d3 = app.dataset("a/v1").unwrap().unwrap();
        assert_eq!(d3["runs"], json!([{"name": name, "stream": "lidar", "splits": {"train": "sha1:222222"}}]));
    }
}
