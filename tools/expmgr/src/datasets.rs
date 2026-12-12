//! Datasets: the descriptors (`expmgr.dataset/1`, see schema/dataset-1.json) that the project's describe command
//! writes, one per dataset version. expmgr only reads and shows them: it knows no dataset and touches no bucket.
//!
//! - Discovery: the files `[datasets].descriptors` names (default `litdata/*/dataset.json`) and every file read before.
//! - A file is read again when its mtime or size changed, on request (no polling). One with an unknown major version
//!   (or that is no JSON, or gone) is listed with the reason; its last valid content stays.
//! - Every split of a stream copy that a descriptor reports as read (`status: ok`) is a snapshot (its fingerprint, the
//!   sha1 of the split's index.json). The history is kept, so that a run stays resolvable after the stream grew.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::{Map, Value, json};

use crate::app::App;
use crate::db::{DatasetRow, DatasetSnapshot, now};

pub const SCHEMA: &str = "expmgr.dataset/1";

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

/// What the list shows of a descriptor: per stream copy its state and per split what is built of the whole split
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
            let mut v = json!({"stream": s["id"]});
            for key in ["id", "kind", "uri", "status", "error", "as_of", "parts", "in_progress", "prefix_of"] {
                v[key] = l[key].clone();
            }
            v["splits"] = Value::Object(splits);
            locations.push(v);
        }
    }
    json!({
        "id": d["id"], "title": d["title"], "family": d["family"], "version": d["version"], "generated": d["generated"],
        "parts": d["parts"].as_array().map(|p| p.iter().map(|x| x["id"].clone()).collect::<Vec<_>>()),
        "splits": totals.as_object().map(|t| t.iter().map(|(k, v)| (k.clone(), json!({"frames": v["frames"], "scenes": v["scenes"]}))).collect::<Map<_, _>>()),
        "locations": locations,
        "warnings": d["warnings"].as_array().cloned().unwrap_or_default(),
    })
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

/// A row as the API lists it: the summary of its last valid content (if any), where it is and why it is not read
fn listed(row: &DatasetRow) -> Value {
    let mut v = row.descriptor.as_ref().map(summary).unwrap_or_else(|| json!({"id": row.id}));
    v["path"] = json!(row.path);
    v["error"] = json!(row.error);
    v["ingested"] = json!(row.ingested);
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
        Ok(Value::Array(self.db().datasets()?.iter().map(listed).collect()))
    }

    /// One dataset: the newest descriptor with this id, its content and the history of its snapshots
    pub fn dataset(&self, id: &str) -> Result<Option<Value>> {
        self.datasets_scan(&[])?;
        let rows = self.db().datasets()?;
        let generated = |r: &DatasetRow| r.descriptor.as_ref().and_then(|d| d["generated"]["at"].as_str().map(String::from));
        let Some(row) = rows.iter().filter(|r| r.id.as_deref() == Some(id) && r.descriptor.is_some()).max_by_key(|r| generated(r)) else {
            return Ok(None);
        };
        let mut v = listed(row);
        v["descriptor"] = row.descriptor.clone().unwrap_or_default();
        v["snapshots"] = serde_json::to_value(self.db().dataset_snapshots(id)?)?;
        // Other files with the same id (a copy, an old output path)
        v["also_at"] = json!(rows.iter().filter(|r| r.id.as_deref() == Some(id) && r.path != row.path).map(|r| &r.path).collect::<Vec<_>>());
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
