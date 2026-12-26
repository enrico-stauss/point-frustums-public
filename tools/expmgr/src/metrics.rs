//! Reading a run's metrics store (written by the Python side, see python/expmgr/store.py): scalars, progress and the
//! ETA, point clouds and images.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::config::DbConfig;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::Serialize;
use serde_json::Value;

/// A heartbeat older than this means the process hangs (or the machine slept)
pub const STALL_AFTER: f64 = 900.0;
/// The number of recent heartbeat intervals the speed is measured over
const SPEED_WINDOW: usize = 60;

/// The newest store schema this reader knows: `SCHEMA_VERSION` of python/expmgr/store.py
const SCHEMA_VERSION: i64 = 1;

/// Open a store of any version, to read its `meta` only: that table keeps its shape, so the status, the exit code and
/// the config of a run are read whoever wrote it. For the rest, see `open_known`
pub fn open(path: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX | OpenFlags::SQLITE_OPEN_URI,
    )
    .with_context(|| format!("open metrics {path:?}"))?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
    Ok(conn)
}

/// Open a store to show or change what it logged: refused if a newer expmgr wrote it, whose tables this one would
/// misread. A store without a version passes: an old one, or one whose tables are just being created
pub fn open_known(path: &Path) -> Result<Connection> {
    let conn = open(path)?;
    // If it is refused, closing the connection must not move a `-wal` left behind into the file either
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)?;
    let version = meta_key(&conn, "schema_version").ok().flatten().and_then(|v| v.as_i64()).unwrap_or(0);
    if version > SCHEMA_VERSION {
        bail!(
            "the run's metrics store has schema version {version}, but this expmgr knows only versions up to \
             {SCHEMA_VERSION}: use the newer expmgr binary to see its data (the run itself is not affected)"
        );
    }
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, false)?;
    Ok(conn)
}

/// Open a metrics store read-only (of any version, for its `meta`: see `open`)
pub fn open_readonly(path: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("open metrics {path:?}"))?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
    Ok(conn)
}

/// One entry of the `meta` table (JSON-decoded, falling back to string), without loading large keys like `config`
pub fn meta_key(conn: &Connection, key: &str) -> Result<Option<Value>> {
    let raw: Option<String> = conn.query_row("SELECT value FROM meta WHERE key = ?", [key], |r| r.get(0)).optional()?;
    Ok(raw.map(|v| serde_json::from_str(&v).unwrap_or(Value::String(v))))
}

pub fn meta(conn: &Connection) -> Result<BTreeMap<String, Value>> {
    let mut stmt = conn.prepare("SELECT key, value FROM meta")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (k, v) = row?;
        out.insert(k, serde_json::from_str(&v).unwrap_or(Value::String(v)));
    }
    Ok(out)
}

#[derive(Serialize, Debug, Clone)]
pub struct TagInfo {
    pub name: String,
    pub count: i64,
    pub last_step: Option<i64>,
    pub last_value: Option<f64>,
}

pub fn tags(conn: &Connection) -> Result<Vec<TagInfo>> {
    let mut stmt = conn.prepare(
        "SELECT t.name, COUNT(s.step), MAX(s.step), \
         (SELECT value FROM scalars WHERE tag_id = t.id ORDER BY step DESC LIMIT 1) \
         FROM tags t LEFT JOIN scalars s ON s.tag_id = t.id GROUP BY t.id ORDER BY t.name",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(TagInfo { name: r.get(0)?, count: r.get(1)?, last_step: r.get(2)?, last_value: r.get(3)? })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// A scalar series: [step, wall_time, value] (value null for non-finite)
pub type Series = Vec<(i64, f64, Option<f64>)>;

pub fn scalars(conn: &Connection, tag: &str) -> Result<Series> {
    let mut stmt = conn.prepare_cached(
        "SELECT s.step, s.wall_time, s.value FROM scalars s JOIN tags t ON t.id = s.tag_id WHERE t.name = ? \
         ORDER BY s.step, s.rowid",
    )?;
    let rows = stmt.query_map([tag], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    // A step may have been logged twice (e.g. a restarted epoch): keep the last value
    let mut out: Series = Vec::new();
    for row in rows {
        let row = row?;
        match out.last_mut() {
            Some(last) if last.0 == row.0 => *last = row,
            _ => out.push(row),
        }
    }
    Ok(out)
}

/// The epoch (0-based) of each step at which `tag` was logged. Lightning adds the scalar `epoch` to every write of
/// metrics, so runs imported from TensorBoard have it too; empty for a training that does not log it
pub fn epochs_of(conn: &Connection, tag: &str) -> Result<HashMap<i64, i64>> {
    let mut stmt = conn.prepare_cached(
        "SELECT e.step, e.value FROM scalars s JOIN scalars e ON e.step = s.step \
         WHERE s.tag_id = (SELECT id FROM tags WHERE name = ?) AND e.tag_id = (SELECT id FROM tags WHERE name = 'epoch') \
         AND e.value IS NOT NULL ORDER BY e.rowid",
    )?;
    // A step logged twice (a restarted epoch): the last one stays
    let rows = stmt.query_map([tag], |r| Ok((r.get(0)?, r.get::<_, f64>(1)? as i64)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Reduce a series to at most `max_points` by averaging consecutive buckets (step and wall time of a bucket: its last
/// point; non-finite values are skipped, a bucket of only non-finite values stays null)
pub fn downsample(series: &Series, max_points: usize) -> Series {
    if max_points == 0 || series.len() <= max_points {
        return series.clone();
    }
    let bucket = series.len().div_ceil(max_points);
    series
        .chunks(bucket)
        .map(|chunk| {
            let finite: Vec<f64> = chunk.iter().filter_map(|p| p.2).collect();
            let last = chunk.last().unwrap();
            let mean = (!finite.is_empty()).then(|| finite.iter().sum::<f64>() / finite.len() as f64);
            (last.0, last.1, mean)
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Beat {
    pub wall_time: f64,
    pub step: i64,
    pub epoch: i64,
    pub phase: String,
    pub batch: Option<i64>,
    pub batches: Option<i64>,
}

fn beats(conn: &Connection, limit: usize) -> Result<Vec<Beat>> {
    let mut stmt = conn.prepare(
        "SELECT wall_time, step, epoch, phase, batch, batches FROM progress ORDER BY rowid DESC LIMIT ?",
    )?;
    let rows = stmt.query_map([limit as i64], |r| {
        Ok(Beat {
            wall_time: r.get(0)?,
            step: r.get(1)?,
            epoch: r.get(2)?,
            phase: r.get(3)?,
            batch: r.get(4)?,
            batches: r.get(5)?,
        })
    })?;
    let mut out: Vec<Beat> = rows.collect::<rusqlite::Result<_>>()?;
    out.reverse();
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct Event {
    pub wall_time: f64,
    pub kind: String,
    pub step: Option<i64>,
    pub data: Option<Value>,
}

pub fn events(conn: &Connection) -> Result<Vec<Event>> {
    let mut stmt = conn.prepare("SELECT wall_time, kind, step, data FROM events ORDER BY rowid")?;
    let rows = stmt.query_map([], |r| {
        let data: Option<String> = r.get(3)?;
        Ok(Event {
            wall_time: r.get(0)?,
            kind: r.get(1)?,
            step: r.get(2)?,
            data: data.and_then(|d| serde_json::from_str(&d).ok()),
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[derive(Serialize, Debug, Clone, Default)]
pub struct Progress {
    /// starting | training | validating | stalled | finished | failed | interrupted | imported | unknown
    pub phase: String,
    pub step: Option<i64>,
    pub total_steps: Option<i64>,
    pub steps_per_epoch: Option<f64>,
    pub epoch: Option<i64>,
    pub max_epochs: Option<i64>,
    /// 0..1 of all optimizer steps
    pub fraction: Option<f64>,
    /// Batch within the current phase (training or validation) and the number of batches of that phase
    pub batch: Option<i64>,
    pub batches: Option<i64>,
    pub s_per_step: Option<f64>,
    pub val_duration: Option<f64>,
    pub validations_left: Option<i64>,
    pub eta: Option<f64>,
    pub last_beat: Option<f64>,
    pub started: Option<f64>,
    pub ended: Option<f64>,
    pub error: Option<String>,
}

/// The progress of a run. `alive`: whether its process is running (None: unknown, e.g. imported runs, where the age
/// of the last heartbeat decides)
pub fn progress(conn: &Connection, alive: Option<bool>, now: f64) -> Result<Progress> {
    let meta = meta(conn)?;
    let schedule = meta.get("schedule").cloned().unwrap_or(Value::Null);
    let int = |v: &Value, k: &str| v.get(k).and_then(Value::as_i64);
    let max_epochs = int(&schedule, "max_epochs").filter(|e| *e > 0);
    let batches_per_epoch = int(&schedule, "num_training_batches");
    let accumulate = int(&schedule, "accumulate_grad_batches").unwrap_or(1).max(1);
    let mut total_steps = int(&schedule, "estimated_stepping_batches").filter(|s| *s > 0);
    if let Some(max_steps) = int(&schedule, "max_steps").filter(|s| *s > 0) {
        total_steps = Some(total_steps.map_or(max_steps, |t| t.min(max_steps)));
    }
    let steps_per_epoch = batches_per_epoch.map(|b| (b as f64 / accumulate as f64).ceil());
    let val_every = int(&schedule, "check_val_every_n_epoch").unwrap_or(1).max(1);

    let beats = beats(conn, 4 * SPEED_WINDOW)?;
    let events = events(conn)?;
    let status = meta.get("status").and_then(Value::as_str).unwrap_or("").to_string();
    let last = beats.last().cloned();

    let mut p = Progress {
        total_steps,
        steps_per_epoch,
        max_epochs,
        started: meta.get("started").and_then(Value::as_f64),
        ended: meta.get("ended").and_then(Value::as_f64),
        ..Default::default()
    };
    if let Some(b) = &last {
        p.step = Some(b.step);
        p.epoch = Some(b.epoch);
        p.batch = b.batch;
        p.batches = b.batches;
        p.last_beat = Some(b.wall_time);
    }
    // Lightning logs the epoch counter with every metrics write; imported runs have no batch counters
    if let (Some(step), Some(total)) = (p.step, total_steps) {
        p.fraction = Some((step as f64 / total as f64).clamp(0.0, 1.0));
    }

    p.s_per_step = seconds_per_step(&beats, accumulate);

    // Validation duration: the last complete validation (native: val_start..val_end; imported: the last training
    // heartbeat before val_end .. val_end)
    let mut val_start = None;
    for e in &events {
        match e.kind.as_str() {
            "val_start" => val_start = Some(e.wall_time),
            "val_end" => {
                if let Some(s) = val_start.take() {
                    p.val_duration = Some(e.wall_time - s);
                }
            }
            _ => {}
        }
    }
    if p.val_duration.is_none() && meta.contains_key("imported") {
        let all = self::beats(conn, usize::MAX >> 4)?;
        let durations: Vec<f64> = events
            .iter()
            .filter(|e| e.kind == "val_end")
            .filter_map(|e| {
                let before = all.iter().rev().find(|b| b.wall_time < e.wall_time)?;
                let d = e.wall_time - before.wall_time;
                (d > 0.0 && d < 6.0 * 3600.0).then_some(d)
            })
            .collect();
        p.val_duration = durations.last().copied();
    }

    let validating = last.as_ref().is_some_and(|b| b.phase == "val");
    // Validations still to come: after each epoch e (0-based) with (e + 1) % val_every == 0
    if let (Some(epoch), Some(max_epochs)) = (p.epoch, max_epochs) {
        let first = if validating { epoch + 1 } else { epoch };
        p.validations_left = Some((first..max_epochs).filter(|e| (e + 1) % val_every == 0).count() as i64);
    }

    let stale = last.as_ref().is_none_or(|b| now - b.wall_time > STALL_AFTER);
    let running = alive.unwrap_or(!stale);
    p.phase = match status.as_str() {
        "finished" if alive != Some(true) => "finished".into(),
        "failed" if alive != Some(true) => "failed".into(),
        "interrupted" if alive != Some(true) => "interrupted".into(),
        _ if !running => {
            if status == "imported" {
                "imported".into()
            } else if last.is_some() {
                "unknown".into()
            } else {
                "starting".into()
            }
        }
        _ if last.is_none() => "starting".into(),
        _ if stale => "stalled".into(),
        _ if validating => "validating".into(),
        _ => "training".into(),
    };
    if p.phase == "failed" {
        p.error = events.iter().rev().find(|e| e.kind == "exception").and_then(|e| {
            e.data.as_ref().and_then(|d| d.get("message")).and_then(Value::as_str).map(str::to_string)
        });
    }
    if matches!(p.phase.as_str(), "finished") {
        p.fraction = Some(1.0);
    }

    if matches!(p.phase.as_str(), "training" | "validating" | "stalled") {
        if let (Some(step), Some(total), Some(sps)) = (p.step, total_steps, p.s_per_step) {
            let mut seconds = (total - step).max(0) as f64 * sps;
            if let Some(val) = p.val_duration {
                seconds += p.validations_left.unwrap_or(0) as f64 * val;
                if validating {
                    let done = match (p.batch, p.batches) {
                        (Some(b), Some(n)) if n > 0 => b as f64 / n as f64,
                        _ => 0.5,
                    };
                    seconds += (1.0 - done) * val;
                }
            }
            // Count from the last heartbeat, not from now: the run makes progress between heartbeats
            p.eta = Some(last.as_ref().map_or(now, |b| b.wall_time.max(now - 60.0)) + seconds);
        }
    }
    Ok(p)
}

/// Seconds per optimizer step over the recent training heartbeats: the time they span divided by the progress
/// made. Progress counts batches (divided by `accumulate`) when the heartbeats carry them, else optimizer steps
/// (imported runs). Heartbeats come every few seconds, so most intervals advance a few batches and no step:
/// counting only the intervals in which the step moved would measure the heartbeat period instead of the speed.
/// Intervals far longer than usual (a pause, sleep, or a validation in between) are left out.
fn seconds_per_step(beats: &[Beat], accumulate: i64) -> Option<f64> {
    let mut intervals: Vec<(f64, f64)> = beats
        .windows(2)
        .filter(|w| w[0].phase == "train" && w[1].phase == "train")
        .filter_map(|w| {
            let dt = w[1].wall_time - w[0].wall_time;
            // Across an epoch boundary: the rest of the previous epoch plus the batches of the new one
            let batches = match (w[0].batch, w[1].batch, w[0].batches) {
                (Some(a), Some(b), _) if w[0].epoch == w[1].epoch => Some(b - a),
                (Some(a), Some(b), Some(n)) if w[1].epoch == w[0].epoch + 1 => Some(n - a + b),
                _ => None,
            };
            let progress = batches.map_or((w[1].step - w[0].step) as f64, |b| b as f64 / accumulate as f64);
            (dt.is_finite() && dt > 0.0 && progress >= 0.0).then_some((dt, progress))
        })
        .collect();
    if intervals.len() > SPEED_WINDOW {
        intervals.drain(..intervals.len() - SPEED_WINDOW);
    }
    let typical = median(&mut intervals.iter().map(|i| i.0).collect::<Vec<_>>())?;
    let (time, progress) = intervals
        .iter()
        .filter(|i| i.0 <= 5.0 * typical)
        .fold((0.0, 0.0), |(t, p), i| (t + i.0, p + i.1));
    (progress > 0.0).then(|| time / progress)
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    Some(if n % 2 == 1 { values[n / 2] } else { 0.5 * (values[n / 2 - 1] + values[n / 2]) })
}

// --- point clouds and images ---------------------------------------------------------------------------------------
#[derive(Serialize, Debug)]
pub struct PointcloudInfo {
    pub id: i64,
    pub tag: String,
    pub step: i64,
    pub epoch: Option<i64>,
    pub wall_time: f64,
    pub source: String,
    pub sample: Option<String>,
    pub n_points: i64,
    pub bytes: i64,
}

pub fn pointclouds(conn: &Connection) -> Result<Vec<PointcloudInfo>> {
    let mut stmt = conn.prepare(
        "SELECT id, tag, step, epoch, wall_time, source, sample, n_points, length(points) FROM pointclouds \
         ORDER BY tag, step",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(PointcloudInfo {
            id: r.get(0)?,
            tag: r.get(1)?,
            step: r.get(2)?,
            epoch: r.get(3)?,
            wall_time: r.get(4)?,
            source: r.get(5)?,
            sample: r.get(6)?,
            n_points: r.get(7)?,
            bytes: r.get(8)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// The compressed (zlib) point records of a frame
/// Delete logged/rendered point clouds: one frame (`id`) or all frames of a tag. Returns the number deleted.
pub fn delete_pointclouds(conn: &Connection, id: Option<i64>, tag: Option<&str>) -> Result<usize> {
    Ok(match (id, tag) {
        (Some(id), _) => conn.execute("DELETE FROM pointclouds WHERE id = ?", [id])?,
        (None, Some(tag)) => conn.execute("DELETE FROM pointclouds WHERE tag = ?", [tag])?,
        (None, None) => 0,
    })
}

pub fn pointcloud_points(conn: &Connection, id: i64) -> Result<Option<Vec<u8>>> {
    Ok(conn.query_row("SELECT points FROM pointclouds WHERE id = ?", [id], |r| r.get(0)).optional()?)
}

/// The boxes and meta of a frame as one JSON document
pub fn pointcloud_boxes(conn: &Connection, id: i64) -> Result<Option<Value>> {
    let row: Option<(String, String, i64)> = conn
        .query_row("SELECT boxes, meta, n_points FROM pointclouds WHERE id = ?", [id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .optional()?;
    Ok(row.map(|(boxes, meta, n)| {
        serde_json::json!({
            "boxes": serde_json::from_str::<Value>(&boxes).unwrap_or(Value::Null),
            "meta": serde_json::from_str::<Value>(&meta).unwrap_or(Value::Null),
            "n_points": n,
        })
    }))
}

#[derive(Serialize, Debug)]
pub struct ImageInfo {
    pub id: i64,
    pub tag: String,
    pub step: i64,
    pub bytes: i64,
}

pub fn images(conn: &Connection) -> Result<Vec<ImageInfo>> {
    let mut stmt =
        conn.prepare("SELECT id, tag, step, length(data) FROM images ORDER BY step DESC, tag LIMIT 5000")?;
    let rows =
        stmt.query_map([], |r| Ok(ImageInfo { id: r.get(0)?, tag: r.get(1)?, step: r.get(2)?, bytes: r.get(3)? }))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn image(conn: &Connection, id: i64) -> Result<Option<(String, Vec<u8>)>> {
    Ok(conn.query_row("SELECT mime, data FROM images WHERE id = ?", params![id], |r| Ok((r.get(0)?, r.get(1)?))).optional()?)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The schema of python/expmgr/store.py (kept in sync by the end-to-end tests that run the Python writer)
    pub const SCHEMA: &str = "
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
        CREATE TABLE scalars (tag_id INTEGER NOT NULL, step INTEGER NOT NULL, wall_time REAL NOT NULL, value REAL);
        CREATE TABLE progress (wall_time REAL NOT NULL, step INTEGER NOT NULL, epoch INTEGER NOT NULL,
                               phase TEXT NOT NULL, batch INTEGER, batches INTEGER);
        CREATE TABLE events (wall_time REAL NOT NULL, kind TEXT NOT NULL, step INTEGER, epoch INTEGER, data TEXT);
        CREATE TABLE images (id INTEGER PRIMARY KEY, tag TEXT NOT NULL, step INTEGER NOT NULL,
                             wall_time REAL NOT NULL, mime TEXT NOT NULL, data BLOB NOT NULL);
        CREATE TABLE pointclouds (id INTEGER PRIMARY KEY, tag TEXT NOT NULL, step INTEGER NOT NULL, epoch INTEGER,
                                  wall_time REAL NOT NULL, source TEXT NOT NULL, sample TEXT,
                                  n_points INTEGER NOT NULL, meta TEXT NOT NULL, points BLOB NOT NULL,
                                  boxes TEXT NOT NULL);";

    pub fn store() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        conn
    }

    fn set_meta(conn: &Connection, k: &str, v: Value) {
        conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", params![k, v.to_string()]).unwrap();
    }

    fn beat(conn: &Connection, t: f64, step: i64, epoch: i64, phase: &str, batch: i64, batches: i64) {
        conn.execute("INSERT INTO progress VALUES (?, ?, ?, ?, ?, ?)", params![t, step, epoch, phase, batch, batches])
            .unwrap();
    }

    fn event(conn: &Connection, t: f64, kind: &str) {
        conn.execute("INSERT INTO events VALUES (?, ?, NULL, NULL, NULL)", params![t, kind]).unwrap();
    }

    /// 4 epochs of 100 steps at 2 s/step, validation every 2nd epoch taking 50 s
    fn simulated(until_step: i64) -> (Connection, f64) {
        let conn = store();
        set_meta(&conn, "status", "running".into());
        set_meta(
            &conn,
            "schedule",
            serde_json::json!({"max_epochs": 4, "num_training_batches": 100, "estimated_stepping_batches": 400,
                               "check_val_every_n_epoch": 2, "accumulate_grad_batches": 1}),
        );
        let mut t = 1000.0;
        for step in 1..=until_step {
            t += 2.0;
            let epoch = (step - 1) / 100;
            beat(&conn, t, step, epoch, "train", (step - 1) % 100 + 1, 100);
            if step % 100 == 0 && (epoch + 1) % 2 == 0 {
                event(&conn, t, "val_start");
                t += 50.0;
                event(&conn, t, "val_end");
            }
        }
        (conn, t)
    }

    #[test]
    fn a_newer_store_is_refused_except_for_its_meta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metrics.db");
        // Just created by the training: no table yet, then no version yet
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("PRAGMA journal_mode=WAL").unwrap();
        open_known(&path).unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        open_known(&path).unwrap();
        set_meta(&conn, "schema_version", SCHEMA_VERSION.into());
        open_known(&path).unwrap();
        set_meta(&conn, "schema_version", (SCHEMA_VERSION + 1).into());
        let err = open_known(&path).unwrap_err().to_string();
        assert!(err.contains("newer expmgr binary"), "{err}");
        assert_eq!(meta(&open(&path).unwrap()).unwrap()["schema_version"], SCHEMA_VERSION + 1);
    }

    /// The last changes of a newer training that crashed stay in the `-wal`
    #[test]
    fn refusing_a_newer_store_changes_no_byte() {
        let dir = tempfile::tempdir().unwrap();
        let (live, path) = (dir.path().join("live.db"), dir.path().join("metrics.db"));
        let wal = |p: &Path| std::path::PathBuf::from(format!("{}-wal", p.display()));
        let conn = Connection::open(&live).unwrap();
        conn.execute_batch("PRAGMA journal_mode=WAL").unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        set_meta(&conn, "schema_version", (SCHEMA_VERSION + 1).into());
        std::fs::copy(&live, &path).unwrap();
        std::fs::copy(wal(&live), wal(&path)).unwrap();
        let content = || (std::fs::read(&path).unwrap(), std::fs::read(wal(&path)).unwrap());
        let before = content();
        open_known(&path).unwrap_err();
        assert!(content() == before, "the files changed");
    }

    #[test]
    fn the_writer_and_the_reader_know_the_same_version() {
        let writer = include_str!("../python/expmgr/store.py");
        assert!(writer.lines().any(|l| l == format!("SCHEMA_VERSION = {SCHEMA_VERSION}")), "raise both together");
    }

    #[test]
    fn eta_counts_remaining_steps_and_validations() {
        let (conn, t) = simulated(250);
        let p = progress(&conn, Some(true), t).unwrap();
        assert_eq!((p.phase.as_str(), p.step, p.epoch), ("training", Some(250), Some(2)));
        assert_eq!(p.s_per_step, Some(2.0));
        assert_eq!(p.val_duration, Some(50.0));
        assert_eq!(p.validations_left, Some(1)); // after epoch 3
        assert_eq!(p.eta, Some(t + 150.0 * 2.0 + 50.0));
        assert_eq!(p.fraction, Some(250.0 / 400.0));
        assert_eq!(p.steps_per_epoch, Some(100.0));
    }

    #[test]
    fn validating_and_stalled() {
        let (conn, t) = simulated(100);
        beat(&conn, t + 10.0, 100, 0, "val", 3, 10);
        // No validation measured yet for this run: the validation part of the ETA is unknown, but steps count
        let p = progress(&conn, Some(true), t + 10.0).unwrap();
        assert_eq!(p.phase, "validating");
        assert_eq!(p.validations_left, Some(2)); // after epochs 1 and 3 (epoch 0 has no validation)
        let p = progress(&conn, Some(true), t + 10.0 + STALL_AFTER + 1.0).unwrap();
        assert_eq!(p.phase, "stalled");
    }

    #[test]
    fn final_states() {
        let (conn, t) = simulated(400);
        set_meta(&conn, "status", "finished".into());
        let p = progress(&conn, Some(false), t + 5.0).unwrap();
        assert_eq!((p.phase.as_str(), p.fraction, p.eta), ("finished", Some(1.0), None));
        set_meta(&conn, "status", "failed".into());
        conn.execute("INSERT INTO events VALUES (1, 'exception', NULL, NULL, '{\"message\": \"boom\"}')", []).unwrap();
        let p = progress(&conn, Some(false), t + 5.0).unwrap();
        assert_eq!((p.phase.as_str(), p.error.as_deref()), ("failed", Some("boom")));
        // A process that is gone without a final status
        set_meta(&conn, "status", "running".into());
        assert_eq!(progress(&conn, Some(false), t + 5.0).unwrap().phase, "unknown");
        // Nothing logged yet
        let conn = store();
        assert_eq!(progress(&conn, Some(true), 0.0).unwrap().phase, "starting");
    }

    #[test]
    fn speed_ignores_pauses() {
        let (conn, t) = simulated(100);
        // A pause of an hour (e.g. sleep) between two heartbeats, then normal speed again
        beat(&conn, t + 3600.0, 101, 1, "train", 1, 100);
        for i in 0..20 {
            beat(&conn, t + 3602.0 + 2.0 * i as f64, 102 + i, 1, "train", 2 + i, 100);
        }
        let p = progress(&conn, Some(true), t + 3700.0).unwrap();
        assert_eq!(p.s_per_step, Some(2.0));
    }

    #[test]
    fn speed_counts_batches_between_steps() {
        // Gradient accumulation over 8 batches at 2.5 s/batch, heartbeats every 2 or 3 batches: 20 s per step,
        // although most heartbeat intervals advance no step
        let conn = store();
        set_meta(&conn, "status", "running".into());
        set_meta(&conn, "schedule", serde_json::json!({"num_training_batches": 800, "accumulate_grad_batches": 8}));
        let mut batch = 0;
        for i in 0..100 {
            batch += if i % 2 == 0 { 2 } else { 3 };
            beat(&conn, 1000.0 + 2.5 * batch as f64, batch / 8, 0, "train", batch, 800);
        }
        let p = progress(&conn, Some(true), 1000.0 + 2.5 * batch as f64).unwrap();
        assert_eq!(p.s_per_step, Some(20.0));
    }

    #[test]
    fn scalars_dedup_and_downsample() {
        let conn = store();
        conn.execute("INSERT INTO tags VALUES (1, 'loss')", []).unwrap();
        for (step, v) in [(1, 1.0), (2, 2.0), (2, 3.0), (3, f64::NAN), (4, 5.0)] {
            let v = if v.is_nan() { None } else { Some(v) };
            conn.execute("INSERT INTO scalars VALUES (1, ?, 0, ?)", params![step, v]).unwrap();
        }
        let s = scalars(&conn, "loss").unwrap();
        assert_eq!(s.iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(), [(1, Some(1.0)), (2, Some(3.0)), (3, None), (4, Some(5.0))]);
        let d = downsample(&s, 2);
        assert_eq!(d.iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(), [(2, Some(2.0)), (4, Some(5.0))]);
        assert_eq!(downsample(&s, 10).len(), 4);
        let t = tags(&conn).unwrap();
        assert_eq!((t[0].count, t[0].last_step, t[0].last_value), (5, Some(4), Some(5.0)));
    }
}
