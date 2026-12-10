//! Object ledgers (written by `python -m expmgr.ledger`): per checkpoint every annotated object of a fixed frame set
//! with the score at which the model finds it, every detection and the context probes. Stored as
//! `<run dir>/ledgers/<file>.db`; two ledgers of the same frames make the object duel of the web UI.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Map, Value};

pub fn dir(run_dir: &Path) -> PathBuf {
    run_dir.join("ledgers")
}

/// A ledger file name: `[A-Za-z0-9._-]+.db`, no path components
pub fn check_name(file: &str) -> Result<()> {
    if !file.ends_with(".db") || file.starts_with('.') || !file.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        bail!("invalid ledger name {file}");
    }
    Ok(())
}

fn open(path: &Path) -> Result<Connection> {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("open {}", path.display()))
}

/// The frames already written to a ledger that is being generated (its .partial file), None if it is not readable
/// (not created yet, or locked by a write at this moment)
pub fn partial_frames(path: &Path) -> Option<i64> {
    if !path.is_file() {
        return None;
    }
    let conn = open(path).ok()?;
    conn.busy_timeout(std::time::Duration::from_millis(200)).ok()?;
    conn.query_row("SELECT count(*) FROM frames", [], |r| r.get(0)).ok()
}

pub fn meta(conn: &Connection) -> Result<Map<String, Value>> {
    let mut stmt = conn.prepare("SELECT key, value FROM meta")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
    let mut out = Map::new();
    for row in rows {
        let (k, v) = row?;
        out.insert(k, serde_json::from_str(&v).unwrap_or(Value::String(v)));
    }
    Ok(out)
}

/// The finished ledgers of a run directory (files still being written end in `.partial`)
pub fn list(run_dir: &Path) -> Vec<Value> {
    let Ok(entries) = std::fs::read_dir(dir(run_dir)) else { return vec![] };
    let mut out = vec![];
    for entry in entries.flatten() {
        let file = entry.file_name().to_string_lossy().to_string();
        if check_name(&file).is_err() {
            continue;
        }
        let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if let Ok(m) = open(&entry.path()).and_then(|c| meta(&c)) {
            out.push(json!({"file": file, "bytes": bytes, "meta": m}));
        }
    }
    out.sort_by(|a, b| b["meta"]["created"].as_f64().partial_cmp(&a["meta"]["created"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    out
}

fn round(x: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (x * f).round() / f
}

/// A table as columns (`{column: [values]}`), floats rounded to `digits`
fn columns(conn: &Connection, sql: &str, digits: i32) -> Result<Value> {
    let mut stmt = conn.prepare(sql)?;
    let names: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
    let mut cols: Vec<Vec<Value>> = vec![vec![]; names.len()];
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        for (i, col) in cols.iter_mut().enumerate() {
            let v = match row.get_ref(i)? {
                rusqlite::types::ValueRef::Null => Value::Null,
                rusqlite::types::ValueRef::Integer(x) => json!(x),
                rusqlite::types::ValueRef::Real(x) => json!(round(x, digits)),
                rusqlite::types::ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
                rusqlite::types::ValueRef::Blob(_) => Value::Null,
            };
            col.push(v);
        }
    }
    Ok(Value::Object(names.into_iter().zip(cols.into_iter().map(Value::Array)).collect()))
}

/// Everything the duel needs: the meta, the frames, all objects and the detections (without their boxes)
pub fn load(path: &Path) -> Result<Value> {
    let conn = open(path)?;
    let has_void = conn.prepare("SELECT score_void FROM objects LIMIT 1").is_ok();
    let void = if has_void { ", score_void" } else { "" };
    Ok(json!({
        "meta": meta(&conn)?,
        "frames": columns(&conn, "SELECT idx, sample, scene, n_points FROM frames ORDER BY idx", 3)?,
        "objects": columns(&conn, &format!("SELECT frame, k, cls, x, y, z, w, l, h, yaw, npts, score, dist, score_ghost, score_solo{void} FROM objects ORDER BY frame, k"), 3)?,
        "dets": columns(&conn, "SELECT frame, cls, score, obj FROM dets ORDER BY frame, k", 3)?,
    }))
}

/// One frame: the detections with their boxes and the objects (for the viewer)
pub fn frame(path: &Path, idx: i64) -> Result<Value> {
    let conn = open(path)?;
    let row = conn.query_row("SELECT sample, scene, n_points FROM frames WHERE idx = ?", [idx], |r| {
        Ok(json!({"sample": r.get::<_, Option<String>>(0)?, "scene": r.get::<_, Option<String>>(1)?, "n_points": r.get::<_, i64>(2)?}))
    });
    let mut out = row.with_context(|| format!("no frame {idx}"))?;
    out["dets"] = columns(&conn, &format!("SELECT k, cls, score, x, y, z, w, l, h, yaw, obj FROM dets WHERE frame = {idx} ORDER BY k"), 3)?;
    out["objects"] = columns(&conn, &format!("SELECT k, cls, x, y, z, w, l, h, yaw, npts, score FROM objects WHERE frame = {idx} ORDER BY k"), 3)?;
    // The camera images of the frame (ledgers since the camera views; none if the images are not on disk)
    let views: Option<String> = conn.query_row("SELECT views FROM cameras WHERE frame = ?", [idx], |r| r.get(0)).ok();
    out["cameras"] = views.and_then(|v| serde_json::from_str(&v).ok()).unwrap_or(json!([]));
    Ok(out)
}

/// A camera image of the nuScenes data: `samples/CAM_*/<file>.jpg` or `sweeps/CAM_*/<file>.jpg` under one of the data
/// roots of the repository's .data-root.yaml (NuScenes: {version: root})
pub fn camera_file(repo: &Path, file: &str) -> Result<PathBuf> {
    let parts: Vec<&str> = file.split('/').collect();
    let ok = parts.len() == 3
        && matches!(parts[0], "samples" | "sweeps")
        && parts[1].starts_with("CAM_")
        && parts[1].chars().all(|c| c.is_ascii_uppercase() || c == '_')
        && parts[2].ends_with(".jpg")
        && !parts[2].starts_with('.')
        && parts[2].chars().all(|c| c.is_ascii_alphanumeric() || "._-+".contains(c));
    if !ok {
        bail!("not a camera image path: {file}");
    }
    let text = std::fs::read_to_string(repo.join(".data-root.yaml")).context("no .data-root.yaml")?;
    let roots: serde_yaml::Value = serde_yaml::from_str(&text)?;
    let mut seen = vec![];
    if let Some(map) = roots.get("NuScenes").and_then(|v| v.as_mapping()) {
        for root in map.values().filter_map(|v| v.as_str()) {
            if seen.contains(&root) {
                continue;
            }
            seen.push(root);
            let path = Path::new(root).join(file);
            if path.is_file() {
                return Ok(path);
            }
        }
    }
    bail!("{file} is not on disk")
}

/// The compressed point records of a frame (see python/expmgr/pointcloud.py)
pub fn points(path: &Path, idx: i64) -> Result<Vec<u8>> {
    let conn = open(path)?;
    conn.query_row("SELECT points FROM frames WHERE idx = ?", [idx], |r| r.get(0)).with_context(|| format!("no frame {idx}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir.join("ledgers")).unwrap();
        let path = dir.join("ledgers/a.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE frames (idx INTEGER PRIMARY KEY, sample TEXT, scene TEXT, n_points INTEGER, points BLOB);
             CREATE TABLE objects (frame INTEGER, k INTEGER, cls INTEGER, x REAL, y REAL, z REAL, w REAL, l REAL, h REAL,
                 yaw REAL, npts INTEGER, score REAL, dist REAL, det INTEGER, score_ghost REAL, score_solo REAL, score_void REAL);
             CREATE TABLE dets (frame INTEGER, k INTEGER, cls INTEGER, score REAL, x REAL, y REAL, z REAL, w REAL, l REAL,
                 h REAL, yaw REAL, obj INTEGER);
             INSERT INTO meta VALUES ('frames', '1'), ('created', '5.0');
             INSERT INTO frames VALUES (7, 'tok', 'scene-1', 3, x'0102');
             INSERT INTO objects VALUES (7, 0, 1, 1.23456, 2, 0, 1, 4, 1.5, 0.1, 12, 0.81234, 0.3, 0, 0.1, 0.7, NULL);
             INSERT INTO dets VALUES (7, 0, 1, 0.81234, 1, 2, 0, 1, 4, 1.5, 0.1, 0), (7, 1, 2, 0.2, 9, 9, 0, 1, 1, 1, 0, -1);",
        )
        .unwrap();
        path
    }

    #[test]
    fn list_load_frame_points() {
        let tmp = tempfile::tempdir().unwrap();
        let path = ledger(tmp.path());
        std::fs::write(tmp.path().join("ledgers/b.db.partial"), b"").unwrap();
        let all = list(tmp.path());
        assert_eq!(all.len(), 1);
        assert_eq!(all[0]["file"], "a.db");
        assert_eq!(all[0]["meta"]["frames"], 1);
        let l = load(&path).unwrap();
        assert_eq!(l["objects"]["x"][0], 1.235);
        assert_eq!(l["objects"]["score_void"][0], Value::Null);
        assert_eq!(l["dets"]["obj"], json!([0, -1]));
        assert_eq!(l["frames"]["sample"][0], "tok");
        let f = frame(&path, 7).unwrap();
        assert_eq!(f["dets"]["cls"], json!([1, 2]));
        assert!(frame(&path, 8).is_err());
        assert_eq!(points(&path, 7).unwrap(), vec![1, 2]);
    }

    #[test]
    fn camera_files_stay_in_the_data_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("nuscenes");
        std::fs::create_dir_all(root.join("samples/CAM_FRONT")).unwrap();
        std::fs::write(root.join("samples/CAM_FRONT/a__CAM_FRONT__1.jpg"), b"jpg").unwrap();
        std::fs::write(tmp.path().join(".data-root.yaml"), format!("NuScenes:\n  v1.0-mini: {}\n", root.display())).unwrap();
        assert!(camera_file(tmp.path(), "samples/CAM_FRONT/a__CAM_FRONT__1.jpg").unwrap().is_file());
        for bad in ["samples/CAM_FRONT/../../x.jpg", "samples/LIDAR_TOP/a.jpg", "samples/CAM_FRONT/a.png", "/etc/x.jpg",
                    "samples/CAM_FRONT/missing.jpg", "a/CAM_FRONT/b.jpg"] {
            assert!(camera_file(tmp.path(), bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn partial_frames_counts_the_written_frames() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db.partial");
        assert_eq!(partial_frames(&path), None);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE frames (idx INTEGER PRIMARY KEY, sample TEXT, scene TEXT, n_points INTEGER, points BLOB);
                            INSERT INTO frames (idx) VALUES (0), (3), (6);").unwrap();
        assert_eq!(partial_frames(&path), Some(3));
    }

    #[test]
    fn names() {
        assert!(check_name("last-val-600.db").is_ok());
        for bad in ["../x.db", "a/b.db", ".db", "x.txt", "x.db.partial"] {
            assert!(check_name(bad).is_err(), "{bad}");
        }
    }
}
