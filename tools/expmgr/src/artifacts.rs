//! A run's artifacts (python/expmgr/artifacts.py): data of any media type under a key and a step. What it holds is not
//! interpreted here; the project's views do that (views.rs).

use std::collections::BTreeMap;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use serde_json::{Value, json};

/// The most artifacts of one list, the newest steps first
const LIST_MAX: usize = 2000;

#[derive(Serialize)]
struct Artifact {
    id: i64,
    media_type: String,
    key: String,
    step: i64,
    wall_time: f64,
    meta: Value,
    bytes: i64,
}

/// A store from before the table has none
fn any(conn: &Connection) -> Result<bool> {
    Ok(conn.table_exists(None::<&str>, "artifacts")?)
}

/// `{types: {media type: how many}, skipped: what was left out for its size, artifacts}`; `media_types`: only these in
/// the list (separated by commas; empty: all)
pub fn list(conn: &Connection, media_types: &str, limit: usize) -> Result<Value> {
    let (mut types, mut artifacts) = (BTreeMap::new(), vec![]);
    if any(conn)? {
        let mut stmt = conn.prepare("SELECT media_type, COUNT(*) FROM artifacts GROUP BY media_type")?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
            let (media_type, n) = row?;
            types.insert(media_type, n);
        }
        let mut stmt = conn.prepare(
            "SELECT id, media_type, key, step, wall_time, meta, length(data) FROM artifacts \
             WHERE ?1 = '' OR instr(',' || ?1 || ',', ',' || media_type || ',') ORDER BY step DESC, id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map((media_types, limit.min(LIST_MAX) as i64), |r| {
            Ok(Artifact {
                id: r.get(0)?,
                media_type: r.get(1)?,
                key: r.get(2)?,
                step: r.get(3)?,
                wall_time: r.get(4)?,
                meta: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or_default(),
                bytes: r.get(6)?,
            })
        })?;
        artifacts = rows.collect::<rusqlite::Result<Vec<_>>>()?;
    }
    Ok(json!({"types": types, "skipped": crate::metrics::meta_key(conn, "artifacts_skipped")?, "artifacts": artifacts}))
}

/// The media type and the bytes of an artifact
pub fn read(conn: &Connection, id: i64) -> Result<Option<(String, Vec<u8>)>> {
    if !any(conn)? {
        return Ok(None);
    }
    Ok(conn.query_row("SELECT media_type, data FROM artifacts WHERE id = ?", [id], |r| Ok((r.get(0)?, r.get(1)?))).optional()?)
}

/// Delete one artifact, or all of a media type. Returns how many
pub fn delete(conn: &Connection, id: Option<i64>, media_type: Option<&str>) -> Result<usize> {
    if !any(conn)? {
        return Ok(0);
    }
    Ok(conn.execute("DELETE FROM artifacts WHERE id = ?1 OR media_type = ?2", (id, media_type))?)
}
