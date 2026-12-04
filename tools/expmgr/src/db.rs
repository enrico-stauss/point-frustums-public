//! The central database: experiments (managed and imported), their place in the queue, and jobs (creation,
//! validation, rendering, import). Each run's metrics live in a separate store (see metrics.rs).

use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,                 -- managed | imported
    status TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    parent TEXT,                        -- the experiment it was forked from
    base_ref TEXT,                      -- what the branch was created from (as given)
    base_commit TEXT,                   -- ... resolved to a commit
    branch TEXT,
    worktree TEXT,
    run_dir TEXT,
    metrics_db TEXT,
    queue_pos REAL,
    created REAL NOT NULL,
    queued_at REAL,
    started REAL,
    ended REAL,
    pid INTEGER,
    snapshot_commit TEXT,
    exit_code INTEGER,
    error TEXT,
    options TEXT NOT NULL DEFAULT '{}', -- JSON: environment of the launcher (point cloud samples, ...)
    stop_requested INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    experiment TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,               -- running | done | failed
    created REAL NOT NULL,
    ended REAL,
    log TEXT NOT NULL DEFAULT '',
    result TEXT
);
";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// The worktree, branch and config are being prepared
    Creating,
    /// Editable; waits for Start
    Draft,
    /// Started: config validated, waits for its turn
    Queued,
    /// Its turn: snapshot of the worktree, extension, launch
    Preparing,
    Running,
    /// Stop requested, waiting for the process to exit
    Stopping,
    Finished,
    Failed,
    Stopped,
    /// Creation failed
    Error,
    /// A TensorBoard run imported read-only
    Imported,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Creating => "creating",
            Status::Draft => "draft",
            Status::Queued => "queued",
            Status::Preparing => "preparing",
            Status::Running => "running",
            Status::Stopping => "stopping",
            Status::Finished => "finished",
            Status::Failed => "failed",
            Status::Stopped => "stopped",
            Status::Error => "error",
            Status::Imported => "imported",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "creating" => Status::Creating,
            "draft" => Status::Draft,
            "queued" => Status::Queued,
            "preparing" => Status::Preparing,
            "running" => Status::Running,
            "stopping" => Status::Stopping,
            "finished" => Status::Finished,
            "failed" => Status::Failed,
            "stopped" => Status::Stopped,
            "error" => Status::Error,
            "imported" => Status::Imported,
            _ => bail!("unknown status {s}"),
        })
    }

    /// The config and code may be edited
    pub fn editable(self) -> bool {
        matches!(self, Status::Draft | Status::Queued | Status::Error)
    }

    /// A process exists (or is about to)
    pub fn active(self) -> bool {
        matches!(self, Status::Preparing | Status::Running | Status::Stopping)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Experiment {
    pub id: i64,
    pub name: String,
    pub kind: String,
    pub status: Status,
    pub description: String,
    pub parent: Option<String>,
    pub base_ref: Option<String>,
    pub base_commit: Option<String>,
    pub branch: Option<String>,
    pub worktree: Option<String>,
    pub run_dir: Option<String>,
    pub metrics_db: Option<String>,
    pub queue_pos: Option<f64>,
    pub created: f64,
    pub queued_at: Option<f64>,
    pub started: Option<f64>,
    pub ended: Option<f64>,
    pub pid: Option<i64>,
    pub snapshot_commit: Option<String>,
    pub exit_code: Option<i64>,
    pub error: Option<String>,
    pub options: serde_json::Value,
    pub stop_requested: bool,
    pub archived: bool,
}

const COLUMNS: &str = "id, name, kind, status, description, parent, base_ref, base_commit, branch, worktree, run_dir, \
    metrics_db, queue_pos, created, queued_at, started, ended, pid, snapshot_commit, exit_code, error, options, \
    stop_requested, archived";

fn experiment_from_row(row: &Row) -> rusqlite::Result<Experiment> {
    let status: String = row.get(3)?;
    let options: String = row.get(21)?;
    Ok(Experiment {
        id: row.get(0)?,
        name: row.get(1)?,
        kind: row.get(2)?,
        status: Status::parse(&status).unwrap_or(Status::Error),
        description: row.get(4)?,
        parent: row.get(5)?,
        base_ref: row.get(6)?,
        base_commit: row.get(7)?,
        branch: row.get(8)?,
        worktree: row.get(9)?,
        run_dir: row.get(10)?,
        metrics_db: row.get(11)?,
        queue_pos: row.get(12)?,
        created: row.get(13)?,
        queued_at: row.get(14)?,
        started: row.get(15)?,
        ended: row.get(16)?,
        pid: row.get(17)?,
        snapshot_commit: row.get(18)?,
        exit_code: row.get(19)?,
        error: row.get(20)?,
        options: serde_json::from_str(&options).unwrap_or(serde_json::json!({})),
        stop_requested: row.get::<_, i64>(22)? != 0,
        archived: row.get::<_, i64>(23)? != 0,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct Job {
    pub id: i64,
    pub experiment: Option<String>,
    pub kind: String,
    pub status: String,
    pub created: f64,
    pub ended: Option<f64>,
    pub log: String,
    pub result: Option<serde_json::Value>,
}

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub struct Db {
    pub conn: Connection,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).with_context(|| format!("open {path:?}"))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "busy_timeout", 10000)?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self { conn })
    }

    pub fn list(&self, include_archived: bool) -> Result<Vec<Experiment>> {
        let sql = format!(
            "SELECT {COLUMNS} FROM experiments {} ORDER BY created DESC",
            if include_archived { "" } else { "WHERE archived = 0" }
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], experiment_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn get(&self, name: &str) -> Result<Option<Experiment>> {
        Ok(self
            .conn
            .query_row(&format!("SELECT {COLUMNS} FROM experiments WHERE name = ?"), [name], experiment_from_row)
            .optional()?)
    }

    pub fn must_get(&self, name: &str) -> Result<Experiment> {
        self.get(name)?.with_context(|| format!("no experiment named {name}"))
    }

    pub fn with_status(&self, status: Status) -> Result<Vec<Experiment>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {COLUMNS} FROM experiments WHERE status = ? ORDER BY queue_pos, created"
        ))?;
        let rows = stmt.query_map([status.as_str()], experiment_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_managed(
        &self,
        name: &str,
        description: &str,
        parent: Option<&str>,
        base_ref: &str,
        branch: &str,
        worktree: &str,
        run_dir: &str,
        options: &serde_json::Value,
    ) -> Result<()> {
        let metrics_db = format!("{run_dir}/metrics.db");
        self.conn.execute(
            "INSERT INTO experiments (name, kind, status, description, parent, base_ref, branch, worktree, run_dir, \
             metrics_db, created, options) VALUES (?, 'managed', 'creating', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![name, description, parent, base_ref, branch, worktree, run_dir, metrics_db, now(), options.to_string()],
        )?;
        Ok(())
    }

    /// Insert or update an imported run (its metrics store is replaced by every import)
    pub fn upsert_imported(&self, name: &str, source: &str, metrics_db: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO experiments (name, kind, status, run_dir, metrics_db, created) \
             VALUES (?, 'imported', 'imported', ?, ?, ?) \
             ON CONFLICT(name) DO UPDATE SET metrics_db = excluded.metrics_db WHERE kind = 'imported'",
            params![name, source, metrics_db, now()],
        )?;
        Ok(())
    }

    pub fn set_status(&self, name: &str, status: Status) -> Result<()> {
        self.conn.execute("UPDATE experiments SET status = ? WHERE name = ?", params![status.as_str(), name])?;
        Ok(())
    }

    /// Update arbitrary columns (names are compile-time constants of the callers)
    pub fn update(&self, name: &str, assignments: &[(&str, rusqlite::types::Value)]) -> Result<()> {
        if assignments.is_empty() {
            return Ok(());
        }
        let set: Vec<String> = assignments.iter().map(|(column, _)| format!("{column} = ?")).collect();
        let sql = format!("UPDATE experiments SET {} WHERE name = ?", set.join(", "));
        let mut values: Vec<rusqlite::types::Value> = assignments.iter().map(|(_, v)| v.clone()).collect();
        values.push(name.to_string().into());
        self.conn.execute(&sql, rusqlite::params_from_iter(values))?;
        Ok(())
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        self.conn.execute("DELETE FROM experiments WHERE name = ?", [name])?;
        Ok(())
    }

    /// Append to the end of the queue
    pub fn enqueue(&self, name: &str) -> Result<()> {
        let max: Option<f64> =
            self.conn.query_row("SELECT MAX(queue_pos) FROM experiments WHERE status = 'queued'", [], |r| r.get(0))?;
        self.conn.execute(
            "UPDATE experiments SET status = 'queued', queue_pos = ?, queued_at = ?, error = NULL WHERE name = ?",
            params![max.unwrap_or(0.0) + 1.0, now(), name],
        )?;
        Ok(())
    }

    /// Set the order of the queue; `names` must be exactly the queued experiments
    pub fn reorder(&mut self, names: &[String]) -> Result<()> {
        let queued: std::collections::BTreeSet<String> =
            self.with_status(Status::Queued)?.into_iter().map(|e| e.name).collect();
        let given: std::collections::BTreeSet<String> = names.iter().cloned().collect();
        if queued != given || given.len() != names.len() {
            bail!("the new order must contain each queued experiment exactly once (queued: {queued:?})");
        }
        let tx = self.conn.transaction()?;
        for (i, name) in names.iter().enumerate() {
            tx.execute("UPDATE experiments SET queue_pos = ? WHERE name = ?", params![(i + 1) as f64, name])?;
        }
        tx.commit()?;
        Ok(())
    }

    // --- jobs --------------------------------------------------------------------------------------------------------
    pub fn job_start(&self, experiment: Option<&str>, kind: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO jobs (experiment, kind, status, created) VALUES (?, ?, 'running', ?)",
            params![experiment, kind, now()],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn job_end(&self, id: i64, ok: bool, log: &str, result: Option<&serde_json::Value>) -> Result<()> {
        let tail: String = {
            let chars: Vec<char> = log.chars().collect();
            chars[chars.len().saturating_sub(20000)..].iter().collect()
        };
        self.conn.execute(
            "UPDATE jobs SET status = ?, ended = ?, log = ?, result = ? WHERE id = ?",
            params![if ok { "done" } else { "failed" }, now(), tail, result.map(|r| r.to_string()), id],
        )?;
        Ok(())
    }

    pub fn jobs(&self, experiment: Option<&str>, limit: usize) -> Result<Vec<Job>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, experiment, kind, status, created, ended, log, result FROM jobs \
             WHERE (?1 IS NULL OR experiment = ?1) ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![experiment, limit as i64], |r| {
            let result: Option<String> = r.get(7)?;
            Ok(Job {
                id: r.get(0)?,
                experiment: r.get(1)?,
                kind: r.get(2)?,
                status: r.get(3)?,
                created: r.get(4)?,
                ended: r.get(5)?,
                log: r.get(6)?,
                result: result.and_then(|s| serde_json::from_str(&s).ok()),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Jobs left running by a previous server process can never finish
    pub fn fail_orphaned_jobs(&self) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET status = 'failed', ended = ?, log = log || '\n(server restarted)' WHERE status = 'running'",
            [now()],
        )?;
        Ok(())
    }
}

/// Experiment names become directory and branch names
pub fn validate_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 80
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !name.starts_with(['.', '-'])
        && !name.contains("..")
        && !name.ends_with(".lock");
    if !ok {
        bail!("invalid name {name:?}: use letters, digits, '-', '_' and '.' (not leading), at most 80 characters");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("x.db")).unwrap();
        (dir, db)
    }

    #[test]
    fn queue_order_and_reorder() {
        let (_dir, mut db) = db();
        for name in ["a", "b", "c"] {
            db.insert_managed(name, "", None, "main", "exp/x", "/w", "/r", &serde_json::json!({})).unwrap();
            db.set_status(name, Status::Draft).unwrap();
        }
        db.enqueue("b").unwrap();
        db.enqueue("a").unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["b", "a"]);
        db.reorder(&["a".into(), "b".into()]).unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["a", "b"]);
        assert!(db.reorder(&["a".into()]).is_err());
        assert!(db.reorder(&["a".into(), "b".into(), "c".into()]).is_err());
        assert!(db.reorder(&["a".into(), "a".into()]).is_err());
        // Re-enqueueing appends at the end
        db.set_status("a", Status::Draft).unwrap();
        db.enqueue("a").unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["b", "a"]);
    }

    #[test]
    fn imported_runs_do_not_overwrite_managed_experiments() {
        let (_dir, db) = db();
        db.insert_managed("x", "", None, "main", "exp/x", "/w", "/r", &serde_json::json!({})).unwrap();
        db.upsert_imported("x", "/legacy/x", "/state/x.db").unwrap();
        let e = db.must_get("x").unwrap();
        assert_eq!((e.kind.as_str(), e.metrics_db.as_deref()), ("managed", Some("/r/metrics.db")));
        db.upsert_imported("y", "/legacy/y", "/state/y.db").unwrap();
        db.upsert_imported("y", "/legacy/y", "/state/y2.db").unwrap();
        assert_eq!(db.must_get("y").unwrap().metrics_db.as_deref(), Some("/state/y2.db"));
    }

    #[test]
    fn names() {
        for ok in ["cmp-max", "a.b_c-1", "X"] {
            validate_name(ok).unwrap();
        }
        for bad in ["", "-a", ".a", "a/b", "a..b", "a b", "a.lock", "ä"] {
            assert!(validate_name(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn jobs_roundtrip() {
        let (_dir, db) = db();
        let id = db.job_start(Some("x"), "validate").unwrap();
        db.job_end(id, false, "boom", Some(&serde_json::json!({"a": 1}))).unwrap();
        let jobs = db.jobs(Some("x"), 10).unwrap();
        assert_eq!((jobs[0].status.as_str(), jobs[0].log.as_str()), ("failed", "boom"));
        db.job_start(None, "import").unwrap();
        db.fail_orphaned_jobs().unwrap();
        assert!(db.jobs(None, 10).unwrap().iter().all(|j| j.status == "failed"));
    }
}
