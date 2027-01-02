//! The central database: experiments (managed and imported), their place in the queue, and jobs (creation,
//! validation, rendering, import). Each run's metrics live in a separate store (see metrics.rs).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rusqlite::config::DbConfig;
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

mod version;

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
CREATE TABLE IF NOT EXISTS groups (
    name TEXT PRIMARY KEY,
    baseline TEXT,                      -- the id of the group's baseline experiment
    description TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL
);
-- Scheduler state that survives restarts (queue_hold: JSON {reason, since} while the queue waits for the user)
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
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
-- Dataset descriptors (datasets.rs): the last valid content of each file, and why the current one is not read
CREATE TABLE IF NOT EXISTS datasets (
    path TEXT PRIMARY KEY,
    id TEXT,                            -- <family>/<version> of the last valid content
    descriptor TEXT,                    -- the last valid content (JSON)
    mtime INTEGER,                      -- of the file when it was read (ns), with its size: re-read when either changes
    size INTEGER,
    ingested REAL NOT NULL,
    error TEXT                          -- unknown major, not JSON, gone, ...
);
-- Every split of a stream copy a descriptor reported (kept after the stream grew, so that old runs stay resolvable)
CREATE TABLE IF NOT EXISTS dataset_snapshots (
    dataset TEXT NOT NULL,
    stream TEXT NOT NULL,
    location TEXT NOT NULL,
    split TEXT NOT NULL,
    fingerprint TEXT NOT NULL,          -- sha1:<hex> of the split's index.json
    items INTEGER,
    parts TEXT NOT NULL DEFAULT '[]',   -- JSON: the parts done at that fingerprint
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    PRIMARY KEY (dataset, stream, location, split, fingerprint)
);
-- How the web UI shows an experiment (compared runs, smoothing, log axes, ...): a JSON object the UI owns; the server
-- keeps it whole (keys it does not know included) so that every device sees the same view
CREATE TABLE IF NOT EXISTS view_settings (
    experiment TEXT PRIMARY KEY,
    json TEXT NOT NULL,
    updated REAL NOT NULL
);
-- What happened, for listeners (GET /api/events, `expmgr watch`): a status change of an experiment or a job, the
-- queue held or released. Written by triggers, so that no code path that changes a status can forget its event (that of
-- the experiments: EXPERIMENT_EVENTS)
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    kind TEXT NOT NULL,                 -- experiment.<status> | job.<status> | queue.held | queue.released
    experiment TEXT,
    job INTEGER,
    data TEXT NOT NULL DEFAULT '{}'     -- JSON: the status before, the error, the exit code, the job's kind, ...
);
CREATE TRIGGER IF NOT EXISTS event_job AFTER UPDATE OF status ON jobs
WHEN NEW.status IS NOT OLD.status BEGIN
    INSERT INTO events (at, kind, experiment, job, data) VALUES ((julianday('now') - 2440587.5) * 86400.0,
        'job.' || NEW.status, NEW.experiment, NEW.id, json_object('from', OLD.status, 'job_kind', NEW.kind));
END;
CREATE TRIGGER IF NOT EXISTS event_queue_held AFTER INSERT ON state WHEN NEW.key = 'queue_hold' BEGIN
    INSERT INTO events (at, kind, data) VALUES ((julianday('now') - 2440587.5) * 86400.0, 'queue.held', NEW.value);
END;
CREATE TRIGGER IF NOT EXISTS event_queue_released AFTER DELETE ON state WHEN OLD.key = 'queue_hold' BEGIN
    INSERT INTO events (at, kind) VALUES ((julianday('now') - 2440587.5) * 86400.0, 'queue.released');
END;
";

/// The trigger of the experiments' events. It names a column that `migrate` adds, so it is made there
const EXPERIMENT_EVENTS: &str = "
DROP TRIGGER IF EXISTS event_experiment;
CREATE TRIGGER event_experiment AFTER UPDATE OF status ON experiments
WHEN NEW.status IS NOT OLD.status BEGIN
    INSERT INTO events (at, kind, experiment, data) VALUES ((julianday('now') - 2440587.5) * 86400.0,
        'experiment.' || NEW.status, NEW.name,
        json_object('from', OLD.status, 'error', NEW.error, 'exit_code', NEW.exit_code, 'owner', NEW.owner));
END;";

/// How many events the central DB keeps (the oldest go at startup)
pub const EVENTS_KEPT: i64 = 20_000;

/// Something that happened (see the `events` table)
#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub id: i64,
    pub at: f64,
    pub kind: String,
    pub experiment: Option<String>,
    pub job: Option<i64>,
    pub data: serde_json::Value,
}

/// Whether an event kind matches a pattern: the kind itself, `<prefix>.*`, `*.<suffix>` or `*`
pub fn kind_matches(pattern: &str, kind: &str) -> bool {
    let pattern = pattern.trim();
    if pattern == "*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix(".*") {
        return kind.split_once('.').is_some_and(|(p, _)| p == prefix);
    }
    if let Some(suffix) = pattern.strip_prefix("*.") {
        return kind.split_once('.').is_some_and(|(_, s)| s == suffix);
    }
    pattern == kind
}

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
    /// The process vanished without shutting down (machine crash, reboot, killed): can be resumed from a checkpoint
    Interrupted,
    /// Creation failed
    Error,
    /// A TensorBoard run imported read-only. Always paired with `kind = "imported"`; checks test the kind, this status
    /// only labels the row (its live phase is in the progress)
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
            Status::Interrupted => "interrupted",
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
            "interrupted" => Status::Interrupted,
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
    /// When the current stop stage began (the tick escalates SIGINT -> SIGTERM -> SIGKILL from this timestamp)
    pub stop_requested_at: Option<f64>,
    /// Requested stop escalation stage (0 adapter signal, 1 SIGTERM, 2 SIGKILL)
    pub stop_stage: u8,
    pub archived: bool,
    /// The group (first part of the id `<group>/<name>`)
    pub group: String,
    /// The config file inside the worktree (`experiments/<group>/<name>/config.yaml`; `experiment.yaml` before groups)
    pub config_rel: String,
    /// Where the training runs: `local`, or (later) a host alias
    pub executor: String,
    /// The executor's handle of the training process (executor::Handle as JSON); before it existed, `pid` and
    /// `started` stand for it
    pub executor_state: Option<serde_json::Value>,
    /// The adapter it started with (JSON), read through `App::adapter_of`; None before its first start
    #[serde(skip)]
    pub adapter: Option<String>,
    /// The user who created it, or whom it was handed to (users.rs); None: nobody's
    pub owner: Option<String>,
}

impl Experiment {
    /// Its code worktree, or why it has none and what to do
    pub fn worktree_dir(&self) -> Result<PathBuf> {
        self.worktree.as_deref().map(PathBuf::from).with_context(|| match self.kind.as_str() {
            "imported" => format!("{} is a TensorBoard import without code: choose the worktree to run it with, or fork it", self.name),
            _ => format!("{} has no worktree yet: wait until its creation finished (expmgr show {})", self.name, self.name),
        })
    }

    /// Its run directory, or why it has none and what to do
    pub fn run_path(&self) -> Result<PathBuf> {
        self.run_dir.as_deref().map(PathBuf::from).with_context(|| match self.kind.as_str() {
            "imported" => format!("{} is a TensorBoard import without a run directory: fork it to run it", self.name),
            _ => format!("{} has no run directory yet: wait until its creation finished (expmgr show {})", self.name, self.name),
        })
    }

    /// The name within the group (second part of the id)
    pub fn short(&self) -> &str {
        self.name.split_once('/').map_or(&self.name, |(_, n)| n)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Group {
    pub name: String,
    pub baseline: Option<String>,
    pub description: String,
    pub created: f64,
}

const COLUMNS: &str = "id, name, kind, status, description, parent, base_ref, base_commit, branch, worktree, run_dir, \
    metrics_db, queue_pos, created, queued_at, started, ended, pid, snapshot_commit, exit_code, error, options, \
    stop_requested, archived, grp, config_rel, executor, executor_state, stop_requested_at, stop_stage, adapter, owner";

fn experiment_from_row(row: &Row) -> rusqlite::Result<Experiment> {
    let status: String = row.get(3)?;
    let options: String = row.get(21)?;
    Ok(Experiment {
        id: row.get(0)?,
        name: row.get(1)?,
        kind: row.get(2)?,
        status: Status::parse(&status).unwrap_or_else(|_| {
            tracing::warn!("experiment {:?}: unknown status {status:?} (a newer expmgr wrote it?); shown as error", row.get::<_, String>(1).unwrap_or_default());
            Status::Error
        }),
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
        options: serde_json::from_str(&options).unwrap_or_else(|err| {
            tracing::warn!("experiment {:?}: its options are not valid JSON ({err}); ignored", row.get::<_, String>(1).unwrap_or_default());
            serde_json::json!({})
        }),
        stop_requested: row.get::<_, i64>(22)? != 0,
        archived: row.get::<_, i64>(23)? != 0,
        group: row.get(24)?,
        config_rel: row.get(25)?,
        executor: row.get(26)?,
        executor_state: row.get::<_, Option<String>>(27)?.and_then(|t| serde_json::from_str(&t).ok()),
        stop_requested_at: row.get(28)?,
        stop_stage: row.get::<_, i64>(29)?.clamp(0, 2) as u8,
        adapter: row.get(30)?,
        owner: row.get(31)?,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct Job {
    pub id: i64,
    pub experiment: Option<String>,
    pub kind: String,
    /// running (also while it waits for its slot: `started` is null) | done | failed | cancelled
    pub status: String,
    pub created: f64,
    pub ended: Option<f64>,
    pub log: String,
    pub result: Option<serde_json::Value>,
    /// Detached jobs (jobs/; the others run inside the server): when the process started
    pub started: Option<f64>,
    pub slot: Option<String>,
    pub executor: String,
    pub params: Option<serde_json::Value>,
    /// When a cancel was requested
    pub cancelled_at: Option<f64>,
    /// What runs (jobs::JobSpec); None for the jobs that run inside the server (create, validate, import)
    #[serde(skip)]
    pub spec: Option<serde_json::Value>,
    /// The executor's handle of the process (executor::Handle) once it started
    #[serde(skip)]
    pub executor_state: Option<serde_json::Value>,
    #[serde(skip)]
    pub log_path: Option<String>,
    #[serde(skip)]
    pub progress_path: Option<String>,
}

const JOB_COLUMNS: &str = "id, experiment, kind, status, created, ended, log, result, started, slot, executor, params, \
    cancelled_at, spec, executor_state, log_path, progress_path";

fn job_from_row(r: &Row) -> rusqlite::Result<Job> {
    let json = |i: usize| -> rusqlite::Result<Option<serde_json::Value>> {
        Ok(r.get::<_, Option<String>>(i)?.and_then(|s| serde_json::from_str(&s).ok()))
    };
    Ok(Job {
        id: r.get(0)?,
        experiment: r.get(1)?,
        kind: r.get(2)?,
        status: r.get(3)?,
        created: r.get(4)?,
        ended: r.get(5)?,
        log: r.get(6)?,
        result: json(7)?,
        started: r.get(8)?,
        slot: r.get(9)?,
        executor: r.get(10)?,
        params: json(11)?,
        cancelled_at: r.get(12)?,
        spec: json(13)?,
        executor_state: json(14)?,
        log_path: r.get(15)?,
        progress_path: r.get(16)?,
    })
}

/// A row of `datasets`
#[derive(Clone, Debug)]
pub struct DatasetRow {
    pub path: String,
    pub id: Option<String>,
    pub descriptor: Option<serde_json::Value>,
    pub mtime: Option<i64>,
    pub size: Option<i64>,
    pub ingested: f64,
    pub error: Option<String>,
}

/// A row of `dataset_snapshots`
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DatasetSnapshot {
    pub dataset: String,
    pub stream: String,
    pub location: String,
    pub split: String,
    pub fingerprint: String,
    pub items: Option<i64>,
    pub parts: Vec<String>,
    pub first_seen: f64,
    pub last_seen: f64,
}

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub struct Db {
    pub conn: Connection,
}

/// A consistent copy of a live database (`VACUUM INTO`, safe while the server writes it) for a read-only preview,
/// without the logins of the original (the preview pairs its own devices). Migrated here, being a copy: the server that
/// opens it then finds nothing to back up
pub fn snapshot(src: &Path, dst: &Path) -> Result<()> {
    let conn = Connection::open_with_flags(src, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("open {src:?}"))?;
    version::supported(&conn, src)?;
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{suffix}", dst.display()));
    }
    conn.execute("VACUUM INTO ?1", [dst.to_string_lossy()]).with_context(|| format!("snapshot {src:?} into {dst:?}"))?;
    let copy = Connection::open(dst)?;
    for table in ["sessions", "pairing_codes"] {
        let exists: bool = copy.query_row("SELECT count(*) > 0 FROM sqlite_master WHERE type = 'table' AND name = ?1", [table], |r| r.get(0))?;
        if exists {
            copy.execute(&format!("DELETE FROM {table}"), [])?;
        }
    }
    drop(copy);
    Db::open_and_migrate(dst, false)?;
    Ok(())
}

impl Db {
    /// Open the database at `path`, created or migrated as needed; one of a newer expmgr is refused and its files keep
    /// their content (SQLite may add its `-wal` and `-shm` next to them: a read-only connection would need them too)
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_and_migrate(path, true)
    }

    /// The hosts of the database at `path` for a command beside its server, which may be an older one: nothing is written,
    /// and above all nothing migrated. None of a database from before plugins has one
    pub fn hosts_beside_a_server(path: &Path) -> Result<Vec<crate::hosts::Host>> {
        if !path.exists() {
            return Ok(vec![]);
        }
        let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("open {path:?}"))?;
        conn.pragma_update(None, "busy_timeout", 10000)?;
        let db = Self { conn };
        if db.has_column("hosts", "provider")? { db.hosts() } else { Ok(vec![]) }
    }

    /// `backup`: keep a copy of a database that is migrated to a higher version (see version.rs)
    fn open_and_migrate(path: &Path, backup: bool) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).with_context(|| format!("open {path:?}"))?;
        conn.pragma_update(None, "busy_timeout", 10000)?;
        // If it is refused, closing the connection must not move a `-wal` left behind into the file either
        conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)?;
        version::supported(&conn, path)?;
        conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, false)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        let db = Self { conn };
        version::migrate(&db, path, backup)?;
        // Those of a training that still runs stay: its time counts from its start (`training_times`)
        db.conn.execute(
            "DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ? AND NOT EXISTS (SELECT 1 FROM experiments e
             WHERE e.name = events.experiment AND e.status IN ('preparing', 'running', 'stopping'))",
            [EVENTS_KEPT],
        )?;
        Ok(db)
    }

    // --- events ------------------------------------------------------------------------------------------------------
    /// The id of the newest event (0: none yet)
    pub fn last_event(&self) -> Result<i64> {
        Ok(self.conn.query_row("SELECT COALESCE(MAX(id), 0) FROM events", [], |r| r.get(0))?)
    }

    /// The events after `after` up to `upto` (both ids), oldest first, that match one of `kinds` (all if empty) and
    /// belong to `experiment` (if given); at most `limit`
    pub fn events(&self, after: i64, upto: i64, kinds: &[String], experiment: Option<&str>, limit: usize) -> Result<Vec<Event>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, at, kind, experiment, job, data FROM events WHERE id > ? AND id <= ? AND (?3 IS NULL OR experiment = ?3)
             ORDER BY id",
        )?;
        let rows = stmt.query_map(params![after, upto, experiment], |r| {
            Ok(Event {
                id: r.get(0)?,
                at: r.get(1)?,
                kind: r.get(2)?,
                experiment: r.get(3)?,
                job: r.get(4)?,
                data: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or_default(),
            })
        })?;
        let mut out = vec![];
        for e in rows {
            let e = e?;
            if kinds.is_empty() || kinds.iter().any(|k| kind_matches(k, &e.kind)) {
                out.push(e);
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Additive migrations of databases of earlier versions; for a change that is more than that, or whose values an
    /// older binary would misread, see `version::SCHEMA_VERSION`
    fn migrate(&self) -> Result<()> {
        // The executor of a training and its handle; rows from before ran locally. First: the group migration reads
        // experiments with every column
        if !self.has_column("experiments", "executor")? {
            self.conn.execute_batch(
                "ALTER TABLE experiments ADD COLUMN executor TEXT NOT NULL DEFAULT 'local';
                 ALTER TABLE experiments ADD COLUMN executor_state TEXT;",
            )?;
        }
        // When a stop was requested: the tick escalates its signals by this age, also after a server restart
        if !self.has_column("experiments", "stop_requested_at")? {
            self.conn.execute_batch("ALTER TABLE experiments ADD COLUMN stop_requested_at REAL;")?;
        }
        // Requested stop stage (0 adapter signal, 1 SIGTERM, 2 SIGKILL): survives restarts without shifting timestamps
        if !self.has_column("experiments", "stop_stage")? {
            self.conn.execute_batch("ALTER TABLE experiments ADD COLUMN stop_stage INTEGER NOT NULL DEFAULT 0;")?;
        }
        // The adapter an experiment started with; runs of before get the manifest's (`pin_adapters`)
        if !self.has_column("experiments", "adapter")? {
            self.conn.execute_batch("ALTER TABLE experiments ADD COLUMN adapter TEXT;")?;
        }
        // Whose it is; those from before are nobody's
        if !self.has_column("experiments", "owner")? {
            self.conn.execute_batch("ALTER TABLE experiments ADD COLUMN owner TEXT;")?;
        }
        // The events name the owner, those from before do not
        let named = "SELECT COUNT(*) > 0 FROM sqlite_master WHERE name = 'event_experiment' AND sql LIKE '%NEW.owner%'";
        if !self.conn.query_row(named, [], |r| r.get::<_, bool>(0))? {
            self.conn.execute_batch(EXPERIMENT_EVENTS)?;
        }
        // Detached jobs (jobs/): what runs, where, in which slot, and its files
        if !self.has_column("jobs", "spec")? {
            self.conn.execute_batch(
                "ALTER TABLE jobs ADD COLUMN spec TEXT;
                 ALTER TABLE jobs ADD COLUMN params TEXT;
                 ALTER TABLE jobs ADD COLUMN executor TEXT NOT NULL DEFAULT 'local';
                 ALTER TABLE jobs ADD COLUMN executor_state TEXT;
                 ALTER TABLE jobs ADD COLUMN log_path TEXT;
                 ALTER TABLE jobs ADD COLUMN progress_path TEXT;
                 ALTER TABLE jobs ADD COLUMN slot TEXT;
                 ALTER TABLE jobs ADD COLUMN started REAL;
                 ALTER TABLE jobs ADD COLUMN cancelled_at REAL;",
            )?;
        }
        // Hosts (hosts.rs): the columns of later phases come with their first use
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS hosts (
                alias TEXT PRIMARY KEY,     -- a Host of ~/.ssh/config (user, key and port stay there)
                workdir TEXT NOT NULL,
                gpus INTEGER,
                cuda_arch TEXT,             -- of the last check, as TORCH_CUDA_ARCH_LIST
                last_seen REAL,             -- the last successful check
                last_status TEXT            -- JSON: what the last check found, or its error
            );",
        )?;
        // The environment of a build on the host (JSON object), e.g. FORCE_CUDA=1
        if !self.has_column("hosts", "build_env")? {
            self.conn.execute_batch("ALTER TABLE hosts ADD COLUMN build_env TEXT;")?;
        }
        // Transfers and cost control: the bandwidth of a pull, the idle watchdog (minutes without a training, hours
        // without a poll) and its shutdown command (JSON argv; null: `sudo shutdown -h now`)
        if !self.has_column("hosts", "bwlimit_kbps")? {
            self.conn.execute_batch(
                "ALTER TABLE hosts ADD COLUMN bwlimit_kbps INTEGER;
                 ALTER TABLE hosts ADD COLUMN idle_shutdown_min INTEGER;
                 ALTER TABLE hosts ADD COLUMN idle_poll_hours REAL;
                 ALTER TABLE hosts ADD COLUMN shutdown_cmd TEXT;",
            )?;
        }
        // How many trainings the host runs at once (one N-GPU DDP run takes one), and whether it takes new ones
        if !self.has_column("hosts", "slots")? {
            self.conn.execute_batch(
                "ALTER TABLE hosts ADD COLUMN slots INTEGER NOT NULL DEFAULT 1;
                 ALTER TABLE hosts ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1;",
            )?;
        }
        // The host kind (`ssh`, or `colab`: a runtime started and stopped through the Colab CLI, its session and GPU),
        // and how its trainings read data: the stream cache directory
        if !self.has_column("hosts", "kind")? {
            self.conn.execute_batch(
                "ALTER TABLE hosts ADD COLUMN kind TEXT NOT NULL DEFAULT 'ssh';
                 ALTER TABLE hosts ADD COLUMN colab_session TEXT;
                 ALTER TABLE hosts ADD COLUMN colab_gpu TEXT;
                 ALTER TABLE hosts ADD COLUMN stream_cache TEXT;",
            )?;
        }
        // The kind `plugin`: the plugin that starts and stops the host's machine, and its fields (JSON). A server from
        // before takes an unknown kind for a plain ssh host (SCHEMA_VERSION 2)
        if !self.has_column("hosts", "provider")? {
            self.conn.execute_batch(
                "ALTER TABLE hosts ADD COLUMN provider TEXT;
                 ALTER TABLE hosts ADD COLUMN provider_fields TEXT;",
            )?;
        }
        self.migrate_groups()
    }

    fn has_column(&self, table: &str, column: &str) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            &format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = ?"),
            [column],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    /// Experiments before groups: add the columns, move every experiment into a group (managed: `default`, imported:
    /// the prefix of the run name up to the first '-') and seed the known baselines
    fn migrate_groups(&self) -> Result<()> {
        if self.has_column("experiments", "grp")? {
            return Ok(());
        }
        self.conn.execute_batch(
            "ALTER TABLE experiments ADD COLUMN grp TEXT NOT NULL DEFAULT 'default';
             ALTER TABLE experiments ADD COLUMN config_rel TEXT NOT NULL DEFAULT 'experiment.yaml';",
        )?;
        let rows: Vec<(String, String)> = {
            let mut stmt = self.conn.prepare("SELECT name, kind FROM experiments")?;
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?
        };
        for (name, kind) in rows {
            if name.contains('/') {
                continue;
            }
            let group = if kind == "imported" { legacy_group(&name) } else { "default".to_string() };
            let id = format!("{group}/{name}");
            self.conn.execute("UPDATE experiments SET name = ?, grp = ? WHERE name = ?", params![id, group, name])?;
            self.conn.execute("UPDATE experiments SET parent = ? WHERE parent = ?", params![id, name])?;
            self.conn.execute("UPDATE jobs SET experiment = ? WHERE experiment = ?", params![id, name])?;
            self.ensure_group(&group)?;
        }
        Ok(())
    }

    // --- groups ------------------------------------------------------------------------------------------------------
    pub fn ensure_group(&self, name: &str) -> Result<()> {
        validate_name(name)?;
        self.conn.execute("INSERT OR IGNORE INTO groups (name, created) VALUES (?, ?)", params![name, now()])?;
        Ok(())
    }

    pub fn groups(&self) -> Result<Vec<Group>> {
        let mut stmt = self.conn.prepare("SELECT name, baseline, description, created FROM groups ORDER BY name")?;
        let rows = stmt.query_map([], |r| {
            Ok(Group { name: r.get(0)?, baseline: r.get(1)?, description: r.get(2)?, created: r.get(3)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Delete a group that no experiment (archived ones included) belongs to
    pub fn delete_group(&self, name: &str) -> Result<()> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM experiments WHERE grp = ?", [name], |r| r.get(0))?;
        if n > 0 {
            bail!("group {name} still has {n} experiment(s) (archived ones included): delete or move them first");
        }
        if self.conn.execute("DELETE FROM groups WHERE name = ?", [name])? == 0 {
            bail!("no group {name}");
        }
        Ok(())
    }

    pub fn group(&self, name: &str) -> Result<Option<Group>> {
        Ok(self.groups()?.into_iter().find(|g| g.name == name))
    }

    /// Set (or with None clear) the group's baseline; it must be an experiment of the group
    pub fn set_baseline(&self, group: &str, baseline: Option<&str>) -> Result<()> {
        self.group(group)?.with_context(|| format!("no group {group}"))?;
        if let Some(b) = baseline {
            let e = self.must_get(b)?;
            if e.group != group {
                bail!("{b} is not in group {group}");
            }
        }
        self.conn.execute("UPDATE groups SET baseline = ? WHERE name = ?", params![baseline, group])?;
        Ok(())
    }

    pub fn set_group_description(&self, group: &str, description: &str) -> Result<()> {
        self.group(group)?.with_context(|| format!("no group {group}"))?;
        self.conn.execute("UPDATE groups SET description = ? WHERE name = ?", params![description, group])?;
        Ok(())
    }

    /// Move an imported run into another group (managed experiments live in their group's directories)
    pub fn regroup_imported(&self, id: &str, group: &str) -> Result<String> {
        let e = self.must_get(id)?;
        if e.kind != "imported" {
            bail!("only imported runs can change their group (a managed experiment's worktree and branch are named after it)");
        }
        self.ensure_group(group)?;
        let new_id = format!("{group}/{}", e.short());
        if new_id == id {
            return Ok(new_id);
        }
        if self.get(&new_id)?.is_some() {
            bail!("{new_id} exists already");
        }
        self.conn.execute("UPDATE experiments SET name = ?, grp = ? WHERE name = ?", params![new_id, group, id])?;
        self.conn.execute("UPDATE experiments SET parent = ? WHERE parent = ?", params![new_id, id])?;
        self.conn.execute("UPDATE groups SET baseline = NULL WHERE baseline = ?", [id])?;
        self.conn.execute("UPDATE jobs SET experiment = ? WHERE experiment = ?", params![new_id, id])?;
        self.conn.execute("UPDATE view_settings SET experiment = ? WHERE experiment = ?", params![new_id, id])?;
        Ok(new_id)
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
        config_rel: &str,
        description: &str,
        parent: Option<&str>,
        base_ref: &str,
        branch: &str,
        worktree: &str,
        run_dir: &str,
        options: &serde_json::Value,
    ) -> Result<()> {
        let (group, _) = split_id(name)?;
        self.ensure_group(group)?;
        let metrics_db = format!("{run_dir}/metrics.db");
        self.conn.execute(
            "INSERT INTO experiments (name, grp, config_rel, kind, status, description, parent, base_ref, branch, worktree, \
             run_dir, metrics_db, created, options) VALUES (?, ?, ?, 'managed', 'creating', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![name, group, config_rel, description, parent, base_ref, branch, worktree, run_dir, metrics_db, now(),
                    options.to_string()],
        )?;
        Ok(())
    }

    /// Insert or update an imported run, identified by its source directory (its metrics store is replaced by every
    /// import; a run that was moved to another group stays there). New runs go to the group of their name prefix.
    pub fn upsert_imported(&self, run: &str, source: &str, metrics_db: &str) -> Result<String> {
        let existing: Option<String> = self
            .conn
            .query_row("SELECT name FROM experiments WHERE kind = 'imported' AND run_dir = ?", [source], |r| r.get(0))
            .optional()?;
        if let Some(id) = existing {
            self.conn.execute("UPDATE experiments SET metrics_db = ? WHERE name = ?", params![metrics_db, id])?;
            return Ok(id);
        }
        let group = legacy_group(run);
        self.ensure_group(&group)?;
        let mut id = format!("{group}/{run}");
        if self.get(&id)?.is_some() {
            id = format!("{group}/{run}-tb");
        }
        self.conn.execute(
            "INSERT INTO experiments (name, grp, kind, status, run_dir, metrics_db, created) \
             VALUES (?, ?, 'imported', 'imported', ?, ?, ?)",
            params![id, group, source, metrics_db, now()],
        )?;
        Ok(id)
    }

    /// Give the runs that started before their adapter was stored with them this one; how many there were
    pub fn pin_adapters(&self, adapter: &str) -> Result<usize> {
        let sql = "UPDATE experiments SET adapter = ? WHERE adapter IS NULL AND kind = 'managed' \
                   AND (started IS NOT NULL OR status = 'preparing')";
        Ok(self.conn.execute(sql, [adapter])?)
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
        self.conn.execute("DELETE FROM view_settings WHERE experiment = ?", [name])?;
        // No group compares with a missing baseline
        self.conn.execute("UPDATE groups SET baseline = NULL WHERE baseline = ?", [name])?;
        Ok(())
    }

    // --- view settings of the web UI ---------------------------------------------------------------------------------
    pub fn view_settings(&self, name: &str) -> Result<Option<serde_json::Value>> {
        let v: Option<String> =
            self.conn.query_row("SELECT json FROM view_settings WHERE experiment = ?", [name], |r| r.get(0)).optional()?;
        Ok(v.and_then(|v| serde_json::from_str(&v).ok()))
    }

    /// Replace the experiment's view settings (the UI sends the whole object: the last write wins)
    pub fn set_view_settings(&self, name: &str, value: &serde_json::Value) -> Result<()> {
        self.conn.execute(
            "INSERT INTO view_settings (experiment, json, updated) VALUES (?, ?, ?) \
             ON CONFLICT(experiment) DO UPDATE SET json = excluded.json, updated = excluded.updated",
            params![name, value.to_string(), now()],
        )?;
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

    /// Put at the head of the queue (a resumed training continues before the experiments that waited for it)
    pub fn enqueue_front(&self, name: &str) -> Result<()> {
        let min: Option<f64> =
            self.conn.query_row("SELECT MIN(queue_pos) FROM experiments WHERE status = 'queued'", [], |r| r.get(0))?;
        self.conn.execute(
            "UPDATE experiments SET status = 'queued', queue_pos = ?, queued_at = ?, error = NULL WHERE name = ?",
            params![min.unwrap_or(1.0) - 1.0, now(), name],
        )?;
        Ok(())
    }

    /// The last start of each owner's experiments, by the event log: it has every start, also one that failed in the
    /// preparation or whose experiment was restarted since. No entry: never, or longer ago than `EVENTS_KEPT` events
    pub fn last_starts(&self) -> Result<std::collections::HashMap<Option<String>, f64>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.owner, MAX(v.at) FROM events v JOIN experiments e ON e.name = v.experiment
             WHERE v.kind = 'experiment.preparing' GROUP BY e.owner",
        )?;
        Ok(stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?)
    }

    /// Every training of the event log: its owner when it started, the start of its preparation, and its end (None: it goes
    /// on). A restart, a new owner or the deletion of the experiment changes none of it. An event from before they named
    /// the owner counts for the experiment's, nobody's if that is gone
    pub fn training_times(&self) -> Result<Vec<(Option<String>, f64, Option<f64>)>> {
        // Its end is its first event that is no other active status. From `v` on the search is short: a finished
        // training costs the events there were while it ran
        let mut stmt = self.conn.prepare(
            "SELECT IIF(json_type(v.data, '$.owner') IS NULL, e.owner, json_extract(v.data, '$.owner')), v.at,
                 (SELECT w.at FROM events w WHERE w.id > v.id AND w.experiment = v.experiment AND w.kind GLOB 'experiment.*'
                  AND w.kind NOT IN ('experiment.running', 'experiment.stopping') ORDER BY w.id LIMIT 1)
             FROM events v LEFT JOIN experiments e ON e.name = v.experiment WHERE v.kind = 'experiment.preparing'",
        )?;
        Ok(stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?)
    }

    // --- scheduler state ---------------------------------------------------------------------------------------------
    pub fn state(&self, key: &str) -> Result<Option<serde_json::Value>> {
        let v: Option<String> = self.conn.query_row("SELECT value FROM state WHERE key = ?", [key], |r| r.get(0)).optional()?;
        Ok(v.and_then(|v| serde_json::from_str(&v).ok()))
    }

    /// The keys of the scheduler state that start with `prefix`
    pub fn state_keys(&self, prefix: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT key FROM state WHERE substr(key, 1, length(?1)) = ?1 ORDER BY key")?;
        Ok(stmt.query_map([prefix], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn set_state(&self, key: &str, value: Option<&serde_json::Value>) -> Result<()> {
        match value {
            Some(v) => self.conn.execute(
                "INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, v.to_string()],
            )?,
            None => self.conn.execute("DELETE FROM state WHERE key = ?", [key])?,
        };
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

    /// Mark a job as cancelled (keeps the log it has, if any)
    pub fn job_cancelled(&self, id: i64, log: Option<&str>) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET status = 'cancelled', ended = ?, log = COALESCE(?, log) WHERE id = ?",
            params![now(), log, id],
        )?;
        Ok(())
    }

    pub fn jobs(&self, experiment: Option<&str>, limit: usize) -> Result<Vec<Job>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {JOB_COLUMNS} FROM jobs WHERE (?1 IS NULL OR experiment = ?1) ORDER BY id DESC LIMIT ?2"
        ))?;
        let rows = stmt.query_map(params![experiment, limit as i64], job_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn job(&self, id: i64) -> Result<Option<Job>> {
        Ok(self.conn.query_row(&format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?"), [id], job_from_row).optional()?)
    }

    /// The running detached jobs (waiting for their slot or started), oldest first
    pub fn detached_jobs(&self) -> Result<Vec<Job>> {
        let mut stmt =
            self.conn.prepare(&format!("SELECT {JOB_COLUMNS} FROM jobs WHERE status = 'running' AND spec IS NOT NULL ORDER BY id"))?;
        let rows = stmt.query_map([], job_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// A detached job, waiting for its slot until it starts
    pub fn job_insert(&self, experiment: Option<&str>, kind: &str, slot: Option<&str>, executor: &str, params: &serde_json::Value) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO jobs (experiment, kind, status, created, slot, executor, params) VALUES (?, ?, 'running', ?, ?, ?, ?)",
            params![experiment, kind, now(), slot, executor, params.to_string()],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn job_set_spec(&self, id: i64, spec: &serde_json::Value, log_path: &str, progress_path: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET spec = ?, log_path = ?, progress_path = ? WHERE id = ?",
            params![spec.to_string(), log_path, progress_path, id],
        )?;
        Ok(())
    }

    /// Update a detached job's stored spec (e.g. after its pre-start check refreshed reads, writes or disk needs)
    pub fn job_update_spec(&self, id: i64, spec: &serde_json::Value) -> Result<()> {
        self.conn.execute("UPDATE jobs SET spec = ? WHERE id = ?", params![spec.to_string(), id])?;
        Ok(())
    }

    /// The job's process is about to be started (a restart before job_started leaves it unknown whether it exists)
    pub fn job_starting(&self, id: i64) -> Result<()> {
        self.conn.execute("UPDATE jobs SET started = ? WHERE id = ?", params![now(), id])?;
        Ok(())
    }

    pub fn job_started(&self, id: i64, spec: &serde_json::Value, handle: &serde_json::Value, started: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET spec = ?, executor_state = ?, started = ? WHERE id = ?",
            params![spec.to_string(), handle.to_string(), started, id],
        )?;
        Ok(())
    }

    // --- datasets ---------------------------------------------------------------------------------------------------------
    pub fn datasets(&self) -> Result<Vec<DatasetRow>> {
        let mut stmt = self.conn.prepare("SELECT path, id, descriptor, mtime, size, ingested, error FROM datasets ORDER BY path")?;
        let rows = stmt.query_map([], |r| {
            Ok(DatasetRow {
                path: r.get(0)?,
                id: r.get(1)?,
                descriptor: r.get::<_, Option<String>>(2)?.and_then(|t| serde_json::from_str(&t).ok()),
                mtime: r.get(3)?,
                size: r.get(4)?,
                ingested: r.get(5)?,
                error: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// A file read: its valid content (None keeps the last valid one) or why it is not read
    pub fn dataset_read(&self, path: &str, descriptor: Option<&serde_json::Value>, stamp: Option<(i64, i64)>, error: Option<&str>) -> Result<()> {
        let id = descriptor.and_then(|d| d["id"].as_str());
        self.conn.execute(
            "INSERT INTO datasets (path, id, descriptor, mtime, size, ingested, error) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(path) DO UPDATE SET id = COALESCE(?2, id), descriptor = COALESCE(?3, descriptor), mtime = ?4, size = ?5,
             ingested = ?6, error = ?7",
            params![path, id, descriptor.map(|d| d.to_string()), stamp.map(|s| s.0), stamp.map(|s| s.1), now(), error],
        )?;
        Ok(())
    }

    /// Record that a descriptor reported a split at a fingerprint (now)
    pub fn dataset_snapshot_seen(&self, s: &DatasetSnapshot) -> Result<()> {
        self.conn.execute(
            "INSERT INTO dataset_snapshots (dataset, stream, location, split, fingerprint, items, parts, first_seen, last_seen)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(dataset, stream, location, split, fingerprint) DO UPDATE SET items = excluded.items,
             parts = excluded.parts, last_seen = excluded.last_seen",
            params![s.dataset, s.stream, s.location, s.split, s.fingerprint, s.items, serde_json::to_string(&s.parts)?, s.first_seen, s.last_seen],
        )?;
        Ok(())
    }

    /// The snapshots of a dataset, newest first
    pub fn dataset_snapshots(&self, dataset: &str) -> Result<Vec<DatasetSnapshot>> {
        let mut stmt = self.conn.prepare(
            "SELECT dataset, stream, location, split, fingerprint, items, parts, first_seen, last_seen FROM dataset_snapshots
             WHERE dataset = ? ORDER BY first_seen DESC, stream, location, split",
        )?;
        let rows = stmt.query_map([dataset], |r| {
            Ok(DatasetSnapshot {
                dataset: r.get(0)?,
                stream: r.get(1)?,
                location: r.get(2)?,
                split: r.get(3)?,
                fingerprint: r.get(4)?,
                items: r.get(5)?,
                parts: serde_json::from_str(&r.get::<_, String>(6)?).unwrap_or_default(),
                first_seen: r.get(7)?,
                last_seen: r.get(8)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record a cancel request (the first one counts)
    pub fn job_cancel_requested(&self, id: i64) -> Result<()> {
        self.conn.execute("UPDATE jobs SET cancelled_at = COALESCE(cancelled_at, ?) WHERE id = ?", params![now(), id])?;
        Ok(())
    }

    /// The end of a detached job: its status, the tail of its log and its result
    pub fn job_finish(&self, id: i64, status: &str, log: &str, result: Option<&serde_json::Value>) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET status = ?, ended = ?, log = ?, result = ? WHERE id = ? AND status = 'running'",
            params![status, now(), log, result.map(|r| r.to_string()), id],
        )?;
        Ok(())
    }

    /// Jobs left running by a previous server process that ran inside it: they can never finish, except a group's
    /// deletion, which goes on from its intent (`App::resume_group_deletions`). Detached jobs that
    /// wait for their slot or run are kept: the job runner adopts them, also one that was being started (see
    /// `App::recover_jobs`)
    pub fn fail_orphaned_jobs(&self) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET status = 'failed', ended = ?, log = log || '\n(server restarted)' \
             WHERE status = 'running' AND spec IS NULL AND id NOT IN \
             (SELECT value ->> 'job' FROM state WHERE key GLOB 'delete_group:*' AND value ->> 'job' IS NOT NULL)",
            [now()],
        )?;
        Ok(())
    }
}

/// The group of a legacy run: its name up to the first '-' (cmp-max -> cmp)
pub fn legacy_group(run: &str) -> String {
    let prefix = run.split('-').next().unwrap_or(run);
    if validate_name(prefix).is_ok() { prefix.to_string() } else { "legacy".to_string() }
}

/// An experiment id `<group>/<name>`
pub fn split_id(id: &str) -> Result<(&str, &str)> {
    let (group, name) = id.split_once('/').with_context(|| format!("experiment ids are <group>/<name>, got {id:?}"))?;
    validate_name(group)?;
    validate_name(name)?;
    Ok((group, name))
}

/// Group and experiment names become directory and branch names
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

    #[test]
    fn snapshot_copies_the_state_without_logins() {
        let dir = tempfile::tempdir().unwrap();
        let (src, dst) = (dir.path().join("a.db"), dir.path().join("b.db"));
        let db = Db::open(&src).unwrap();
        db.conn.execute_batch("CREATE TABLE sessions (id TEXT); INSERT INTO sessions VALUES ('s1');").unwrap();
        db.conn.execute("INSERT INTO state (key, value) VALUES ('hold', '1')", []).unwrap();
        std::fs::write(&dst, b"old").unwrap();
        snapshot(&src, &dst).unwrap();
        let copy = Connection::open(&dst).unwrap();
        let n = |sql: &str| copy.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!((n("SELECT count(*) FROM state"), n("SELECT count(*) FROM sessions")), (1, 0));
    }

    use super::*;

    fn db() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("x.db")).unwrap();
        (dir, db)
    }

    /// Every status change is an event, written by the DB itself: experiments (with the status before and the
    /// error), jobs (with their kind), the queue's hold and release; an UPDATE that keeps the status is none
    #[test]
    fn status_changes_are_events() {
        let (_dir, db) = db();
        db.insert_managed("g/a", "c.yaml", "", None, "main", "exp/x", "/w", "/r", &serde_json::json!({})).unwrap();
        let start = db.last_event().unwrap();
        db.set_status("g/a", Status::Draft).unwrap();
        db.set_status("g/a", Status::Draft).unwrap();
        db.update("g/a", &[("owner", "alice".to_string().into())]).unwrap();
        db.update("g/a", &[("status", "failed".to_string().into()), ("error", "boom".to_string().into())]).unwrap();
        let job = db.job_start(Some("g/a"), "validate").unwrap();
        db.job_end(job, false, "log", None).unwrap();
        db.set_state("queue_hold", Some(&serde_json::json!({"reason": "user"}))).unwrap();
        db.set_state("queue_hold", Some(&serde_json::json!({"reason": "user", "experiments": []}))).unwrap();
        db.set_state("queue_hold", None).unwrap();
        db.set_state("queue_hold", None).unwrap();
        let last = db.last_event().unwrap();
        let all = db.events(start, last, &[], None, 100).unwrap();
        let kinds: Vec<&str> = all.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, ["experiment.draft", "experiment.failed", "job.failed", "queue.held", "queue.released"]);
        assert_eq!((all[0].data["owner"].as_str(), all[1].data["owner"].as_str()), (None, Some("alice")));
        assert_eq!(all[1].experiment.as_deref(), Some("g/a"));
        assert_eq!((all[1].data["from"].as_str(), all[1].data["error"].as_str()), (Some("draft"), Some("boom")));
        assert_eq!((all[2].job, all[2].data["job_kind"].as_str()), (Some(job), Some("validate")));
        assert_eq!(all[3].data["reason"], "user");
        assert!(all[0].at > 1.7e9 && (all[0].at - now()).abs() < 60.0, "unix seconds: {}", all[0].at);
        // Filters: patterns, the experiment, the limit
        let only = |k: &[&str], e: Option<&str>, n| {
            let k: Vec<String> = k.iter().map(|s| s.to_string()).collect();
            db.events(start, last, &k, e, n).unwrap().into_iter().map(|e| e.kind).collect::<Vec<_>>()
        };
        assert_eq!(only(&["*.failed"], None, 100), ["experiment.failed", "job.failed"]);
        assert_eq!(only(&["queue.*", "experiment.draft"], None, 100), ["experiment.draft", "queue.held", "queue.released"]);
        assert_eq!(only(&[], Some("g/a"), 100), ["experiment.draft", "experiment.failed", "job.failed"]);
        assert_eq!(only(&[], None, 2), ["experiment.draft", "experiment.failed"]);
    }

    #[test]
    fn kind_patterns() {
        for (pattern, kind, matches) in [
            ("experiment.failed", "experiment.failed", true),
            ("experiment.failed", "experiment.finished", false),
            ("experiment.*", "experiment.running", true),
            ("experiment.*", "job.failed", false),
            ("exp.*", "experiment.failed", false),
            ("*.failed", "job.failed", true),
            ("*.failed", "job.done", false),
            ("*", "queue.held", true),
            (" job.done ", "job.done", true),
        ] {
            assert_eq!(kind_matches(pattern, kind), matches, "{pattern} ~ {kind}");
        }
    }

    /// The oldest events go at startup, beyond EVENTS_KEPT
    #[test]
    fn old_events_are_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        let db = Db::open(&path).unwrap();
        db.conn
            .execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?)
                      INSERT INTO events (at, kind) SELECT 0, 'x.y' FROM n", [EVENTS_KEPT + 5])
            .unwrap();
        drop(db);
        let db = Db::open(&path).unwrap();
        let (n, min): (i64, i64) = db.conn.query_row("SELECT COUNT(*), MIN(id) FROM events", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        assert_eq!((n, min), (EVENTS_KEPT, 6));
    }

    /// ... but the start of a training that still runs is kept: without it the time it used would be gone
    #[test]
    fn the_events_of_an_active_training_are_not_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        let db = Db::open(&path).unwrap();
        for (name, statuses) in [("g/runs", vec!["preparing", "running"]), ("g/ended", vec!["preparing", "running", "finished"])] {
            db.insert_managed(name, "c", "", None, "main", "b", "/w", "/r", &serde_json::json!({})).unwrap();
            for status in statuses {
                db.update(name, &[("status", status.to_string().into())]).unwrap();
            }
        }
        db.conn.execute("INSERT INTO events (id, at, kind) VALUES (?, 0, 'x.y')", [EVENTS_KEPT + 100]).unwrap();
        drop(db);
        let db = Db::open(&path).unwrap();
        let left = |name: &str| db.events(0, i64::MAX, &[], Some(name), 10).unwrap().len();
        assert_eq!((left("g/runs"), left("g/ended"), db.training_times().unwrap().len()), (2, 0, 1));
    }

    /// Each training from the start of its preparation to its end, for its owner at that time, whatever became of the
    /// experiment; the events here are one second apart
    #[test]
    fn training_times_are_those_of_the_event_log() {
        let (_dir, db) = db();
        let add = |name: &str, owner: Option<&str>, statuses: &[&str]| {
            if db.get(name).unwrap().is_none() {
                db.insert_managed(name, "c", "", None, "main", "b", "/w", "/r", &serde_json::json!({})).unwrap();
            }
            db.update(name, &[("owner", owner.map(String::from).into())]).unwrap();
            for status in statuses {
                db.update(name, &[("status", status.to_string().into())]).unwrap();
            }
        };
        let times = || {
            db.conn.execute("UPDATE events SET at = id", []).unwrap();
            let mut times = db.training_times().unwrap();
            times.sort_by(|a, b| a.1.total_cmp(&b.1));
            times.into_iter().map(|(owner, since, until)| (owner.unwrap_or_default(), since, until)).collect::<Vec<_>>()
        };
        let row = |owner: &str, since: f64, until: Option<f64>| (owner.to_string(), since, until);
        add("g/a", Some("alice"), &["queued", "preparing", "running", "stopping", "stopped"]); // 1 to 5
        // A restart, and a preparation that a restarted server put back into the queue
        add("g/a", Some("alice"), &["draft", "queued", "preparing", "queued", "preparing"]); // 6 to 10
        let job = db.job_start(Some("g/a"), "validate").unwrap();
        db.job_end(job, true, "", None).unwrap(); // 11: a job's end, not the training's
        let first = [row("alice", 2.0, Some(5.0)), row("alice", 8.0, Some(9.0)), row("alice", 10.0, None)];
        assert_eq!(times(), first);
        // Handed over while it runs, ended and deleted: still alice's. One that was nobody's stays that
        add("g/n", None, &["preparing"]); // 12
        add("g/a", Some("bob"), &["running", "finished"]); // 13, 14
        add("g/n", Some("bob"), &["failed"]); // 15
        db.delete("g/a").unwrap();
        let mut all = first.to_vec();
        all[2].2 = Some(14.0);
        all.push(row("", 12.0, Some(15.0)));
        assert_eq!(times(), all);
        // Events from before they named the owner: that of the experiment, nobody if it is gone
        db.conn.execute("UPDATE events SET data = json_remove(data, '$.owner')", []).unwrap();
        assert_eq!(times().iter().map(|t| t.0.as_str()).collect::<Vec<_>>(), ["", "", "", "bob"]);
    }

    #[test]
    fn queue_order_and_reorder() {
        let (_dir, mut db) = db();
        for name in ["g/a", "g/b", "g/c"] {
            db.insert_managed(name, "c.yaml", "", None, "main", "exp/x", "/w", "/r", &serde_json::json!({})).unwrap();
            db.set_status(name, Status::Draft).unwrap();
        }
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        db.enqueue("g/b").unwrap();
        db.enqueue("g/a").unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["g/b", "g/a"]);
        db.reorder(&ids(&["g/a", "g/b"])).unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["g/a", "g/b"]);
        assert!(db.reorder(&ids(&["g/a"])).is_err());
        assert!(db.reorder(&ids(&["g/a", "g/b", "g/c"])).is_err());
        assert!(db.reorder(&ids(&["g/a", "g/a"])).is_err());
        db.set_status("g/a", Status::Draft).unwrap();
        db.enqueue("g/a").unwrap();
        let order: Vec<_> = db.with_status(Status::Queued).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(order, ["g/b", "g/a"]);
        let e = db.must_get("g/a").unwrap();
        assert_eq!((e.group.as_str(), e.short(), e.config_rel.as_str()), ("g", "a", "c.yaml"));
    }

    #[test]
    fn a_deleted_baseline_is_no_baseline() {
        let (_dir, db) = db();
        db.insert_managed("g/a", "c.yaml", "", None, "main", "exp/a", "/w", "/r", &serde_json::json!({})).unwrap();
        db.set_baseline("g", Some("g/a")).unwrap();
        db.delete("g/a").unwrap();
        assert_eq!(db.group("g").unwrap().unwrap().baseline, None);
    }

    #[test]
    fn imported_runs_groups_and_baselines() {
        let (_dir, db) = db();
        db.insert_managed("cmp/x", "c.yaml", "", None, "main", "exp/x", "/w", "/r", &serde_json::json!({})).unwrap();
        // New imported runs go to the group of their prefix; a clash with a managed id gets a suffix
        assert_eq!(db.upsert_imported("cmp-max", "/legacy/cmp-max", "/s/1.db").unwrap(), "cmp/cmp-max");
        assert_eq!(db.upsert_imported("x", "/legacy/x", "/s/x.db").unwrap(), "x/x");
        assert_eq!(db.must_get("cmp/x").unwrap().kind, "managed");
        // Re-imports update the same row, also after it moved to another group
        assert_eq!(db.regroup_imported("cmp/cmp-max", "base").unwrap(), "base/cmp-max");
        assert_eq!(db.upsert_imported("cmp-max", "/legacy/cmp-max", "/s/2.db").unwrap(), "base/cmp-max");
        assert_eq!(db.must_get("base/cmp-max").unwrap().metrics_db.as_deref(), Some("/s/2.db"));
        assert!(db.regroup_imported("cmp/x", "base").is_err(), "managed experiments cannot move");
        // Baselines must be members of the group
        db.set_baseline("base", Some("base/cmp-max")).unwrap();
        assert_eq!(db.group("base").unwrap().unwrap().baseline.as_deref(), Some("base/cmp-max"));
        assert!(db.set_baseline("cmp", Some("base/cmp-max")).is_err());
        assert!(db.set_baseline("nope", None).is_err());
        // Moving the baseline out of its group clears it
        db.regroup_imported("base/cmp-max", "other").unwrap();
        assert_eq!(db.group("base").unwrap().unwrap().baseline, None);
        assert_eq!(legacy_group("parts12-const-20ep"), "parts12");
        assert!(split_id("a/b").is_ok() && split_id("ab").is_err() && split_id("a/b/c").is_err());
    }

    #[test]
    fn migration_moves_experiments_into_groups() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old.db");
        {
            // The schema before groups
            let conn = Connection::open(&path).unwrap();
            let old = SCHEMA.replace("CREATE TABLE IF NOT EXISTS groups (", "CREATE TABLE IF NOT EXISTS unused (");
            conn.execute_batch(&old).unwrap();
            for (name, kind) in [("cmp-max", "imported"), ("ot-baseline", "imported"), ("demo", "managed")] {
                conn.execute("INSERT INTO experiments (name, kind, status, created, parent) VALUES (?, ?, 'imported', 0, ?)",
                             params![name, kind, if name == "demo" { Some("cmp-max") } else { None }]).unwrap();
            }
        }
        let db = Db::open(&path).unwrap();
        let names: Vec<String> = db.list(true).unwrap().into_iter().map(|e| e.name).collect();
        assert!(names.contains(&"cmp/cmp-max".into()) && names.contains(&"default/demo".into()));
        assert_eq!(db.must_get("default/demo").unwrap().parent.as_deref(), Some("cmp/cmp-max"));
        assert_eq!(db.must_get("default/demo").unwrap().config_rel, "experiment.yaml");
        let demo = db.must_get("default/demo").unwrap();
        assert_eq!((demo.executor.as_str(), demo.executor_state), ("local", None));
        drop(db);
        Db::open(&path).unwrap(); // idempotent
    }

    /// Each schema a released server left behind opens, migrates, keeps its rows and migrates only once (T7). The
    /// stages are the ALTERs of `migrate` in the order they were added: groups (61127f0), executor (5a09098),
    /// detached jobs (6975ded), stop escalation (59371b0), stop stage (f6b5348), hosts, host transfers (a03266f), host
    /// slots (8443bf3), host kinds, the stored adapter, the owner. All of them had the trigger whose events name no owner
    #[test]
    fn every_older_schema_migrates() {
        const GROUPS: &str = "ALTER TABLE experiments ADD COLUMN grp TEXT NOT NULL DEFAULT 'default';
            ALTER TABLE experiments ADD COLUMN config_rel TEXT NOT NULL DEFAULT 'experiment.yaml';";
        const EXECUTOR: &str = "ALTER TABLE experiments ADD COLUMN executor TEXT NOT NULL DEFAULT 'local';
            ALTER TABLE experiments ADD COLUMN executor_state TEXT;";
        const JOBS: &str = "ALTER TABLE jobs ADD COLUMN spec TEXT; ALTER TABLE jobs ADD COLUMN params TEXT;
            ALTER TABLE jobs ADD COLUMN executor TEXT NOT NULL DEFAULT 'local'; ALTER TABLE jobs ADD COLUMN executor_state TEXT;
            ALTER TABLE jobs ADD COLUMN log_path TEXT; ALTER TABLE jobs ADD COLUMN progress_path TEXT;
            ALTER TABLE jobs ADD COLUMN slot TEXT; ALTER TABLE jobs ADD COLUMN started REAL;
            ALTER TABLE jobs ADD COLUMN cancelled_at REAL;";
        const STOP_AT: &str = "ALTER TABLE experiments ADD COLUMN stop_requested_at REAL;";
        const STOP_STAGE: &str = "ALTER TABLE experiments ADD COLUMN stop_stage INTEGER NOT NULL DEFAULT 0;";
        const HOSTS: &str = "CREATE TABLE hosts (alias TEXT PRIMARY KEY, workdir TEXT NOT NULL, gpus INTEGER, cuda_arch TEXT,
            last_seen REAL, last_status TEXT, build_env TEXT); INSERT INTO hosts (alias, workdir) VALUES ('old', '/w');";
        const TRANSFERS: &str = "ALTER TABLE hosts ADD COLUMN bwlimit_kbps INTEGER; ALTER TABLE hosts ADD COLUMN idle_shutdown_min INTEGER;
            ALTER TABLE hosts ADD COLUMN idle_poll_hours REAL; ALTER TABLE hosts ADD COLUMN shutdown_cmd TEXT;";
        const SLOTS: &str = "ALTER TABLE hosts ADD COLUMN slots INTEGER NOT NULL DEFAULT 1;
            ALTER TABLE hosts ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1;";
        const KINDS: &str = "ALTER TABLE hosts ADD COLUMN kind TEXT NOT NULL DEFAULT 'ssh'; ALTER TABLE hosts ADD COLUMN colab_session TEXT;
            ALTER TABLE hosts ADD COLUMN colab_gpu TEXT; ALTER TABLE hosts ADD COLUMN stream_cache TEXT;";
        const ADAPTER: &str = "ALTER TABLE experiments ADD COLUMN adapter TEXT;";
        const OWNER: &str = "ALTER TABLE experiments ADD COLUMN owner TEXT;";
        const VERSION_1: &str = "PRAGMA user_version = 1;";
        const EVENTS: &str = "CREATE TRIGGER IF NOT EXISTS event_experiment AFTER UPDATE OF status ON experiments
            WHEN NEW.status IS NOT OLD.status BEGIN
                INSERT INTO events (at, kind, experiment, data) VALUES ((julianday('now') - 2440587.5) * 86400.0,
                    'experiment.' || NEW.status, NEW.name,
                    json_object('from', OLD.status, 'error', NEW.error, 'exit_code', NEW.exit_code));
            END;";
        for (stage, applied) in [
            ("before executor", vec![GROUPS]),
            ("before detached jobs", vec![GROUPS, EXECUTOR]),
            ("before stop escalation", vec![GROUPS, EXECUTOR, JOBS]),
            ("before stop stage", vec![GROUPS, EXECUTOR, JOBS, STOP_AT]),
            ("before hosts", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE]),
            ("before host transfers", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS]),
            ("before host slots", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS]),
            ("before host kinds", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS, SLOTS]),
            ("before the stored adapter", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS, SLOTS, KINDS]),
            ("before owners", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS, SLOTS, KINDS, ADAPTER]),
            ("before the owner in the events", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS, SLOTS, KINDS, ADAPTER, OWNER]),
            ("before plugins", vec![GROUPS, EXECUTOR, JOBS, STOP_AT, STOP_STAGE, HOSTS, TRANSFERS, SLOTS, KINDS, ADAPTER, OWNER, VERSION_1]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("old.db");
            {
                let conn = Connection::open(&path).unwrap();
                conn.execute_batch(SCHEMA).unwrap();
                conn.execute_batch(EVENTS).unwrap();
                for sql in &applied {
                    conn.execute_batch(sql).unwrap();
                }
                conn.execute("INSERT INTO groups (name, created) VALUES ('g', 0)", []).unwrap();
                conn.execute(
                    "INSERT INTO experiments (name, kind, status, created, grp, config_rel, pid, options, stop_requested)
                     VALUES ('g/run', 'managed', 'stopping', 1, 'g', 'experiments/g/run/config.yaml', 42, '{\"a\": 1}', 1)",
                    [],
                )
                .unwrap();
                conn.execute("INSERT INTO jobs (experiment, kind, status, created) VALUES ('g/run', 'validate', 'done', 2)", []).unwrap();
            }
            let db = Db::open(&path).unwrap_or_else(|e| panic!("{stage}: {e:#}"));
            let e = db.must_get("g/run").unwrap();
            assert_eq!(
                (e.status, e.pid, e.stop_requested, e.stop_requested_at, e.stop_stage, e.owner.as_deref()),
                (Status::Stopping, Some(42), true, None, 0, None),
                "{stage}"
            );
            assert_eq!((e.executor.as_str(), &e.options), ("local", &serde_json::json!({"a": 1})), "{stage}");
            let jobs = db.jobs(Some("g/run"), 10).unwrap();
            assert_eq!((jobs.len(), jobs[0].status.as_str(), jobs[0].slot.as_deref()), (1, "done", None), "{stage}");
            db.add_host("gpu1", "/w", None, &Default::default()).unwrap_or_else(|e| panic!("{stage}: {e:#}"));
            let bwlimit: Option<i64> = db.conn.query_row("SELECT bwlimit_kbps FROM hosts WHERE alias = 'gpu1'", [], |r| r.get(0)).unwrap();
            assert_eq!(bwlimit, None, "{stage}");
            // A host of before keeps its row and gets one slot, enabled
            let hosts: Vec<(String, i64, bool)> = db.hosts().unwrap().into_iter().map(|h| (h.alias, h.slots, h.enabled)).collect();
            let old = hosts.iter().find(|h| h.0 == "old").map(|h| (h.1, h.2));
            assert!(applied.contains(&HOSTS) == old.is_some() && old.is_none_or(|o| o == (1, true)), "{stage}: {hosts:?}");
            assert!(hosts.iter().all(|h| (h.1, h.2) == (1, true)), "{stage}: {hosts:?}");
            // ... and is an ssh host without data settings
            assert!(db.hosts().unwrap().iter().all(|h| h.kind == crate::hosts::Kind::Ssh && h.data == Default::default() && h.provider.is_none()), "{stage}");
            // A run of before gets the adapter of the upgrade, once; what has not started and what is imported gets none
            db.insert_managed("g/draft", "c.yaml", "", None, "main", "exp/g/draft", "/w", "/r", &serde_json::json!({})).unwrap();
            db.conn.execute("INSERT INTO experiments (name, kind, status, created, started) VALUES ('g/tb', 'imported', 'imported', 1, 1)", []).unwrap();
            db.conn.execute("UPDATE experiments SET started = 1 WHERE name = 'g/run'", []).unwrap();
            assert_eq!((e.adapter, db.pin_adapters("then").unwrap(), db.pin_adapters("later").unwrap()), (None, 1, 0), "{stage}");
            assert_eq!(db.must_get("g/run").unwrap().adapter.as_deref(), Some("then"), "{stage}");
            drop(db);
            let db = Db::open(&path).unwrap_or_else(|e| panic!("{stage}, second open: {e:#}"));
            // One event per change, with the owner, also after a server of before opened the database once more
            db.conn.execute_batch(EVENTS).unwrap();
            db.update("g/run", &[("owner", "alice".to_string().into()), ("status", "stopped".to_string().into())]).unwrap();
            let events = db.events(0, i64::MAX, &["experiment.*".into()], None, 10).unwrap();
            assert_eq!((events.len(), events[0].data["owner"].as_str()), (1, Some("alice")), "{stage}: {events:?}");
        }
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
        let id = db.job_start(Some("g/x"), "validate").unwrap();
        db.job_end(id, false, "boom", Some(&serde_json::json!({"a": 1}))).unwrap();
        let jobs = db.jobs(Some("g/x"), 10).unwrap();
        assert_eq!((jobs[0].status.as_str(), jobs[0].log.as_str()), ("failed", "boom"));
        db.job_start(None, "import").unwrap();
        db.fail_orphaned_jobs().unwrap();
        assert!(db.jobs(None, 10).unwrap().iter().all(|j| j.status == "failed"));
    }
}
