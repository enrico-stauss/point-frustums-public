//! The version of the central database (`PRAGMA user_version`): an older binary refuses a newer database, and a
//! migration to a higher version leaves a backup of the database next to it.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags, Transaction, TransactionBehavior};

use super::{Db, SCHEMA};

/// The schema version this binary writes, and the highest it opens.
///
/// Raise it with every schema change that a binary from before it would misread or damage: a column or table renamed,
/// dropped or given another meaning, new values in an existing column (a status, an option) that change what old code
/// does, a rule old code would break. An addition that old code can ignore (a table, a column with a default) needs no
/// raise, so that a rollback across it stays possible. The migrations run at every open whatever the version.
/// `schema_is_pinned_to_its_version` fails on any change until this was decided. The `sessions` of auth.rs count too
pub const SCHEMA_VERSION: i64 = 1;

/// How many automatic backups stay
const BACKUPS_KEPT: usize = 3;

/// The version of the database behind `conn`, or why this binary must not use it; `path` is named in the error
pub(super) fn supported(conn: &Connection, path: &Path) -> Result<i64> {
    let version = conn.pragma_query_value(None, "user_version", |r| r.get(0)).with_context(|| format!("read {}", path.display()))?;
    if version > SCHEMA_VERSION {
        bail!(
            "{} has schema version {version}, but this expmgr knows only versions up to {SCHEMA_VERSION}: use the newer \
             expmgr binary, or restore the backup taken before the migration ({}*, see the README)",
            path.display(),
            backup_prefix(path)
        );
    }
    Ok(version)
}

/// Bring the database to `SCHEMA_VERSION`, all or nothing: a crash halfway would leave a schema that the checks of
/// `Db::migrate` (has_column) take as migrated. `backup`: keep a copy of a database that gets a higher
/// version (not for one that is a copy itself)
pub(super) fn migrate(db: &Db, path: &Path, backup: bool) -> Result<()> {
    // The write lock first, then the version: another process may have migrated since it was checked
    let tx = Transaction::new_unchecked(&db.conn, TransactionBehavior::Immediate)?;
    let from = supported(&tx, path)?;
    let empty: bool = tx.query_row("SELECT COUNT(*) = 0 FROM sqlite_master", [], |r| r.get(0))?;
    let saved = if backup && from < SCHEMA_VERSION && !empty {
        Some(back_up(path, from).with_context(|| {
            format!(
                "{} was not migrated, because its backup failed: make its directory writable with enough free space, \
                 then start expmgr again",
                path.display()
            )
        })?)
    } else {
        None
    };
    let migrated = (|| {
        tx.execute_batch(SCHEMA)?;
        db.migrate()?;
        if from < SCHEMA_VERSION {
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        }
        Ok(tx.commit()?)
    })();
    match (&migrated, &saved) {
        // The database is as before, and each further try would leave one more copy of it
        (Err(_), Some(file)) => drop(fs::remove_file(file)),
        (Ok(()), Some(file)) => {
            tracing::info!("{} migrated from schema version {from} to {SCHEMA_VERSION}; backup: {}", path.display(), file.display());
            if let Err(err) = rotate(path, file) {
                tracing::warn!("old automatic backups of {} are not removed: {err:#}", path.display());
            }
        }
        _ => {}
    }
    migrated.map_err(|err: anyhow::Error| err.context(format!("migrating {}", path.display())))
}

/// How the names of the automatic backups of `path` begin; `<version>-<date>-<time>` (UTC) follows
fn backup_prefix(path: &Path) -> String {
    format!("{}.auto-backup-v", path.file_name().unwrap_or_default().to_string_lossy())
}

/// The `<date>-<time>` of an automatic backup, None for any other file (`<db>.bak-...` are the user's own)
fn backup_time<'a>(name: &'a str, prefix: &str) -> Option<&'a str> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (version, stamp) = name.strip_prefix(prefix)?.split_once('-')?;
    let (date, time) = stamp.split_once('-')?;
    (digits(version) && digits(date) && digits(time) && date.len() == 8 && time.len() == 6).then_some(stamp)
}

/// A consistent copy of the database, written under a temporary name so that a file with a backup's name is whole.
/// The caller holds the write lock: nothing changes meanwhile, and no other process writes the temporary file
fn back_up(path: &Path, version: i64) -> Result<PathBuf> {
    // A connection of its own: VACUUM does not run inside a transaction
    let source = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let stamp: String = source.query_row("SELECT strftime('%Y%m%d-%H%M%S', 'now')", [], |r| r.get(0))?;
    let file = path.with_file_name(format!("{}{version}-{stamp}", backup_prefix(path)));
    let tmp = path.with_file_name(format!("{}.auto-backup.tmp", path.file_name().unwrap_or_default().to_string_lossy()));
    let _ = fs::remove_file(&tmp); // of a server that ended while writing it
    let written = (|| {
        // It holds the hashes of the sessions: never readable by more users than the original. VACUUM INTO takes an
        // existing file if it is empty
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let handle = options.open(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        source.execute("VACUUM INTO ?1", [tmp.to_string_lossy()])?;
        handle.sync_all()?; // SQLite does not
        drop(handle);
        fs::set_permissions(&tmp, fs::metadata(path)?.permissions())?;
        crate::files::rename_retrying(&tmp, &file)?;
        Ok(file)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

/// Remove all but the newest automatic backups; `made` stays, also if the clock went back since the others
fn rotate(path: &Path, made: &Path) -> Result<()> {
    let prefix = backup_prefix(path);
    let mut others = vec![];
    for entry in fs::read_dir(path.parent().context("no directory")?)? {
        let file = entry?.path();
        let name = file.file_name().unwrap_or_default().to_string_lossy().to_string();
        if let Some(time) = backup_time(&name, &prefix).filter(|_| file != made) {
            others.push((time.to_string(), file));
        }
    }
    others.sort();
    others.truncate(others.len().saturating_sub(BACKUPS_KEPT - 1));
    for (_, file) in others {
        fs::remove_file(&file).with_context(|| format!("remove {}", file.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD: &str = "CREATE TABLE IF NOT EXISTS groups (name TEXT PRIMARY KEY, baseline TEXT, description TEXT NOT NULL DEFAULT '',
        created REAL NOT NULL); INSERT INTO groups (name, created) VALUES ('g', 0);";

    /// A database from before the versions, with one group in it
    fn unversioned(path: &Path) {
        Connection::open(path).unwrap().execute_batch(OLD).unwrap();
    }

    fn version(conn: &Connection) -> i64 {
        conn.pragma_query_value(None, "user_version", |r| r.get(0)).unwrap()
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    fn backups(dir: &Path) -> Vec<String> {
        names(dir).into_iter().filter(|n| n.contains("auto-backup")).collect()
    }

    /// Every table with its columns, and every index and trigger, without the formatting of the statements
    fn schema(conn: &Connection) -> String {
        let mut stmt = conn
            .prepare(
                "SELECT m.name || ' ' || c.name || ' ' || c.type || ' ' || c.\"notnull\" || ' ' || COALESCE(c.dflt_value, '') || ' ' || c.pk
                 FROM sqlite_master m JOIN pragma_table_info(m.name) c WHERE m.type = 'table'
                 UNION ALL SELECT type || ' ' || name || ' ' || COALESCE(sql, '') FROM sqlite_master WHERE type != 'table'
                 ORDER BY 1",
            )
            .unwrap();
        let rows: Vec<String> = stmt.query_map([], |r| r.get(0)).unwrap().collect::<rusqlite::Result<_>>().unwrap();
        rows.iter().map(|r| r.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")
    }

    /// Fails on every schema change, so that nobody forgets to decide whether it needs a higher version
    #[test]
    fn schema_is_pinned_to_its_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        let db = Db::open(&path).unwrap();
        crate::auth::Auth::open(&path).unwrap();
        let schema = schema(&db.conn);
        assert_eq!(
            (SCHEMA_VERSION, crate::auth::hash(&schema).as_str()),
            (1, "d9ea2d6fc54f0829caf5f158496ac473b48f7b086cd890a75bb6dfb3b276af10"),
            "the schema changed: read the rule at SCHEMA_VERSION, raise it if an older binary would misread the new schema, \
             then pin the new version and hash here\n{schema}"
        );
    }

    #[test]
    fn a_fresh_database_is_versioned_without_a_backup() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("x.db")).unwrap();
        assert_eq!(version(&db.conn), SCHEMA_VERSION);
        assert_eq!(backups(dir.path()), [""; 0]);
    }

    #[test]
    fn an_unversioned_database_is_backed_up_once_and_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        unversioned(&path);
        #[cfg(unix)]
        let mode = |p: &Path| std::os::unix::fs::PermissionsExt::mode(&fs::metadata(p).unwrap().permissions()) & 0o777;
        #[cfg(unix)]
        fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o640)).unwrap();
        fs::write(dir.path().join("x.db.auto-backup.tmp"), "half a backup of a server that crashed").unwrap();
        for _ in 0..2 {
            let db = Db::open(&path).unwrap();
            assert_eq!((version(&db.conn), db.groups().unwrap().len()), (SCHEMA_VERSION, 1));
        }
        let kept = backups(dir.path());
        assert!(kept.len() == 1 && backup_time(&kept[0], "x.db.auto-backup-v").is_some() && kept[0].contains("-v0-"), "{kept:?}");
        let file = dir.path().join(&kept[0]);
        #[cfg(unix)]
        assert_eq!(mode(&file), 0o640);
        // The state before the migration, whole
        let copy = Connection::open(&file).unwrap();
        let one = |sql: &str| copy.query_row(sql, [], |r| r.get::<_, String>(0)).unwrap();
        assert_eq!((version(&copy), one("SELECT name FROM groups"), one("PRAGMA integrity_check")), (0, "g".into(), "ok".into()));
        assert_eq!(schema(&copy).matches("experiments").count(), 0);
    }

    /// The state of a newer binary that crashed: the last changes are still in the `-wal`, and closing the connection
    /// must not write them into the file either
    #[test]
    fn a_newer_database_is_refused_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let (live, path) = (dir.path().join("live.db"), dir.path().join("x.db"));
        let db = Db::open(&live).unwrap();
        db.conn.pragma_update(None, "wal_checkpoint", "TRUNCATE").unwrap();
        db.conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1).unwrap();
        let wal = |p: &Path| PathBuf::from(format!("{}-wal", p.display()));
        fs::copy(&live, &path).unwrap();
        fs::copy(wal(&live), wal(&path)).unwrap();
        let before = (fs::read(&path).unwrap(), fs::read(wal(&path)).unwrap());
        assert!(!before.1.is_empty());
        let err = format!("{:#}", Db::open(&path).err().unwrap());
        let versions = (format!("version {},", SCHEMA_VERSION + 1), format!("up to {SCHEMA_VERSION}:"));
        for part in [&path.display().to_string(), &versions.0, &versions.1, "newer expmgr binary", "x.db.auto-backup-v*"] {
            assert!(err.contains(part), "{part}: {err}");
        }
        assert!((fs::read(&path).unwrap(), fs::read(wal(&path)).unwrap()) == before, "the files changed");
        assert_eq!(backups(dir.path()), [""; 0]);
        // Nor does a preview take it, and the preview's copy from before stays
        let preview = dir.path().join("preview.db");
        fs::write(&preview, "before").unwrap();
        let err = format!("{:#}", super::super::snapshot(&path, &preview).err().unwrap());
        assert!(err.contains(&path.display().to_string()) && fs::read(&preview).unwrap() == b"before", "{err}");
    }

    #[test]
    fn a_preview_migrates_its_copy_without_a_backup() {
        let dir = tempfile::tempdir().unwrap();
        let (real, copy) = (dir.path().join("real.db"), dir.path().join("copy.db"));
        unversioned(&real);
        super::super::snapshot(&real, &copy).unwrap();
        assert_eq!(version(&Db::open(&copy).unwrap().conn), SCHEMA_VERSION);
        assert_eq!(version(&Connection::open(&real).unwrap()), 0);
        assert_eq!(backups(dir.path()), [""; 0]);
    }

    #[test]
    fn rotation_keeps_three_and_every_file_of_the_user() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        unversioned(&path);
        let users = [
            "x.db.bak-2026-12-14-pre-restart",
            "x.db.bak-2026-12-22-pre-167-wal",
            "x.db.bak-20261214-101112",
            "x.db.auto-backup-v0-20200101-000000.keep",
            "x.db.auto-backup-v0-2020-01-01",
            "x.db.auto-backup-vx-20200101-000000",
            "y.db.auto-backup-v0-20200101-000000",
            "x.pre-groups.db",
        ];
        // Newer versions with older times, and one of a clock that was ahead
        let old = ["v2-20200101-000000", "v1-20200102-000000", "v0-20200103-000000", "v0-20990101-000000"].map(|n| format!("x.db.auto-backup-{n}"));
        for name in users.iter().copied().chain(old.iter().map(String::as_str)) {
            fs::write(dir.path().join(name), "").unwrap();
        }
        drop(Db::open(&path).unwrap());
        let left = names(dir.path());
        for name in users {
            assert!(left.contains(&name.to_string()), "{name} is the user's: {left:?}");
        }
        let kept: Vec<&String> = left.iter().filter(|n| backup_time(n, "x.db.auto-backup-v").is_some()).collect();
        assert!(kept.len() == 3 && kept.contains(&&old[2]) && kept.contains(&&old[3]), "the new one and the two newest others: {kept:?}");
    }

    /// The migration fails after its first changes: neither they nor the version stay, nor a backup per attempt
    #[test]
    fn a_failed_migration_changes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        unversioned(&path);
        // `hosts` as a view: its columns cannot be added
        Connection::open(&path).unwrap().execute_batch("CREATE VIEW hosts AS SELECT name AS alias FROM groups").unwrap();
        let before = schema(&Connection::open(&path).unwrap());
        let err = format!("{:#}", Db::open(&path).err().unwrap());
        assert!(err.starts_with("migrating "), "{err}");
        let conn = Connection::open(&path).unwrap();
        assert_eq!((version(&conn), schema(&conn)), (0, before));
        assert_eq!(backups(dir.path()), [""; 0]);
    }

    #[test]
    fn without_a_backup_nothing_is_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        unversioned(&path);
        let before = schema(&Connection::open(&path).unwrap());
        // A directory where the backup is written
        fs::create_dir(dir.path().join("x.db.auto-backup.tmp")).unwrap();
        let err = format!("{:#}", Db::open(&path).err().unwrap());
        assert!(err.contains("was not migrated, because its backup failed") && err.contains("free space"), "{err}");
        let conn = Connection::open(&path).unwrap();
        assert_eq!((version(&conn), schema(&conn)), (0, before));
        assert_eq!(backups(dir.path()), ["x.db.auto-backup.tmp"]);
    }

    #[test]
    fn servers_that_open_at_once_migrate_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        unversioned(&path);
        Connection::open(&path).unwrap().pragma_update(None, "journal_mode", "WAL").unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    // Past the first check with the database still unversioned, as `Db::open` may be
                    let db = Db { conn: Connection::open(&path).unwrap() };
                    db.conn.pragma_update(None, "busy_timeout", 10000).unwrap();
                    assert_eq!(supported(&db.conn, &path).unwrap(), 0);
                    start.wait();
                    migrate(&db, &path, true).unwrap();
                });
            }
        });
        // One backup, and of the state before: a second one within the same second would have replaced it
        let files = backups(dir.path());
        assert_eq!((files.len(), version(&Connection::open(dir.path().join(&files[0])).unwrap())), (1, 0), "{files:?}");
    }
}
