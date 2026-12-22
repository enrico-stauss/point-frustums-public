//! A run that moves to a new machine (a colab runtime after a recovery) keeps its history here: the local `run.log`
//! goes on after a marker line, its byte-offset sync restarting at 0 of the new host file (the local log is that
//! file shifted by a base, `.remote/run.log.base`), and the local `metrics.db` is never replaced by a host store that
//! lacks steps it has (the host's started empty, or without the copy that the prepare uploads).

use std::path::Path;

use anyhow::Result;

use super::SshHost;

/// Where the base of the host's log in the local one is kept
fn base_file(local_dir: &Path) -> std::path::PathBuf {
    local_dir.join(".remote").join("run.log.base")
}

/// The byte of the local log at which the host's current log starts (0: the same file)
pub(super) fn log_base(local_dir: &Path) -> u64 {
    std::fs::read_to_string(base_file(local_dir)).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0)
}

/// The store check of a sync: why the host's snapshot `new` may not replace the local store `here` (it lacks steps
/// that the local one has at or below the snapshot's newest step; above it, a resume truncated them), None if it may
pub fn store_regresses(here: &Path, new: &Path) -> Result<Option<String>> {
    if !here.exists() {
        return Ok(None);
    }
    let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI;
    let c = rusqlite::Connection::open_with_flags(new, flags)?;
    let uri = format!("file:{}?mode=ro", here.display().to_string().replace('?', "%3f").replace('#', "%23"));
    c.execute("ATTACH DATABASE ?1 AS here", [uri])?;
    let has_scalars = |db: &str| -> Result<bool> {
        let n: i64 = c.query_row(&format!("SELECT COUNT(*) FROM {db}.sqlite_master WHERE type = 'table' AND name = 'scalars'"), [], |r| r.get(0))?;
        Ok(n > 0)
    };
    if !has_scalars("here")? {
        return Ok(None);
    }
    let newest: Option<i64> = if has_scalars("main")? { c.query_row("SELECT MAX(step) FROM main.scalars", [], |r| r.get(0))? } else { None };
    let missing: i64 = match newest {
        Some(max) => c.query_row(
            "SELECT COUNT(DISTINCT step) FROM here.scalars WHERE step <= ?1 AND step NOT IN (SELECT step FROM main.scalars)",
            [max],
            |r| r.get(0),
        )?,
        None => c.query_row("SELECT COUNT(DISTINCT step) FROM here.scalars", [], |r| r.get(0))?,
    };
    Ok((missing > 0).then(|| {
        format!(
            "the host's metrics.db lacks {missing} logged steps that the copy here has (up to step {}): the copy here is \
             kept and not replaced; the host's store did not continue this run's",
            newest.map_or("-".into(), |m| m.to_string())
        )
    }))
}

/// End the local log with a marker line, after which the host's new log goes on from its first byte: that place (the base)
fn mark_new_log(local_dir: &Path, alias: &str) -> Result<u64> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new().read(true).append(true).open(crate::app::run_log(local_dir))?;
    let mut last = [b'\n'];
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
    }
    let lead = if last == *b"\n" { "" } else { "\n" };
    let note = "the machine's earlier log is gone; above: all of it that was synced";
    writeln!(file, "{lead}=== expmgr: the run goes on in a new log on {alias} ({note}) ===")?;
    let base = file.metadata()?.len();
    std::fs::create_dir_all(local_dir.join(".remote"))?;
    std::fs::write(base_file(local_dir), base.to_string())?;
    Ok(base)
}

impl SshHost {
    /// Before a launch into the host run directory `run`: if the host's `run.log` is shorter than what the local one
    /// mirrored of it (a new machine), a marker line ends the local log and the sync restarts at 0 of the host's
    pub(super) async fn continue_log(&self, local_dir: &Path, run: &str) -> Result<()> {
        let local = crate::app::run_log(local_dir);
        let have = std::fs::metadata(&local).map_or(0, |m| m.len());
        let mirrored = have.saturating_sub(log_base(local_dir));
        if mirrored == 0 {
            return Ok(());
        }
        let argv: Vec<String> = ["sh", "-c", r#"wc -c < "$1" 2>/dev/null || echo 0"#, "sh", &format!("{run}/run.log")].map(String::from).to_vec();
        let out = self.host().await?.run(&argv, super::AGENT_TIMEOUT).await?.check("the size of the run's log on the host")?;
        let there: u64 = out.stdout.trim().parse().unwrap_or(0);
        if there >= mirrored {
            return Ok(());
        }
        let (dir, alias) = (local_dir.to_path_buf(), self.alias.clone());
        let base = tokio::task::spawn_blocking(move || mark_new_log(&dir, &alias)).await??;
        tracing::info!("host {}: the run's log continues after byte {base} of the local one", self.alias);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(path: &Path, steps: &[i64]) {
        let c = rusqlite::Connection::open(path).unwrap();
        c.execute_batch("CREATE TABLE scalars (tag_id INTEGER, step INTEGER, wall_time REAL, value REAL)").unwrap();
        for s in steps {
            c.execute("INSERT INTO scalars VALUES (1, ?1, 0, 0)", [s]).unwrap();
        }
    }

    /// A host store may replace the local one if it has every local step up to its newest (above it: a resume
    /// truncated them); one that started empty on a new machine may not
    #[test]
    fn a_store_without_the_history_does_not_replace_the_local_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = |n: &str| dir.path().join(n);
        store(&path("here.db"), &(1..=50).collect::<Vec<_>>());
        store(&path("grown.db"), &(1..=60).collect::<Vec<_>>());
        store(&path("resumed.db"), &(1..=35).collect::<Vec<_>>());
        store(&path("fresh.db"), &(31..=40).collect::<Vec<_>>());
        store(&path("empty.db"), &[]);
        assert_eq!(store_regresses(&path("here.db"), &path("grown.db")).unwrap(), None);
        assert_eq!(store_regresses(&path("here.db"), &path("resumed.db")).unwrap(), None, "truncated above its newest step");
        let why = store_regresses(&path("here.db"), &path("fresh.db")).unwrap().unwrap();
        assert!(why.contains("lacks 30 logged steps"), "{why}");
        assert!(store_regresses(&path("here.db"), &path("empty.db")).unwrap().is_some());
        assert_eq!(store_regresses(&path("absent.db"), &path("fresh.db")).unwrap(), None, "nothing here yet");
    }
}
