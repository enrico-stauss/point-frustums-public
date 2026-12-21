//! A colab host's Drive folder through rclone, without a mount: the stream cache lives on the runtime's disk and is
//! copied from Drive at each prepare and back to Drive while trainings run and at `host stop`; each complete checkpoint
//! is copied to Drive, so that a new runtime reads the cached chunks and resumes from where the lost one was. (A FUSE
//! mount, `rclone mount`, ended the Colab runtime within 20 s, twice: measured 2026-12-21, PLAN.md §10.)
//!
//! The folder is an rclone remote of this machine (`drive_remote`, e.g. `expmgr-drive:expmgr`, authorized once with
//! `scope=drive.file`). Its config, with the OAuth token, goes to the runtime on stdin into the secrets directory
//! (0700 in the host's workdir, never on Drive, never in a command line or a log), and is deleted at `host stop`.
//! rclone writes a file whole or not at all (a partial one under another name), so what Drive holds is complete. The
//! server lists the run's Drive folder with its own rclone (`lsjson`), which needs no runtime.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use super::{SshHost, colab};
use crate::executor::Ckpt;

/// The directory of the host's secrets, in its workdir (on a colab runtime under /content, never on Drive)
const SECRETS: &str = ".expmgr-secrets";

/// The rclone config of the Drive remote, in the secrets directory
const RCLONE_CONF: &str = "rclone.conf";

/// How long a copy to or from Drive may take (a checkpoint, the whole stream cache)
const COPY_TIMEOUT: Duration = Duration::from_secs(3 * 3600);

/// How long listing the run's Drive folder from here may take
const LIST_TIMEOUT: Duration = Duration::from_secs(120);

/// rclone's exit code when the source directory does not exist (nothing on Drive yet)
const NOT_FOUND: i32 = 3;

/// rclone on the runtime, from rclone.org when missing ($1: where it goes)
const INSTALL_RCLONE: &str = r#"test -x "$1" && exit 0
set -e; t=$(mktemp -d); cd "$t"
curl -fsSL -o rclone.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip
python3 -c 'import zipfile; zipfile.ZipFile("rclone.zip").extractall(".")'
install -m 755 rclone-*-linux-amd64/rclone "$1"; cd /; rm -rf "$t""#;

/// A secret from stdin into `$1/$2`: the directory 0700, the file 0600, whole or not at all
const WRITE_SECRET: &str = r#"umask 077; mkdir -p "$1" && chmod 700 "$1" && cat > "$1/.$2.tmp" && mv -f "$1/.$2.tmp" "$1/$2""#;

/// A checkpoint entry from `$3` to `$4` ($1 rclone, $2 config; $5 non-empty: the entry is a directory, $6 the marker
/// of a complete directory: copied last)
const COPY: &str = r#"r="$1"; c="$2"; src="$3"; dst="$4"; m="$6"
if [ -n "$5" ]; then
  if [ -n "$m" ]; then "$r" copy --config "$c" --exclude "/$m" "$src" "$dst" || exit 1; exec "$r" copyto --config "$c" "$src/$m" "$dst/$m"; fi
  exec "$r" copy --config "$c" "$src" "$dst"
fi
exec "$r" copyto --config "$c" "$src" "$dst""#;

/// The stream cache from Drive (`$3`) into the runtime's (`$4`): what is there already is skipped; nothing on Drive yet
/// is no error ($1 rclone, $2 config)
const CACHE_RESTORE: &str = r#"mkdir -p "$4" || exit 1
"$1" copy --config "$2" "$3" "$4"; s=$?
if [ "$s" = 3 ]; then echo "nothing cached on Drive yet"; exit 0; fi
[ "$s" = 0 ] || exit "$s"
echo "stream cache on the runtime: $(du -sh "$4" | cut -f1)""#;

/// The runtime's stream cache (`$3`) to Drive (`$4`), the files a download is not writing: no lock files, no
/// temporary names (a chunk is renamed into place once downloaded), and with `$5` none changed within it ($1 rclone, $2
/// config)
const CACHE_SAVE: &str = r#"test -d "$3" || exit 0
r="$1"; c="$2"; src="$3"; dst="$4"; age="$5"; shift 5
set -- --exclude '*.lock' --exclude '*.tmp' --exclude '*.partial' --exclude '*.bin.*'
if [ -n "$age" ]; then set -- "$@" --min-age "$age"; fi
exec "$r" copy --config "$c" "$@" "$src" "$dst""#;

impl SshHost {
    pub(super) fn secrets_dir(&self) -> String {
        format!("{}/{SECRETS}", self.workdir)
    }

    /// A secret file on the host, through stdin (never a command line): 0600 in the 0700 secrets directory
    pub(super) async fn write_secret(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let argv: Vec<String> = ["sh", "-c", WRITE_SECRET, "sh", &self.secrets_dir(), name].map(String::from).to_vec();
        let (out, _) = self.host().await?.run_input(&argv, Some(bytes), super::AGENT_TIMEOUT).await?;
        out.check(&format!("writing {name} into the secrets directory of {}", self.alias)).map(drop)
    }

    /// Where the trainings cache the stream: the host's setting, else a colab runtime's own disk (`<workdir>/cache`,
    /// copied to and from its Drive folder)
    pub(super) fn stream_cache(&self) -> Option<String> {
        let colab = || self.colab.as_ref().map(|_| format!("{}/cache", self.workdir));
        self.data.stream_cache.clone().or_else(colab)
    }

    /// The colab session and Drive remote of a host that has both
    pub(super) fn drive_remote(&self) -> Option<(&colab::Colab, &str)> {
        Some((self.colab.as_ref()?, self.data.drive_remote.as_deref()?))
    }

    fn rclone_conf(&self) -> String {
        format!("{}/{RCLONE_CONF}", self.secrets_dir())
    }

    /// A path of the host's Drive folder (`rel` empty: the folder)
    fn on_drive(&self, rel: &str) -> Result<String> {
        let (_, remote) = self.drive_remote().context("no Drive folder")?;
        Ok(match rel {
            "" => remote.to_string(),
            rel if remote.ends_with(':') => format!("{remote}{rel}"),
            rel => format!("{}/{rel}", remote.trim_end_matches('/')),
        })
    }

    /// Whether the runtime can reach Drive: rclone there and the remote's config in the secrets directory
    pub async fn drive_ready(&self) -> Result<bool> {
        let colab = self.colab.as_ref().context("not a colab host")?;
        let argv = ["sh", "-c", r#"test -x "$1" && test -f "$2""#, "sh", &colab.host_rclone, &self.rclone_conf()].map(String::from).to_vec();
        Ok(self.host().await?.run(&argv, super::AGENT_TIMEOUT).await?.ok)
    }

    /// Give the runtime access to the host's Drive folder: rclone installed there if missing, the remote's config (with
    /// its token) from this machine's rclone into the secrets directory
    pub async fn connect_drive(&self) -> Result<()> {
        let (colab, remote) = self.drive_remote().with_context(|| format!("host {} has no Drive folder (`host set --drive-remote`)", self.alias))?;
        let result = async {
            let install = ["sh", "-c", INSTALL_RCLONE, "sh", &colab.host_rclone].map(String::from).to_vec();
            self.host().await?.run(&install, Duration::from_secs(300)).await?.check("installing rclone on the runtime")?;
            let name = remote.split_once(':').map_or(remote, |(n, _)| n);
            let shown = crate::procs::run(&colab.rclone.to_string_lossy(), &["config", "show", name], Path::new("/"), &[]).await;
            // Never what it printed: the token is in it
            let config = shown.ok().filter(|o| o.ok && o.stdout.trim_start().starts_with('[')).map(|o| o.stdout).with_context(|| {
                format!("`rclone config show {name}` on this machine found no remote {name}: set it up once (README: Colab hosts)")
            })?;
            self.write_secret(RCLONE_CONF, config.as_bytes()).await
        }
        .await;
        let at = self.now();
        self.watch.set_drive(match &result {
            Ok(()) => colab::Drive::Ready { at, cache_saved: None },
            Err(e) => colab::Drive::Failed { error: format!("{e:#}"), at },
        });
        result
    }

    /// Before the runtime stops: its stream cache to Drive, then the secrets directory (the Drive token, the R2
    /// credentials) deleted, also if the copy failed
    pub async fn forget_drive(&self) -> Result<()> {
        let saved = match self.drive_remote() {
            Some(_) if self.drive_ready().await? => self.save_cache(None).await,
            _ => Ok(()),
        };
        let argv = ["rm".to_string(), "-rf".into(), self.secrets_dir()];
        self.host().await?.run(&argv, Duration::from_secs(60)).await?.check("deleting the secrets")?;
        self.watch.set_drive(colab::Drive::Unknown);
        saved
    }

    /// The stream cache from Drive into the runtime's, before a training reads it
    pub(super) async fn restore_cache(&self) -> Result<String> {
        let (colab, cache) = (self.colab.as_ref().context("not a colab host")?, self.stream_cache().context("no stream cache")?);
        let argv = ["sh", "-c", CACHE_RESTORE, "sh", &colab.host_rclone, &self.rclone_conf(), &self.on_drive("cache")?, &cache].map(String::from);
        let started = std::time::Instant::now();
        let out = self.host().await?.run(&argv.to_vec(), COPY_TIMEOUT).await?;
        let said = out.log();
        out.check("copying the stream cache from Drive")?;
        Ok(format!("{} ({:.0} s)", said.trim(), started.elapsed().as_secs_f64()))
    }

    /// The runtime's stream cache to Drive: the files not changed within `min_age` (rclone's `--min-age`, e.g. `2m`;
    /// None: all, when nothing downloads)
    async fn save_cache(&self, min_age: Option<&str>) -> Result<()> {
        let (colab, cache) = (self.colab.as_ref().context("not a colab host")?, self.stream_cache().context("no stream cache")?);
        let (conf, dst) = (self.rclone_conf(), self.on_drive("cache")?);
        let argv = ["sh", "-c", CACHE_SAVE, "sh", &colab.host_rclone, &conf, &cache, &dst, min_age.unwrap_or("")].map(String::from);
        self.host().await?.run(&argv.to_vec(), COPY_TIMEOUT).await?.check("copying the stream cache to Drive")?;
        self.watch.cache_saved(self.now());
        tracing::info!("host {}: stream cache copied to Drive", self.alias);
        Ok(())
    }

    /// While trainings run: the stream cache to Drive, at most every `cache_every` and one copy at a time
    pub(super) async fn save_cache_due(&self) {
        let Some((colab, _)) = self.drive_remote() else { return };
        let now = self.now();
        {
            let mut w = self.watch();
            if w.cache_saving || now - w.cache_saved_at < colab.cache_every.as_secs_f64() {
                return;
            }
            w.cache_saving = true;
            w.cache_saved_at = now;
        }
        // Not what a download writes now: a chunk is complete once it has not changed for 2 min
        if let Err(e) = self.save_cache(Some("2m")).await {
            tracing::warn!("host {}: {e:#}", self.alias);
        }
        self.watch().cache_saving = false;
    }

    /// The run's directory in the Drive folder (`experiments/<group>/<name>/run`)
    fn drive_run_dir(&self, local_dir: &Path) -> Result<String> {
        let rel = local_dir.strip_prefix(&self.local.experiments).context("the run directory is not below the experiments")?;
        self.on_drive(&format!("experiments/{}", crate::files::rel_slash(rel, Path::new(""))))
    }

    /// A checkpoint entry copied by rclone on the runtime (`COPY`)
    async fn rclone_copy(&self, src: &str, dst: &str, directory: bool, marker: Option<&str>) -> Result<()> {
        let colab = self.colab.as_ref().context("not a colab host")?;
        let conf = self.rclone_conf();
        let dir = if directory { "1" } else { "" };
        let argv = ["sh", "-c", COPY, "sh", &colab.host_rclone, &conf, src, dst, dir, marker.unwrap_or("")].map(String::from).to_vec();
        self.host().await?.run(&argv, COPY_TIMEOUT).await?.check(&format!("copying {src} to {dst}")).map(drop)
    }

    /// Copy each complete entry not on Drive yet from the run directory on the runtime into the run's Drive folder.
    /// What is there is listed once per run (the executor's memory survives a new executor of the row)
    pub(super) async fn keep_on_drive(&self, local_dir: &Path, rels: Vec<String>, rule: &crate::adapter::Checkpoints) -> Result<()> {
        let Ok(remote_dir) = self.drive_run_dir(local_dir) else { return Ok(()) };
        let listed = self.watch().kept.contains_key(&remote_dir);
        if !listed {
            let there: Vec<String> = self.kept_on_drive(local_dir, rule).await?.into_iter().map(|c| c.rel).collect();
            self.watch().kept.insert(remote_dir.clone(), there.into_iter().collect());
        }
        let run = self.remote_run_dir(local_dir)?;
        for rel in rels {
            // Marked first: a poll meanwhile does not copy it a second time
            if !self.watch().kept.get_mut(&remote_dir).is_some_and(|k| k.insert(rel.clone())) {
                continue;
            }
            let copied = self.rclone_copy(&format!("{run}/{rel}"), &format!("{remote_dir}/{rel}"), rule.directory, rule.complete.as_deref()).await;
            match copied {
                Ok(()) => tracing::info!("host {}: checkpoint {rel} kept on Drive", self.alias),
                Err(e) => {
                    self.watch().kept.get_mut(&remote_dir).map(|k| k.remove(&rel));
                    bail!("keeping {rel} on Drive: {e:#}");
                }
            }
        }
        Ok(())
    }

    /// The run's checkpoint entries on Drive, listed by this machine's rclone (`lsjson`: no runtime needed)
    pub(super) async fn kept_on_drive(&self, local_dir: &Path, rule: &crate::adapter::Checkpoints) -> Result<Vec<Ckpt>> {
        let Some((colab, _)) = self.drive_remote() else { return Ok(vec![]) };
        let dir = self.drive_run_dir(local_dir)?;
        let args = ["lsjson", "-R", "--files-only", &dir];
        let listed = tokio::time::timeout(LIST_TIMEOUT, crate::procs::run(&colab.rclone.to_string_lossy(), &args, Path::new("/"), &[]))
            .await
            .with_context(|| format!("listing {dir} took over {} s", LIST_TIMEOUT.as_secs()))??;
        if listed.code == Some(NOT_FOUND) {
            return Ok(vec![]);
        }
        let listed = listed.check(&format!("listing {dir} (rclone lsjson)"))?;
        let files = parse_lsjson(&listed.stdout).with_context(|| format!("rclone lsjson of {dir}"))?;
        let names: std::collections::HashSet<String> = files.iter().map(|f| f.0.clone()).collect();
        Ok(rule.entries(files, |entry, marker| names.contains(&format!("{entry}/{marker}"))))
    }

    /// The resume's checkpoint `rel` from the run's Drive folder into the run directory `run` on the runtime: whether
    /// Drive had it complete
    pub(super) async fn restore_from_drive(&self, local_dir: &Path, rel: &str, run: &str, rule: &crate::adapter::Checkpoints) -> Result<bool> {
        if self.drive_remote().is_none() || !self.kept_on_drive(local_dir, rule).await?.iter().any(|c| c.rel == rel && c.complete) {
            return Ok(false);
        }
        let remote_dir = self.drive_run_dir(local_dir)?;
        self.rclone_copy(&format!("{remote_dir}/{rel}"), &format!("{run}/{rel}"), rule.directory, None).await?;
        Ok(true)
    }
}

/// The files of an `rclone lsjson -R --files-only` listing: (path with '/', bytes, mtime)
fn parse_lsjson(stdout: &str) -> Result<Vec<(String, u64, f64)>> {
    let listed: Vec<serde_json::Value> = serde_json::from_str(stdout)?;
    let file = |f: &serde_json::Value| Some((f["Path"].as_str()?.to_string(), f["Size"].as_u64()?, epoch(f["ModTime"].as_str()?)?));
    listed.iter().map(|f| file(f).with_context(|| format!("an entry without Path, Size or ModTime: {f}"))).collect()
}

/// Seconds since the epoch of an RFC 3339 time as rclone writes it (`2026-12-21T10:00:00.123456789+01:00`)
fn epoch(t: &str) -> Option<f64> {
    let num = |s: &str| s.parse::<i64>().ok();
    let (date, time) = t.split_once(['T', ' '])?;
    let mut d = date.splitn(3, '-').map(num);
    let (y, m, day) = (d.next()??, d.next()??, d.next()??);
    let (clock, offset) = match time.find(['Z', 'z', '+', '-']) {
        Some(i) => time.split_at(i),
        None => return None,
    };
    let offset = match offset {
        "Z" | "z" => 0,
        o => {
            let (h, mi) = o[1..].split_once(':')?;
            let secs = num(h)? * 3600 + num(mi)? * 60;
            if o.starts_with('-') { -secs } else { secs }
        }
    };
    let mut c = clock.splitn(3, ':');
    let (h, mi, s) = (num(c.next()?)?, num(c.next()?)?, c.next()?.parse::<f64>().ok()?);
    // Howard Hinnant's days_from_civil
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    Some((days * 86_400 + h * 3600 + mi * 60 - offset) as f64 + s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// rclone's lsjson as of 1.76 (nanoseconds, an offset or Z)
    #[test]
    fn lsjson_listings_parse() {
        assert_eq!(epoch("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(epoch("2026-12-21T10:00:00Z"), Some(1_797_847_200.0));
        assert_eq!(epoch("2026-12-21T11:00:00.5+01:00"), Some(1_797_847_200.5));
        assert_eq!(epoch("2000-03-01T00:00:00-00:30"), Some(951_870_600.0));
        assert_eq!(epoch("garbage"), None);
        let listed = r#"[{"Path":"ckpt/step=30.ckpt","Name":"step=30.ckpt","Size":2,"MimeType":"application/octet-stream","ModTime":"2026-12-21T10:00:00.000000000Z","IsDir":false}]"#;
        assert_eq!(parse_lsjson(listed).unwrap(), [("ckpt/step=30.ckpt".to_string(), 2, 1_797_847_200.0)]);
        assert!(parse_lsjson("[{\"Path\":\"x\"}]").is_err());
    }
}
