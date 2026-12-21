//! A colab host's Drive folder, mounted on its runtime with rclone: the stream cache lives there, and each complete
//! checkpoint is kept there, so that a new runtime reads the cached chunks and resumes from where the lost one was.
//!
//! The folder is an rclone remote of this machine (`drive_remote`, e.g. `expmgr-drive:expmgr`, authorized once with
//! `--drive-scope drive.file`). Its config, with the OAuth token, goes to the runtime on stdin into the secrets
//! directory (0700 in the host's workdir, never on Drive, never in a command line or a log), and is deleted at
//! `host stop`. Checkpoints go to Drive with `rclone copyto` past the mount (whose write-back would return before the
//! upload ends): a file appears on Drive only whole.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

use super::{SshHost, colab};
use crate::executor::Ckpt;

/// The file that tells that Drive is mounted: written through rclone into the folder itself, so the mount point shows
/// it only while the folder is mounted there
const MARKER: &str = ".expmgr-drive";

/// The directory of the host's secrets, in its workdir (on a colab runtime under /content, never on Drive)
const SECRETS: &str = ".expmgr-secrets";

/// The rclone config of the Drive remote, in the secrets directory
const RCLONE_CONF: &str = "rclone.conf";

/// How long a copy of a checkpoint to or from Drive may take
const COPY_TIMEOUT: Duration = Duration::from_secs(3 * 3600);

/// rclone on the runtime, from rclone.org when missing ($1: where it goes). rclone mounts with `fusermount3`; Colab's
/// Ubuntu has FUSE 2's `fusermount` only, which does the same for it (measured 2026-12-21, rclone 1.76.1)
const INSTALL_RCLONE: &str = r#"if ! command -v fusermount3 >/dev/null && f=$(command -v fusermount); then ln -sf "$f" /usr/local/bin/fusermount3; fi
test -x "$1" && exit 0
set -e; t=$(mktemp -d); cd "$t"
curl -fsSL -o rclone.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip
python3 -c 'import zipfile; zipfile.ZipFile("rclone.zip").extractall(".")'
install -m 755 rclone-*-linux-amd64/rclone "$1"; cd /; rm -rf "$t""#;

/// A secret from stdin into `$1/$2`: the directory 0700, the file 0600, whole or not at all
const WRITE_SECRET: &str = r#"umask 077; mkdir -p "$1" && chmod 700 "$1" && cat > "$1/.$2.tmp" && mv -f "$1/.$2.tmp" "$1/$2""#;

/// The mount, unless the folder is mounted there already ($1 rclone, $2 config, $3 remote, $4 mount point, $5 cache)
const MOUNT: &str = r#"test -f "$4/.expmgr-drive" && exit 0
mkdir -p "$4" "$5" || exit 1
"$1" touch --config "$2" "$3/.expmgr-drive" || exit 1
exec "$1" mount --config "$2" "$3" "$4" --daemon --vfs-cache-mode full --vfs-cache-max-size 20G --cache-dir "$5" --dir-cache-time 30s"#;

/// Unmount and delete the secrets ($1 mount point, $2 secrets)
const UNMOUNT: &str = r#"fusermount -uz "$1" 2>/dev/null || umount -l "$1" 2>/dev/null; rm -rf "$2"; true"#;

/// A checkpoint entry from `$3` to `$4` ($1 rclone, $2 config, $5 a path that is a directory if the entry is one, $6
/// the marker of a complete directory: copied last)
const COPY: &str = r#"r="$1"; c="$2"; src="$3"; dst="$4"; m="$6"
if [ -d "$5" ]; then
  if [ -n "$m" ]; then "$r" copy --config "$c" --exclude "/$m" "$src" "$dst" || exit 1; exec "$r" copyto --config "$c" "$src/$m" "$dst/$m"; fi
  exec "$r" copy --config "$c" "$src" "$dst"
fi
exec "$r" copyto --config "$c" "$src" "$dst""#;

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

    /// Where the trainings cache the stream: the host's setting, else a colab runtime's Drive folder (`<drive>/cache`)
    /// or, without one, its own disk (`<workdir>/cache`)
    pub(super) fn stream_cache(&self) -> Option<String> {
        let colab = || {
            let c = self.colab.as_ref()?;
            Some(if self.data.drive_remote.is_some() { format!("{}/cache", c.drive) } else { format!("{}/cache", self.workdir) })
        };
        self.data.stream_cache.clone().or_else(colab)
    }

    /// The colab session and Drive remote of a host that has both
    pub(super) fn drive_remote(&self) -> Option<(&colab::Colab, &str)> {
        Some((self.colab.as_ref()?, self.data.drive_remote.as_deref()?))
    }

    /// Whether the trainings need the runtime's Drive mounted: a colab host with a Drive remote (its checkpoints are
    /// kept there), or whose stream cache is below the mount point
    pub(super) fn needs_drive(&self) -> Option<&colab::Colab> {
        let colab = self.colab.as_ref()?;
        let cache_on_drive = self.stream_cache().is_some_and(|c| c.starts_with(&format!("{}/", colab.drive)));
        (self.data.drive_remote.is_some() || cache_on_drive).then_some(colab)
    }

    /// Whether Drive is mounted on the runtime (its marker shows through the mount point)
    pub async fn drive_mounted(&self) -> Result<bool> {
        let colab = self.colab.as_ref().context("not a colab host")?;
        let argv = ["test".to_string(), "-f".into(), format!("{}/{MARKER}", colab.drive)];
        Ok(self.host().await?.run(&argv, super::AGENT_TIMEOUT).await?.ok)
    }

    /// Mount the host's Drive folder on its runtime: rclone installed there if missing, the remote's config (with its
    /// token) from this machine's rclone into the secrets directory, then `rclone mount` as a daemon
    pub async fn mount_drive(&self) -> Result<()> {
        let (colab, remote) = self.drive_remote().with_context(|| format!("host {} has no Drive folder (`host set --drive-remote`)", self.alias))?;
        let result = async {
            ensure!(
                !self.secrets_dir().starts_with(&format!("{}/", colab.drive)),
                "the workdir of {} is on Drive: the secrets directory may not be (give a workdir under /content)",
                self.alias
            );
            let install = ["sh", "-c", INSTALL_RCLONE, "sh", &colab.host_rclone].map(String::from).to_vec();
            self.host().await?.run(&install, Duration::from_secs(300)).await?.check("installing rclone on the runtime")?;
            let name = remote.split_once(':').map_or(remote, |(n, _)| n);
            let shown = crate::procs::run(&colab.rclone.to_string_lossy(), &["config", "show", name], Path::new("/"), &[]).await;
            // Never what it printed: the token is in it
            let config = shown.ok().filter(|o| o.ok && o.stdout.trim_start().starts_with('[')).map(|o| o.stdout).with_context(|| {
                format!("`rclone config show {name}` on this machine found no remote {name}: set it up once (README: Drive for colab hosts)")
            })?;
            self.write_secret(RCLONE_CONF, config.as_bytes()).await?;
            let conf = format!("{}/{RCLONE_CONF}", self.secrets_dir());
            let cache = format!("{}/.rclone-cache", self.workdir);
            let argv = ["sh", "-c", MOUNT, "sh", &colab.host_rclone, &conf, remote, &colab.drive, &cache].map(String::from).to_vec();
            self.host().await?.run(&argv, Duration::from_secs(120)).await?.check(&format!("mounting {remote} at {}", colab.drive))?;
            ensure!(self.drive_mounted().await?, "rclone mounted {remote}, but {} does not show it", colab.drive);
            Ok(())
        }
        .await;
        let at = self.now();
        self.watch.set_drive(match &result {
            Ok(()) => colab::Drive::Mounted { at },
            Err(e) => colab::Drive::Failed { error: format!("{e:#}"), at },
        });
        result
    }

    /// Unmount Drive and delete the secrets directory (the Drive token, the R2 credentials) on the runtime
    pub async fn unmount_drive(&self) -> Result<()> {
        let drive = self.colab.as_ref().map_or_else(|| format!("{}/drive", self.workdir), |c| c.drive.clone());
        let argv = ["sh", "-c", UNMOUNT, "sh", &drive, &self.secrets_dir()].map(String::from).to_vec();
        self.host().await?.run(&argv, Duration::from_secs(60)).await?.check("unmounting Drive")?;
        self.watch.set_drive(colab::Drive::Unknown);
        Ok(())
    }

    /// The run's directory in the Drive folder: as a remote path, and below the mount point
    fn drive_run_dir(&self, local_dir: &Path) -> Result<(String, String)> {
        let (colab, remote) = self.drive_remote().context("no Drive folder")?;
        let rel = local_dir.strip_prefix(&self.local.experiments).context("the run directory is not below the experiments")?;
        let rel = format!("experiments/{}", crate::files::rel_slash(rel, Path::new("")));
        Ok((format!("{}/{rel}", remote.trim_end_matches('/')), format!("{}/{rel}", colab.drive)))
    }

    /// A checkpoint entry copied by rclone (`COPY`), `probe` telling whether it is a directory
    async fn rclone_copy(&self, src: &str, dst: &str, probe: &str, marker: Option<&str>) -> Result<()> {
        let colab = self.colab.as_ref().context("not a colab host")?;
        let conf = format!("{}/{RCLONE_CONF}", self.secrets_dir());
        let argv = ["sh", "-c", COPY, "sh", &colab.host_rclone, &conf, src, dst, probe, marker.unwrap_or("")].map(String::from).to_vec();
        self.host().await?.run(&argv, COPY_TIMEOUT).await?.check(&format!("copying {src} to {dst}")).map(drop)
    }

    /// Copy each complete entry not on Drive yet from the run directory on the runtime into the run's Drive folder.
    /// What is there is listed once per run (the executor's memory survives a new executor of the row)
    pub(super) async fn keep_on_drive(&self, local_dir: &Path, rels: Vec<String>, rule: &crate::adapter::Checkpoints) -> Result<()> {
        let Ok((remote_dir, _)) = self.drive_run_dir(local_dir) else { return Ok(()) };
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
            let src = format!("{run}/{rel}");
            let copied = self.rclone_copy(&src, &format!("{remote_dir}/{rel}"), &src, rule.complete.as_deref()).await;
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

    /// The run's checkpoint entries on Drive, listed through the mount
    pub(super) async fn kept_on_drive(&self, local_dir: &Path, rule: &crate::adapter::Checkpoints) -> Result<Vec<Ckpt>> {
        if self.needs_drive().is_none() || self.data.drive_remote.is_none() {
            return Ok(vec![]);
        }
        ensure!(self.drive_mounted().await?, "Drive is not mounted on {}", self.alias);
        let (_, mounted) = self.drive_run_dir(local_dir)?;
        self.list_entries(&mounted, rule).await
    }

    /// The resume's checkpoint `rel` from the run's Drive folder into the run directory `run` on the runtime: whether
    /// Drive had it
    pub(super) async fn restore_from_drive(&self, local_dir: &Path, rel: &str, run: &str) -> Result<bool> {
        let Ok((remote_dir, mounted)) = self.drive_run_dir(local_dir) else { return Ok(false) };
        if !self.drive_mounted().await? {
            return Ok(false);
        }
        let probe = format!("{mounted}/{rel}");
        if !self.host().await?.run(&["test".into(), "-e".into(), probe.clone()], super::AGENT_TIMEOUT).await?.ok {
            return Ok(false);
        }
        self.rclone_copy(&format!("{remote_dir}/{rel}"), &format!("{run}/{rel}"), &probe, None).await?;
        Ok(true)
    }
}
