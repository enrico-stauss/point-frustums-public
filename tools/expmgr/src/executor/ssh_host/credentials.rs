//! Credentials of a training's stream on a host: read-only R2 keys for the stream root's prefix, minted on this
//! machine (`crate::r2`) and written into the host's secrets directory on stdin. The training reads them through an
//! AWS profile whose `credential_process` prints that file; botocore renews them by its `Expiration`, and the server
//! writes new ones there at half their life while a run of that scope goes on: each run directory names its scope
//! (`.expmgr-r2-scope`, the key only), and the host's status reports the scopes and the runs' keys, also after a
//! restart. The agent deletes the files of a scope an hour after it expired.
//!
//! The files per scope (`r2-<hash>`): `.json` the credentials (0600), `.config` the profile (no secret), `.scope` the
//! bucket, prefix and expiry. The launch's environment names the profile and its file only, and only if this prepare
//! minted them: else the host's own AWS configuration applies.

use std::time::Duration;

use anyhow::Result;
use serde_json::{Value, json};

use super::SshHost;
use crate::executor::LaunchSpec;
use crate::r2::{Scope, TTL_SECONDS};

/// The profile of the minted credentials in their config file
const PROFILE: &str = "expmgr-r2";

/// The file in a run directory that names the scope of its credentials (its key: no secret)
const RUN_SCOPE: &str = ".expmgr-r2-scope";

/// How long a scope whose renewal failed waits before the next try
const RENEW_RETRY: f64 = 60.0;

/// The directory of the host's secrets, in its workdir (on a colab runtime under /content)
const SECRETS: &str = ".expmgr-secrets";

/// A secret of `$3` bytes from stdin into `$1/$2`: the directory 0700, the file 0600, whole or not at all (stdin also
/// ends when the server gives up the write, e.g. for a stopped preparation; other trainings may use the file)
const WRITE_SECRET: &str = r#"umask 077; mkdir -p "$1" && chmod 700 "$1" && cat > "$1/.$2.tmp" &&
[ "$(wc -c < "$1/.$2.tmp")" -eq "$3" ] && mv -f "$1/.$2.tmp" "$1/$2""#;

/// The scope of a launch's stream: its root in the configs, if it is an `s3://` one
fn scope_of(s: &LaunchSpec) -> Option<Scope> {
    let keys = s.stream.as_ref()?;
    let texts = s.configs.iter().filter_map(|c| std::fs::read_to_string(c).ok());
    texts.into_iter().find_map(|text| crate::adapter::key_value(&text, &keys.root)).and_then(|r| Scope::of(&r))
}

impl SshHost {
    pub(super) fn secrets_dir(&self) -> String {
        format!("{}/{SECRETS}", self.workdir)
    }

    /// A secret file on the host, through stdin (never a command line): 0600 in the 0700 secrets directory
    async fn write_secret(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let argv: Vec<String> = ["sh", "-c", WRITE_SECRET, "sh", &self.secrets_dir(), name, &bytes.len().to_string()].map(String::from).to_vec();
        let (out, _) = self.host().await?.run_input(&argv, Some(bytes), super::AGENT_TIMEOUT).await?;
        out.check(&format!("writing {name} into the secrets directory of {}", self.alias)).map(drop)
    }

    /// Delete the secrets directory on the host (the R2 credentials): before a colab runtime stops
    pub(super) async fn forget_secrets(&self) -> Result<()> {
        let argv = ["rm".to_string(), "-rf".into(), self.secrets_dir()];
        self.host().await?.run(&argv, Duration::from_secs(60)).await?.check("deleting the secrets").map(drop)
    }

    fn scope_file(&self, scope: &Scope, ext: &str) -> String {
        format!("{}/{}.{ext}", self.secrets_dir(), scope.key())
    }

    /// Credentials for the launch's stream on the host (run directory `run`), unless it has none or reads no bucket;
    /// without the Keychain item the host's own AWS configuration applies (said in the build log), and the launch
    /// names no profile (`credentials_env`)
    pub(super) async fn provide_credentials(&self, s: &LaunchSpec, run: &str) -> Result<Option<String>> {
        self.watch().minted.remove(&s.experiment);
        let Some(scope) = scope_of(s) else { return Ok(None) };
        if !self.minter.available().await {
            let item = crate::r2::KEYCHAIN_SERVICE;
            return Ok(Some(format!("R2: no Keychain item {item} here to mint credentials: the host's own AWS configuration applies")));
        }
        let expires = self.mint_into(&scope).await?;
        let mark = ["sh", "-c", r#"printf %s "$2" > "$1""#, "sh", &format!("{run}/{RUN_SCOPE}"), &scope.key()].map(String::from);
        self.host().await?.run(&mark.to_vec(), super::AGENT_TIMEOUT).await?.check("naming the run's credentials")?;
        self.watch().minted.insert(s.experiment.clone(), scope.key());
        Ok(Some(format!("R2: read-only credentials for s3://{}/{} (profile {PROFILE}, renewed before {expires:.0})", scope.bucket, scope.prefix)))
    }

    /// Mint credentials for `scope` and write their files on the host: when they expire
    async fn mint_into(&self, scope: &Scope) -> Result<f64> {
        let minted = self.minter.mint(scope).await?;
        self.write_secret(&format!("{}.json", scope.key()), minted.process_json.as_bytes()).await?;
        let profile = format!(
            "[profile {PROFILE}]\ncredential_process = cat {}\nendpoint_url = {}\nregion = auto\n",
            self.scope_file(scope, "json"),
            minted.endpoint
        );
        self.write_secret(&format!("{}.config", scope.key()), profile.as_bytes()).await?;
        let record = json!({"bucket": scope.bucket, "prefix": scope.prefix, "expires": minted.expires});
        self.write_secret(&format!("{}.scope", scope.key()), record.to_string().as_bytes()).await?;
        Ok(minted.expires)
    }

    /// The training's variables for the credentials its prepare minted (paths and a profile name, no secret); none
    /// if it minted none
    pub(super) fn credentials_env(&self, s: &LaunchSpec) -> Vec<(String, String)> {
        let Some(scope) = scope_of(s).filter(|sc| self.watch().minted.get(&s.experiment) == Some(&sc.key())) else { return vec![] };
        vec![
            ("AWS_CONFIG_FILE".into(), self.scope_file(&scope, "config")),
            ("AWS_PROFILE".into(), PROFILE.into()),
            // No other key of the host's own files may take precedence
            ("AWS_SHARED_CREDENTIALS_FILE".into(), "/dev/null".into()),
        ]
    }

    /// Renew the credentials whose life is half gone, of the scopes the host's polled runs name (the host's status).
    /// One renewal at a time; a failed one is tried again after `RENEW_RETRY`
    pub(super) async fn renew_credentials(&self, status: &Value) {
        let Ok(_one) = self.renewing.try_lock() else { return };
        let now = self.now();
        let used: std::collections::HashSet<&str> = status["dirs"].as_object().into_iter().flatten().filter_map(|(_, d)| d["r2_scope"].as_str()).collect();
        for s in status["scopes"].as_array().into_iter().flatten() {
            let (Some(key), Some(bucket), Some(prefix), Some(expires)) = (s["key"].as_str(), s["bucket"].as_str(), s["prefix"].as_str(), s["expires"].as_f64()) else {
                continue;
            };
            let failed = self.watch().renew_failed.get(key).copied();
            if !renewal_due(used.contains(key), expires, failed, now) {
                continue;
            }
            let scope = Scope { bucket: bucket.into(), prefix: prefix.into() };
            match self.mint_into(&scope).await {
                Ok(_) => {
                    self.watch().renew_failed.remove(key);
                    tracing::info!("host {}: R2 credentials for s3://{bucket}/{prefix} renewed", self.alias);
                }
                Err(e) => {
                    self.watch().renew_failed.insert(key.to_string(), now);
                    tracing::warn!("host {}: renewing the R2 credentials for s3://{bucket}/{prefix}: {e:#}", self.alias);
                }
            }
        }
    }
}

/// Whether a scope's credentials are renewed now: a polled run uses it, half their life is gone, and no renewal failed
/// within `RENEW_RETRY`
fn renewal_due(used: bool, expires: f64, failed_at: Option<f64>, now: f64) -> bool {
    used && expires - now <= TTL_SECONDS as f64 / 2.0 && failed_at.is_none_or(|t| now - t >= RENEW_RETRY)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A write given up on its way (stdin ends early) leaves the credentials that another training may be using
    #[test]
    fn half_a_secret_replaces_nothing() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let write = |sent: &str, bytes: usize| {
            let mut cmd = std::process::Command::new("sh");
            cmd.args(["-c", WRITE_SECRET, "sh", ".", "r2.json", &bytes.to_string()]).current_dir(dir.path());
            let mut child = cmd.stdin(std::process::Stdio::piped()).spawn().unwrap();
            child.stdin.take().unwrap().write_all(sent.as_bytes()).unwrap();
            child.wait().unwrap().success()
        };
        assert!(write("the old one", 11));
        assert!(!write("the n", 11) && !write("", 11));
        assert_eq!(std::fs::read_to_string(dir.path().join("r2.json")).unwrap(), "the old one");
    }

    /// Only the scopes of runs that go on, at half their life, and not again right after a failure
    #[test]
    fn renewal_is_due_for_used_scopes_at_half_life_after_a_pause_on_failure() {
        let half = TTL_SECONDS as f64 / 2.0;
        assert!(renewal_due(true, 1000.0 + half, None, 1000.0));
        assert!(!renewal_due(true, 1000.0 + half + 1.0, None, 1000.0), "more than half left");
        assert!(!renewal_due(false, 1000.0, None, 1000.0), "no run uses it");
        assert!(!renewal_due(true, 1000.0, Some(990.0), 1000.0), "failed 10 s ago");
        assert!(renewal_due(true, 1000.0, Some(1000.0 - RENEW_RETRY), 1000.0));
    }
}
