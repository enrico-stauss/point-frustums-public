//! Credentials of a training's stream on a host: read-only R2 keys for the stream root's prefix, minted on this
//! machine (`crate::r2`) and written into the host's secrets directory on stdin. The training reads them through an
//! AWS profile whose `credential_process` prints that file; botocore renews them by its `Expiration`, and the server
//! writes new ones there at half their life (the host's status names the scopes it holds: also after a restart).
//!
//! The files per scope (`r2-<hash>`): `.json` the credentials (0600), `.config` the profile (no secret), `.scope` the
//! bucket, prefix and expiry. The launch's environment names the profile and its file only.

use std::time::Duration;

use anyhow::Result;
use serde_json::{Value, json};

use super::SshHost;
use crate::executor::LaunchSpec;
use crate::r2::{Scope, TTL_SECONDS};

/// The profile of the minted credentials in their config file
const PROFILE: &str = "expmgr-r2";

/// The directory of the host's secrets, in its workdir (on a colab runtime under /content)
const SECRETS: &str = ".expmgr-secrets";

/// A secret from stdin into `$1/$2`: the directory 0700, the file 0600, whole or not at all
const WRITE_SECRET: &str = r#"umask 077; mkdir -p "$1" && chmod 700 "$1" && cat > "$1/.$2.tmp" && mv -f "$1/.$2.tmp" "$1/$2""#;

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
        let argv: Vec<String> = ["sh", "-c", WRITE_SECRET, "sh", &self.secrets_dir(), name].map(String::from).to_vec();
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

    /// Credentials for the launch's stream on the host, unless it has none or reads no bucket; without the Keychain
    /// item the host's own AWS configuration applies (said in the build log)
    pub(super) async fn provide_credentials(&self, s: &LaunchSpec) -> Result<Option<String>> {
        let Some(scope) = scope_of(s) else { return Ok(None) };
        if !self.minter.available().await {
            let item = crate::r2::KEYCHAIN_SERVICE;
            return Ok(Some(format!("R2: no Keychain item {item} here to mint credentials: the host's own AWS configuration applies")));
        }
        let expires = self.mint_into(&scope).await?;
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

    /// The training's variables for its stream's credentials (paths and a profile name, no secret)
    pub(super) fn credentials_env(&self, s: &LaunchSpec) -> Vec<(String, String)> {
        let Some(scope) = scope_of(s) else { return vec![] };
        vec![
            ("AWS_CONFIG_FILE".into(), self.scope_file(&scope, "config")),
            ("AWS_PROFILE".into(), PROFILE.into()),
            // No other key of the host's own files may take precedence
            ("AWS_SHARED_CREDENTIALS_FILE".into(), "/dev/null".into()),
        ]
    }

    /// Renew the credentials whose life is half gone, by the scopes of the host's status. One renewal at a time; a
    /// failure is logged and tried again at the next sync
    pub(super) async fn renew_credentials(&self, status: &Value) {
        let Ok(_one) = self.renewing.try_lock() else { return };
        let now = self.now();
        for s in status["scopes"].as_array().into_iter().flatten() {
            let (Some(bucket), Some(prefix), Some(expires)) = (s["bucket"].as_str(), s["prefix"].as_str(), s["expires"].as_f64()) else { continue };
            if expires - now > TTL_SECONDS as f64 / 2.0 {
                continue;
            }
            let scope = Scope { bucket: bucket.into(), prefix: prefix.into() };
            match self.mint_into(&scope).await {
                Ok(_) => tracing::info!("host {}: R2 credentials for s3://{bucket}/{prefix} renewed", self.alias),
                Err(e) => tracing::warn!("host {}: renewing the R2 credentials for s3://{bucket}/{prefix}: {e:#}", self.alias),
            }
        }
    }
}
