//! Short-lived, read-only R2 credentials for one bucket prefix, minted on this machine for a training on a host
//! (Cloudflare's temporary access credentials). The parent API token and access key id stay in this machine's Keychain
//! (one item, `KEYCHAIN_SERVICE`); expmgr reads them per mint and never writes, logs or sends them anywhere but to
//! Cloudflare's API. The minted credentials go to the host on stdin (`ssh_host/credentials.rs`), or to a job on this
//! machine from `expmgr r2-credentials` (`jobs/stream.rs`).
//!
//! Setup (once): an R2 API token with read access to the bucket (its Access Key ID is the parent), and a Cloudflare
//! API token that may create temporary credentials; then
//! `security add-generic-password -s expmgr-r2-mint -a <account_id>:<parent_access_key_id> -w` (prompts for the API
//! token).

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

/// The Keychain item: account `<account_id>:<parent_access_key_id>`, password the Cloudflare API token
pub const KEYCHAIN_SERVICE: &str = "expmgr-r2-mint";
/// How long minted credentials live (Cloudflare allows up to 7 days); renewed at half of it
pub const TTL_SECONDS: u64 = 6 * 3600;

/// The AWS profile that reads minted credentials
pub const PROFILE: &str = "expmgr-r2";

/// The AWS config file with that profile: `process` prints the credentials (`Minted::process_json`)
pub fn profile(process: &str, endpoint: &str) -> String {
    format!("[profile {PROFILE}]\ncredential_process = {process}\nendpoint_url = {endpoint}\nregion = auto\n")
}

/// The variables that select that profile in `config_file` (no secret)
pub fn profile_env(config_file: String) -> Vec<(String, String)> {
    vec![
        ("AWS_CONFIG_FILE".into(), config_file),
        ("AWS_PROFILE".into(), PROFILE.into()),
        // No other key of the machine's own files may take precedence
        ("AWS_SHARED_CREDENTIALS_FILE".into(), "/dev/null".into()),
    ]
}

/// A bucket prefix that a training reads: `s3://bucket/prefix` of its stream root
#[derive(Clone, Debug, PartialEq)]
pub struct Scope {
    pub bucket: String,
    /// With a trailing `/`: the stream's objects and nothing beside them
    pub prefix: String,
}

impl Scope {
    /// The scope of a stream root, if it is an `s3://` one
    pub fn of(root: &str) -> Option<Self> {
        let (bucket, prefix) = root.strip_prefix("s3://")?.split_once('/').unwrap_or((root.strip_prefix("s3://")?, ""));
        let prefix = prefix.trim_matches('/');
        (!bucket.is_empty()).then(|| Self { bucket: bucket.into(), prefix: if prefix.is_empty() { String::new() } else { format!("{prefix}/") } })
    }

    /// A short name of the scope for the host's files
    pub fn key(&self) -> String {
        use sha2::Digest;
        let hash = sha2::Sha256::digest(format!("{}/{}", self.bucket, self.prefix).as_bytes());
        format!("r2-{}", hash.iter().take(6).map(|b| format!("{b:02x}")).collect::<String>())
    }
}

/// Credentials for one scope: the `credential_process` answer (JSON with `Expiration`, the only copy of the secret),
/// the S3 endpoint and when they expire
pub struct Minted {
    pub process_json: String,
    pub endpoint: String,
    pub expires: f64,
}

/// Where minting reaches the Keychain and Cloudflare (tests: fakes)
#[derive(Clone, Debug)]
pub struct Minter {
    /// macOS' `security`
    pub security: std::path::PathBuf,
    /// Cloudflare's API base
    pub api: String,
}

impl Default for Minter {
    fn default() -> Self {
        Self { security: "/usr/bin/security".into(), api: "https://api.cloudflare.com/client/v4".into() }
    }
}

impl Minter {
    /// Whether the Keychain item for minting is there (its attributes only, not the token)
    pub async fn available(&self) -> bool {
        self.security(&["find-generic-password", "-s", KEYCHAIN_SERVICE]).await.is_ok()
    }

    /// Read-only credentials for `scope`, valid for `TTL_SECONDS`
    pub async fn mint(&self, scope: &Scope) -> Result<Minted> {
        let (account, parent, token) = self.keychain().await?;
        let url = format!("{}/accounts/{account}/r2/temp-access-credentials", self.api.trim_end_matches('/'));
        let mut body = json!({"bucket": scope.bucket, "parentAccessKeyId": parent, "permission": "object-read-only", "ttlSeconds": TTL_SECONDS});
        if !scope.prefix.is_empty() {
            body["prefixes"] = json!([scope.prefix]);
        }
        let started = crate::db::now();
        let answer = tokio::task::spawn_blocking(move || post(&url, &token, &body)).await??;
        let r = &answer["result"];
        let (Some(id), Some(secret), Some(session)) = (r["accessKeyId"].as_str(), r["secretAccessKey"].as_str(), r["sessionToken"].as_str()) else {
            bail!("Cloudflare minted no credentials for s3://{}/{} (an answer without accessKeyId)", scope.bucket, scope.prefix);
        };
        // A minute short of the real end, so that a client renews before Cloudflare refuses them
        let expires = started + TTL_SECONDS as f64 - 60.0;
        let process = json!({"Version": 1, "AccessKeyId": id, "SecretAccessKey": secret, "SessionToken": session, "Expiration": iso_utc(expires)});
        Ok(Minted { process_json: process.to_string(), endpoint: endpoint(&account), expires })
    }

    /// The S3 endpoint of the account
    pub async fn endpoint(&self) -> Result<String> {
        Ok(endpoint(&self.keychain().await?.0))
    }

    /// The account id, the parent access key id and the API token of the Keychain item
    async fn keychain(&self) -> Result<(String, String, String)> {
        let missing = || {
            format!(
                "no Keychain item {KEYCHAIN_SERVICE} for minting R2 credentials: add it with `security add-generic-password -s \
                 {KEYCHAIN_SERVICE} -a <account_id>:<parent_access_key_id> -w` (README: R2 credentials)"
            )
        };
        let attributes = self.security(&["find-generic-password", "-s", KEYCHAIN_SERVICE]).await.with_context(missing)?;
        let account = attributes.lines().find_map(|l| l.trim().strip_prefix("\"acct\"<blob>=\"")?.strip_suffix('"')).with_context(missing)?;
        let (account_id, parent) = account.split_once(':').with_context(missing)?;
        let token = self.security(&["find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"]).await.with_context(missing)?;
        let token = token.trim_end_matches('\n').to_string();
        ensure!(!token.is_empty() && !account_id.is_empty() && !parent.is_empty(), missing());
        Ok((account_id.into(), parent.into(), token))
    }

    /// `security` with `args`: its stdout. A failure names the command only, never what it printed
    async fn security(&self, args: &[&str]) -> Result<String> {
        let out = crate::procs::run(&self.security.to_string_lossy(), args, Path::new("/"), &[]).await?;
        ensure!(out.ok, "`security {}` failed", args[..2].join(" "));
        Ok(out.stdout)
    }
}

fn endpoint(account: &str) -> String {
    format!("https://{account}.r2.cloudflarestorage.com")
}

/// POST `body` to Cloudflare with the token: the answer, or an error with Cloudflare's messages (never the token)
fn post(url: &str, token: &str, body: &Value) -> Result<Value> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(60))).http_status_as_error(false).build().into();
    let mut response = agent.post(url).header("Authorization", &format!("Bearer {token}")).send_json(body).context("reaching Cloudflare's API")?;
    let status = response.status();
    let answer: Value = response.body_mut().read_json().unwrap_or(Value::Null);
    if !status.is_success() || answer["success"] != true {
        let said: Vec<String> = answer["errors"].as_array().into_iter().flatten().filter_map(|e| e["message"].as_str().map(String::from)).collect();
        bail!(
            "Cloudflare refused to mint R2 credentials (HTTP {}: {}): check the API token of the Keychain item {KEYCHAIN_SERVICE} \
             (it needs to create temporary R2 credentials) and the parent access key id",
            status.as_u16(),
            said.join("; ")
        );
    }
    Ok(answer)
}

/// Unix seconds as ISO 8601 UTC (`2026-12-21T15:04:05Z`), what `credential_process` gives as `Expiration`
fn iso_utc(t: f64) -> String {
    let secs = t.floor() as i64;
    let (days, rest) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_of_stream_roots() {
        let s = Scope::of("s3://nuscenes-trainval/nuscenes-trainval-lidar/").unwrap();
        assert_eq!((s.bucket.as_str(), s.prefix.as_str()), ("nuscenes-trainval", "nuscenes-trainval-lidar/"));
        assert_eq!(Scope::of("s3://b").unwrap().prefix, "");
        assert!(Scope::of("litdata/x").is_none() && Scope::of("s3:///x").is_none());
        assert_ne!(s.key(), Scope::of("s3://nuscenes-trainval/other").unwrap().key());
    }

    #[test]
    fn expirations_are_iso_utc() {
        assert_eq!(iso_utc(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_utc(1_798_000_000.9), "2026-12-23T04:26:40Z");
        assert_eq!(iso_utc(951_782_400.0), "2000-02-29T00:00:00Z");
    }
}
