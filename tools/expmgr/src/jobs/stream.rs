//! The data of a job whose run trained from a bucket (its config's stream root is `s3://`, as on a host). The job runs
//! on this machine, so it reads, in this order:
//! 1. a local copy of the stream that has every split of the bucket copy with the same fingerprint, by the dataset
//!    descriptors (as last described: no credentials, no request). The job gets a config of its own with that root;
//! 2. the bucket, with read-only credentials for the stream's prefix. They come from this binary as the
//!    `credential_process` of an AWS profile (`r2-credentials`): botocore asks again when they expire, however long the
//!    job runs, and no secret is stored;
//! 3. the bucket with the server's own AWS configuration, if there is one.
//!
//! None of them refuses the job when it is submitted. The choice is made again right before the start: a job can wait
//! long for its slot, and a copy may have changed meanwhile.

use super::*;
use crate::configformat::Format;
use crate::locks::Location;
use crate::r2::{PROFILE, Scope};

/// The stream of a job whose run trained from a bucket (stored with the job's spec)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobStream {
    /// The run's config, and the job's own copy of it (written at the start)
    pub config: PathBuf,
    pub copy: PathBuf,
    /// The bucket root of the run's config
    pub root: String,
    /// What the job reads: among its `reads`
    pub source: String,
}

/// Where a job on this machine reads a bucket stream from
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Source {
    Local(String),
    Minted(Scope),
    /// The bucket with the AWS configuration of the server's environment
    OwnAws,
}

impl Source {
    /// The location the job reads
    fn location(&self, root: &str) -> String {
        match self {
            Source::Local(uri) => uri.clone(),
            _ => root.to_string(),
        }
    }
}

/// The stream copies of a descriptor that were read, per stream
fn copies(d: &Value) -> impl Iterator<Item = Vec<&Value>> {
    let streams = d["streams"].as_array().into_iter().flatten();
    streams.map(|s| s["locations"].as_array().into_iter().flatten().filter(|l| l["status"] == "ok").collect())
}

/// The described copy at `root`, with the other copies of its stream
fn described<'a>(descriptors: &'a [Value], root: &str) -> Option<(&'a Value, Vec<&'a Value>)> {
    let root = Location::parse(root)?;
    let at_root = |l: &&Value| l["uri"].as_str().and_then(Location::parse).as_ref() == Some(&root);
    descriptors.iter().flat_map(copies).find_map(|ls| Some((*ls.iter().find(|l| at_root(l))?, ls)))
}

/// The local copy of the stream at `root` with the same data: every split of the bucket copy, equal by fingerprint (all
/// of them, since a data module may open splits that the job does not evaluate)
fn local_copy(descriptors: &[Value], root: &str) -> Option<String> {
    let (bucket, copies) = described(descriptors, root)?;
    let splits = bucket["splits"].as_object().filter(|s| !s.is_empty())?;
    let same = |l: &&Value| splits.iter().all(|(name, s)| s["fingerprint"].is_string() && l["splits"][name]["fingerprint"] == s["fingerprint"]);
    let local = |uri: &&str| Path::new(uri).is_absolute() && Path::new(uri).is_dir();
    copies.into_iter().filter(same).filter_map(|l| l["uri"].as_str()).find(local).map(String::from)
}

/// The variables that would win over the profile of the minted credentials if the job inherited them from the server
/// (botocore ignores empty ones)
const OVERRIDES: [&str; 4] = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"];

/// The words as a `credential_process`. botocore splits it without a shell, but another AWS client may run it in one:
/// what a shell expands within double quotes is refused (the root comes from the run's config)
fn command_line(words: &[&str]) -> Result<String> {
    if let Some(w) = words.iter().find(|w| w.contains(['"', '\\', '$', '`', '\n', '\r'])) {
        bail!("{w:?} cannot be part of the credential command: it has a quote, a backslash, a $, a backtick or a line break");
    }
    Ok(words.iter().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" "))
}

impl App {
    /// The bucket root of the stream in the config of an experiment, if it has one
    fn bucket_root(&self, e: &Experiment, config: &Path) -> Result<Option<String>> {
        let (Some(keys), Ok(text)) = (self.adapter_of(e)?.stream, std::fs::read_to_string(config)) else { return Ok(None) };
        Ok(Format::of(config).value(&text, &keys.root).filter(|root| Scope::of(root).is_some()))
    }

    async fn descriptors(self: &Arc<Self>) -> Result<Vec<Value>> {
        let app = self.clone();
        tokio::task::spawn_blocking(move || {
            app.datasets_scan(&[])?;
            Ok(app.db().datasets()?.into_iter().filter_map(|r| r.descriptor).collect())
        })
        .await?
    }

    /// Whether child processes get an AWS configuration from the server's environment
    fn own_aws(&self) -> bool {
        let pass = self.env_pass();
        let passed = |k: &&str| pass.as_ref().is_none_or(|p| p.iter().any(|x| x == k));
        ["AWS_PROFILE", "AWS_ACCESS_KEY_ID"].iter().filter(|k| passed(k)).any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
    }

    /// Where a job here reads the stream at a bucket root from, or why it cannot
    async fn stream_source(self: &Arc<Self>, root: &str) -> Result<Source> {
        if let Some(uri) = local_copy(&self.descriptors().await?, root) {
            return Ok(Source::Local(uri));
        }
        let scope = Scope::of(root).with_context(|| format!("{root} is no bucket"))?;
        if self.settings.r2_minter.available().await {
            self.credential_process(root)?;
            return Ok(Source::Minted(scope));
        }
        ensure!(
            self.own_aws(),
            "the run trained from {root}: this machine has no local copy with the same data and no credentials for the bucket. Copy \
             the stream here (Data page, Sync), or add the Keychain item {} (README: R2 credentials)",
            crate::r2::KEYCHAIN_SERVICE
        );
        Ok(Source::OwnAws)
    }

    /// The stream of a job that runs with `config` of an experiment, if that names a bucket; refused if this machine
    /// cannot read it
    pub(super) async fn job_stream(self: &Arc<Self>, e: &Experiment, config: &Path) -> Result<Option<JobStream>> {
        let Some(root) = self.bucket_root(e, config)? else { return Ok(None) };
        let source = self.stream_source(&root).await?.location(&root);
        Ok(Some(JobStream { config: config.to_path_buf(), copy: PathBuf::new(), root, source }))
    }

    /// Give a job that is about to start its stream: its config, what it reads and its AWS profile. A line for its log
    pub(super) async fn provide_stream(self: &Arc<Self>, spec: &mut JobSpec) -> Result<Option<String>> {
        let Some(mut stream) = spec.stream.clone() else { return Ok(None) };
        let source = self.stream_source(&stream.root).await?;
        let mut config = std::fs::read_to_string(&stream.config).with_context(|| format!("{}", stream.config.display()))?;
        // An earlier start may have set the profile and then had to wait
        let profile_env = crate::r2::profile_env(stream.copy.with_file_name("aws.config").display().to_string());
        spec.env.retain(|(k, _)| !OVERRIDES.contains(&k.as_str()) && !profile_env.iter().any(|(p, _)| p == k));
        let note = match &source {
            Source::Local(uri) => {
                let e = self.get(spec.experiment.as_deref().context("a stream belongs to an experiment's config")?)?;
                let keys = self.adapter_of(&e)?.stream.with_context(|| format!("the adapter of {} has no [adapter.stream] anymore", e.name))?;
                config = crate::adapter::set_keys(Format::of(&stream.config), &config, &[(&keys.root, uri)]);
                format!("data: the local copy {uri} (the same data as {})", stream.root)
            }
            Source::Minted(_) => {
                let profile = stream.copy.with_file_name("aws.config");
                let text = crate::r2::profile(&self.credential_process(&stream.root)?, &self.settings.r2_minter.endpoint().await?);
                std::fs::write(&profile, text)?;
                spec.env.extend(profile_env);
                spec.env.extend(OVERRIDES.map(|k| (k.to_string(), String::new())));
                format!("data: {} (no local copy with the same data; read-only credentials, profile {PROFILE})", stream.root)
            }
            Source::OwnAws => format!("data: {} (no local copy with the same data; the server's own AWS configuration)", stream.root),
        };
        std::fs::write(&stream.copy, config)?;
        spec.reads.retain(|r| *r != stream.source);
        stream.source = source.location(&stream.root);
        spec.reads.push(stream.source.clone());
        spec.stream = Some(stream);
        Ok(Some(note))
    }

    /// The command that prints credentials for a bucket root (`expmgr r2-credentials`)
    fn credential_process(&self, root: &str) -> Result<String> {
        let minter = &self.settings.r2_minter;
        let exe = self.settings.exe.display().to_string();
        let security = minter.security.display().to_string();
        command_line(&[&exe, "r2-credentials", root, "--security", &security, "--api", &minter.api])
    }

    /// What the forms say about the data of an experiment's jobs: null for a run that did not train from a bucket
    pub(crate) async fn stream_info(self: &Arc<Self>, e: &Experiment, config: &Path) -> Result<Value> {
        let Some(root) = self.bucket_root(e, config)? else { return Ok(Value::Null) };
        Ok(match self.stream_source(&root).await {
            Ok(Source::Local(uri)) => json!({"source": "local", "root": root, "uri": uri}),
            Ok(_) => {
                let descriptors = self.descriptors().await?;
                let splits = described(&descriptors, &root).and_then(|(l, _)| l["splits"].as_object());
                let bytes: serde_json::Map<_, _> = splits.into_iter().flatten().map(|(k, s)| (k.clone(), s["bytes"].clone())).collect();
                json!({"source": "bucket", "root": root, "bytes": bytes})
            }
            Err(e) => json!({"source": null, "root": root, "error": format!("{e:#}")}),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(local: &str, local_splits: Value, bucket_splits: Value) -> Value {
        json!({"streams": [{"id": "s", "locations": [
            {"id": "local", "uri": local, "status": "ok", "splits": local_splits},
            {"id": "r2", "uri": "s3://b/p", "status": "ok", "splits": bucket_splits},
        ]}]})
    }

    #[test]
    fn the_credential_command_has_nothing_a_shell_expands() {
        assert_eq!(command_line(&["/the repo/expmgr", "s3://b/p"]).unwrap(), r#""/the repo/expmgr" "s3://b/p""#);
        for root in ["s3://b/$(id)", "s3://b/`id`", "s3://b/$HOME", "s3://b/\"; id", "s3://b/p\\", "s3://b/p\nregion = x"] {
            assert!(command_line(&["expmgr", root]).is_err(), "{root}");
        }
    }

    #[test]
    fn a_local_copy_counts_only_with_the_same_data_in_every_split() {
        let dir = tempfile::tempdir().unwrap();
        let here = dir.path().to_str().unwrap();
        let both = json!({"train": {"fingerprint": "t"}, "val": {"fingerprint": "v"}});
        let of = |local: &str, l: &Value, b: &Value, root: &str| local_copy(&[descriptor(local, l.clone(), b.clone())], root);
        assert_eq!(of(here, &both, &both, "s3://b/p/").as_deref(), Some(here), "a trailing slash is the same root");
        assert_eq!(of(here, &both, &both, "s3://b"), None, "another root");
        assert_eq!(of("/no/such/copy", &both, &both, "s3://b/p"), None, "described, but gone");
        assert_eq!(of(here, &json!({"train": {"fingerprint": "old"}, "val": {"fingerprint": "v"}}), &both, "s3://b/p"), None);
        assert_eq!(of(here, &json!({"val": {"fingerprint": "v"}}), &both, "s3://b/p"), None, "a split is missing");
        assert_eq!(of(here, &json!({"val": {}}), &json!({"val": {}}), "s3://b/p"), None, "no fingerprints: unknown");
        assert_eq!(of(here, &json!({}), &json!({}), "s3://b/p"), None, "no splits");
        let mut unread = descriptor(here, both.clone(), both.clone());
        unread["streams"][0]["locations"][1]["status"] = json!("error");
        assert_eq!(local_copy(&[unread], "s3://b/p"), None, "the bucket could not be described");
    }
}
