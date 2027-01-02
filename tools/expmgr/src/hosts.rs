//! Hosts: machines reached over a transport (ssh.rs) by their ~/.ssh/config alias, and `check`, which probes what
//! a host offers (GPUs, CUDA, tools, disk) in one round trip.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::db::{Db, now};
use crate::plugins::Fields;
use crate::ssh::Transport;

#[derive(Debug, Serialize)]
pub struct Host {
    pub alias: String,
    /// Absolute path on the host under which expmgr keeps its files
    pub workdir: String,
    /// How many GPUs a training there uses (as given; None: not set)
    pub gpus: Option<i64>,
    /// The GPUs' compute capabilities found by the last check ("7.5", "8.0;9.0")
    pub cuda_arch: Option<String>,
    /// The last successful check
    pub last_seen: Option<f64>,
    /// What the last check found (see `parse_probe`), or `{"error": ...}`
    pub last_status: Option<Value>,
    /// Set for the build of the extension there (besides `cuda_arch`), e.g. FORCE_CUDA=1
    pub build_env: BTreeMap<String, String>,
    #[serde(flatten)]
    pub costs: Costs,
    /// How many trainings it runs at once (one N-GPU DDP run takes one slot)
    pub slots: i64,
    /// Whether it takes new trainings (a hold of this host only; its running ones go on)
    pub enabled: bool,
    /// `ssh`, `colab` (a Colab runtime, started and stopped through the Colab CLI) or `plugin`
    pub kind: Kind,
    /// A colab host's session (`colab new -s`) and GPU (`--gpu`)
    pub colab_session: Option<String>,
    pub colab_gpu: Option<String>,
    /// The plugin that starts and stops a plugin host's machine, and its values for the plugin's fields
    pub provider: Option<String>,
    pub provider_fields: Fields,
    #[serde(flatten)]
    pub data: DataAccess,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Ssh,
    Colab,
    /// A machine that a plugin (`provider`) starts and stops
    Plugin,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ssh => "ssh",
            Self::Colab => "colab",
            Self::Plugin => "plugin",
        }
    }
}

/// How a host's trainings read their data: where the stream's chunks are cached
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DataAccess {
    /// The training's stream cache directory on the host (the adapter's `stream` keys), sized to keep every chunk
    pub stream_cache: Option<String>,
}

impl DataAccess {
    fn validate(&self) -> Result<()> {
        if let Some(p) = &self.stream_cache {
            ensure!(
                p.starts_with('/') && crate::ssh::is_plain_path(p),
                "stream_cache {p:?}: give an absolute path on the host of letters, digits and /._-+@=, only"
            );
        }
        Ok(())
    }
}

/// A name of letters, digits, '.', '_' and '-' (a session, a GPU)
fn is_name(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// A colab host names its session (and, for `host start`, its GPU); an ssh host neither
pub fn validate_colab(kind: Kind, session: Option<&str>, gpu: Option<&str>) -> Result<()> {
    match kind {
        Kind::Colab => {
            let session = session.context("a colab host needs its session: `--session NAME` (`colab new -s NAME`)")?;
            ensure!(is_name(session), "colab session {session:?}: use letters, digits, '.', '_', '-'");
            ensure!(gpu.is_none_or(is_name), "colab GPU {gpu:?}: give the Colab CLI's name, e.g. T4, L4, A100");
        }
        Kind::Ssh | Kind::Plugin => ensure!(session.is_none() && gpu.is_none(), "a session and a GPU are for colab hosts (`--kind colab`)"),
    }
    Ok(())
}

impl Host {
    /// A host as `add` makes it, never checked
    #[cfg(test)]
    pub(crate) fn bare(alias: &str, workdir: &str) -> Self {
        Self {
            alias: alias.into(),
            workdir: workdir.into(),
            gpus: None,
            cuda_arch: None,
            last_seen: None,
            last_status: None,
            build_env: BTreeMap::new(),
            slots: 1,
            enabled: true,
            costs: Costs::default(),
            kind: Kind::Ssh,
            colab_session: None,
            colab_gpu: None,
            provider: None,
            provider_fields: Fields::new(),
            data: DataAccess::default(),
        }
    }
}

/// What bounds a host's cost: the bandwidth of a pull, and the idle watchdog (off without `idle_shutdown_min`)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Costs {
    /// rsync's --bwlimit of a pull (KiB/s); None: unlimited
    pub bwlimit_kbps: Option<i64>,
    /// The watchdog shuts the host down after this many minutes without a training of expmgr ...
    pub idle_shutdown_min: Option<i64>,
    /// ... and this many hours without a poll of the server (None: 2)
    pub idle_poll_hours: Option<f64>,
    /// How it shuts the host down (argv; None: `sudo shutdown -h now`)
    pub shutdown_cmd: Option<Vec<String>>,
}

impl Costs {
    fn validate(&self) -> Result<()> {
        let positive = |what: &str, v: Option<f64>| match v {
            Some(v) if !(v.is_finite() && v > 0.0) => bail!("{what} {v}: give a positive number, or null for the default"),
            _ => Ok(()),
        };
        positive("bwlimit_kbps", self.bwlimit_kbps.map(|v| v as f64))?;
        positive("idle_shutdown_min", self.idle_shutdown_min.map(|v| v as f64))?;
        positive("idle_poll_hours", self.idle_poll_hours)?;
        if let Some(argv) = &self.shutdown_cmd {
            let ok = !argv.is_empty() && argv.iter().all(|a| !a.is_empty() && !a.chars().any(char::is_control));
            ensure!(ok, "shutdown_cmd {argv:?}: give the command's words, e.g. [\"sudo\", \"shutdown\", \"-h\", \"now\"]");
        }
        Ok(())
    }
}

/// An alias goes to ssh as its destination: a leading '-' would be read as an option. `local` is the id of the
/// executor on this machine, which a host must not shadow
pub fn validate_alias(alias: &str) -> Result<()> {
    let ok = alias.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    if alias.is_empty() || alias.starts_with('-') || !ok {
        bail!("host alias {alias:?}: use the name of a Host entry in ~/.ssh/config (letters, digits, '.', '_', '-')");
    }
    if alias.eq_ignore_ascii_case("local") {
        bail!("host alias {alias:?} is taken by this machine's executor; add a Host entry under another name");
    }
    Ok(())
}

/// The workdir goes into shell lines and paths on the host: absolute, and one line. Never a root (`/`, or a drive
/// root such as `C:/`), where expmgr's directories would mix with the system's
pub fn validate_workdir(workdir: &str) -> Result<()> {
    if !workdir.starts_with('/') || workdir.chars().any(char::is_control) {
        bail!("workdir {workdir:?} must be an absolute path on the host without control characters, e.g. /nvme/expmgr");
    }
    // What rsync and git take unquoted: refused here rather than at the first start on the host
    if !crate::ssh::is_plain_path(workdir) {
        bail!("workdir {workdir:?} may hold letters, digits and /._-+@=, only (rsync and git take it unquoted), e.g. /nvme/expmgr");
    }
    let rest = workdir.trim_matches('/');
    let drive = rest.len() == 2 && rest.as_bytes()[0].is_ascii_alphabetic() && rest.ends_with(':');
    if rest.is_empty() || drive {
        bail!("workdir {workdir:?} is a root directory; give a directory of its own, e.g. /nvme/expmgr");
    }
    Ok(())
}

/// Variables go into the host's environment by name: a shell name, a value of one line
fn validate_env(env: &BTreeMap<String, String>) -> Result<()> {
    for (k, v) in env {
        let name = !k.is_empty() && !k.starts_with(|c: char| c.is_ascii_digit()) && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !name || v.chars().any(char::is_control) {
            bail!("build env {k}={v:?}: give NAME=value, the name of letters, digits and '_', the value on one line");
        }
    }
    Ok(())
}

fn validate_gpus(gpus: Option<i64>) -> Result<()> {
    match gpus {
        Some(n) if n < 1 => bail!("gpus {n}: give at least 1, or leave it out if unknown"),
        _ => Ok(()),
    }
}

/// A change of a host: what it names changes, the rest stays (`host set`, `PATCH /hosts/{alias}`)
#[derive(Debug, Default, Deserialize)]
pub struct HostChange {
    pub workdir: Option<String>,
    /// Omitted: keep; null: clear; a number: set
    #[serde(default, deserialize_with = "present")]
    pub gpus: Option<Option<i64>>,
    /// Replaces the whole set
    pub build_env: Option<BTreeMap<String, String>>,
    pub slots: Option<i64>,
    pub enabled: Option<bool>,
    /// A colab host's session
    pub colab_session: Option<String>,
    /// ... and its GPU. Omitted: keep; null: clear (Colab's default runtime)
    #[serde(default, deserialize_with = "present")]
    pub colab_gpu: Option<Option<String>>,
    /// Makes an ssh host one of this plugin
    pub provider: Option<String>,
    /// Merged into the host's values; null or "" removes one
    #[serde(default)]
    pub provider_fields: BTreeMap<String, Option<String>>,
    /// The cost keys (`Costs`) and data keys (`DataAccess`) it names
    #[serde(flatten)]
    pub costs: Map<String, Value>,
}

/// A key that is present, also as null, is Some (serde's `default` makes an omitted one None)
fn present<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
    Option::<T>::deserialize(d).map(Some)
}

/// A host runs at least one training at a time; one that should run none is disabled
pub fn validate_slots(alias: &str, slots: Option<i64>) -> Result<()> {
    match slots {
        Some(n) if n < 1 => bail!("slots {n}: give at least 1, or disable the host with `expmgr host set {alias} --disable`"),
        _ => Ok(()),
    }
}

const COLUMNS: &str = "alias, workdir, gpus, cuda_arch, last_seen, last_status, build_env, bwlimit_kbps, idle_shutdown_min, \
                       idle_poll_hours, shutdown_cmd, slots, enabled, kind, colab_session, colab_gpu, stream_cache, provider, \
                       provider_fields";

fn host_from_row(r: &rusqlite::Row) -> rusqlite::Result<Host> {
    let status: Option<String> = r.get(5)?;
    Ok(Host {
        alias: r.get(0)?,
        workdir: r.get(1)?,
        gpus: r.get(2)?,
        cuda_arch: r.get(3)?,
        last_seen: r.get(4)?,
        last_status: status.and_then(|s| serde_json::from_str(&s).ok()),
        build_env: r.get::<_, Option<String>>(6)?.and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default(),
        costs: Costs {
            bwlimit_kbps: r.get(7)?,
            idle_shutdown_min: r.get(8)?,
            idle_poll_hours: r.get(9)?,
            shutdown_cmd: r.get::<_, Option<String>>(10)?.and_then(|s| serde_json::from_str(&s).ok()),
        },
        slots: r.get(11)?,
        enabled: r.get(12)?,
        kind: match r.get::<_, String>(13)?.as_str() {
            "colab" => Kind::Colab,
            "plugin" => Kind::Plugin,
            _ => Kind::Ssh,
        },
        colab_session: r.get(14)?,
        colab_gpu: r.get(15)?,
        data: DataAccess { stream_cache: r.get(16)? },
        provider: r.get(17)?,
        provider_fields: r.get::<_, Option<String>>(18)?.and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default(),
    })
}

impl Db {
    pub fn hosts(&self) -> Result<Vec<Host>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {COLUMNS} FROM hosts ORDER BY alias"))?;
        Ok(stmt.query_map([], host_from_row)?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn host(&self, alias: &str) -> Result<Option<Host>> {
        let sql = format!("SELECT {COLUMNS} FROM hosts WHERE alias = ?");
        Ok(self.conn.query_row(&sql, [alias], host_from_row).optional()?)
    }

    pub fn add_host(&self, alias: &str, workdir: &str, gpus: Option<i64>, build_env: &BTreeMap<String, String>) -> Result<()> {
        validate_alias(alias)?;
        validate_workdir(workdir)?;
        validate_gpus(gpus)?;
        validate_env(build_env)?;
        let n = self.conn.execute(
            "INSERT INTO hosts (alias, workdir, gpus, build_env) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            params![alias, workdir, gpus, serde_json::to_string(build_env)?],
        )?;
        if n == 0 {
            bail!("host {alias} exists; change it with `expmgr host set {alias}`, or remove it with `expmgr host rm`");
        }
        Ok(())
    }

    /// Make a host a colab host of `session` (and `gpu`), or keep it an ssh host
    pub fn set_kind(&self, alias: &str, kind: Kind, session: Option<&str>, gpu: Option<&str>) -> Result<()> {
        validate_colab(kind, session, gpu)?;
        let taken = self.hosts()?.into_iter().find(|h| h.alias != alias && session.is_some() && h.colab_session.as_deref() == session);
        if let Some(h) = taken {
            bail!("the colab session {} is host {}'s: a stop of one would end the other's trainings; give another name", session.unwrap_or_default(), h.alias);
        }
        self.conn.execute("UPDATE hosts SET kind = ?2, colab_session = ?3, colab_gpu = ?4 WHERE alias = ?1", params![alias, kind.as_str(), session, gpu])?;
        Ok(())
    }

    /// Make a host one of a plugin, with its values for the plugin's fields (checked by the caller)
    pub fn set_provider(&self, alias: &str, provider: &str, fields: &Fields) -> Result<()> {
        let taken = self.hosts()?.into_iter().find(|h| h.alias != alias && h.provider.as_deref() == Some(provider) && &h.provider_fields == fields);
        if let Some(h) = taken {
            bail!("host {} is the same machine of {provider}: a stop of one would end the other's trainings", h.alias);
        }
        self.conn.execute(
            "UPDATE hosts SET kind = ?2, provider = ?3, provider_fields = ?4 WHERE alias = ?1",
            params![alias, Kind::Plugin.as_str(), provider, serde_json::to_string(fields)?],
        )?;
        Ok(())
    }

    /// Change the fields `change` names only; false if there is no such host
    pub fn update_host(&self, alias: &str, change: &HostChange) -> Result<bool> {
        if let Some(w) = &change.workdir {
            validate_workdir(w)?;
        }
        validate_gpus(change.gpus.flatten())?;
        change.build_env.as_ref().map(validate_env).transpose()?;
        validate_slots(alias, change.slots)?;
        let env = change.build_env.as_ref().map(serde_json::to_string).transpose()?;
        if change.colab_session.is_some() || change.colab_gpu.is_some() {
            let Some(h) = self.host(alias)? else { return Ok(false) };
            let session = change.colab_session.as_deref().or(h.colab_session.as_deref());
            let gpu = change.colab_gpu.as_ref().unwrap_or(&h.colab_gpu);
            self.set_kind(alias, h.kind, session, gpu.as_deref())?;
        }
        let sql = "UPDATE hosts SET workdir = COALESCE(?2, workdir), gpus = IIF(?3, ?4, gpus), build_env = COALESCE(?5, build_env), \
                   slots = COALESCE(?6, slots), enabled = COALESCE(?7, enabled) WHERE alias = ?1";
        let (gpus_given, gpus) = (change.gpus.is_some(), change.gpus.flatten());
        Ok(self.conn.execute(sql, params![alias, change.workdir, gpus_given, gpus, env, change.slots, change.enabled])? > 0)
    }

    /// Change the cost and data keys `patch` names (null: back to the default), keep the others
    pub fn patch_host_costs(&self, alias: &str, patch: &Map<String, Value>) -> Result<()> {
        let host = self.host(alias)?.with_context(|| format!("no host named {alias}; add it with `expmgr host add {alias}`"))?;
        let costs: Costs = merged(&host.costs, patch).context("the host's cost keys")?;
        costs.validate()?;
        let data: DataAccess = merged(&host.data, patch).context("the host's data keys")?;
        data.validate()?;
        let cmd = costs.shutdown_cmd.as_ref().map(serde_json::to_string).transpose()?;
        self.conn.execute(
            "UPDATE hosts SET bwlimit_kbps = ?2, idle_shutdown_min = ?3, idle_poll_hours = ?4, shutdown_cmd = ?5, stream_cache = ?6 \
             WHERE alias = ?1",
            params![alias, costs.bwlimit_kbps, costs.idle_shutdown_min, costs.idle_poll_hours, cmd, data.stream_cache],
        )?;
        Ok(())
    }

    pub fn delete_host(&self, alias: &str) -> Result<bool> {
        Ok(self.conn.execute("DELETE FROM hosts WHERE alias = ?", [alias])? > 0)
    }

    /// Record a check: a reached host updates everything, a failed one only its status (it keeps `last_seen`)
    pub fn host_checked(&self, alias: &str, result: &Result<Value>) -> Result<()> {
        match result {
            Ok(status) => self.conn.execute(
                "UPDATE hosts SET last_status = ?2, cuda_arch = ?3, last_seen = ?4 WHERE alias = ?1",
                params![alias, status.to_string(), status["cuda_arch"].as_str(), now()],
            )?,
            Err(e) => self.conn.execute(
                "UPDATE hosts SET last_status = ?2 WHERE alias = ?1",
                params![alias, json!({"error": format!("{e:#}"), "at": now()}).to_string()],
            )?,
        };
        Ok(())
    }
}

/// `current` with the keys of `patch` that it has replaced
fn merged<T: Serialize + serde::de::DeserializeOwned>(current: &T, patch: &Map<String, Value>) -> Result<T> {
    let Value::Object(mut merged) = serde_json::to_value(current)? else { bail!("not a struct") };
    for (k, v) in patch {
        if let Some(slot) = merged.get_mut(k) {
            *slot = v.clone();
        }
    }
    Ok(serde_json::from_value(Value::Object(merged))?)
}

/// How long a check may take (the first connection of a proxied host, e.g. Colab's, is slow)
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// One shell script for every probe, so that a check costs one round trip. Non-interactive ssh shells often lack
/// the user's PATH additions, hence the usual places of uv and nvcc. Each section starts with `@@ <name>`; a missing
/// tool leaves its section empty. The disk is that of the workdir or, before it exists, of its nearest parent
const PROBE: &str = r#"PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin"
s() { printf '@@ %s\n' "$1"; }
s gpus; nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null
s nvcc; nvcc --version 2>/dev/null
s git; git --version 2>/dev/null
s uv; uv --version 2>/dev/null
s python3; python3 --version 2>/dev/null
s rsync; rsync --version 2>/dev/null | head -n 1
d="$1"; while [ ! -d "$d" ]; do d=$(dirname "$d"); done
s disk; df -Pk "$d" | tail -n 1
"#;

/// Probe a host over `transport`: what `parse_probe` makes of its answer
pub async fn probe(transport: &Transport, workdir: &str) -> Result<Value> {
    let argv: Vec<String> = ["sh", "-c", PROBE, "probe", workdir].map(String::from).to_vec();
    let out = transport.run(&argv, PROBE_TIMEOUT).await?.check("the host check")?;
    Ok(parse_probe(&out.stdout))
}

/// The first version-like word after a tool's own marker words, e.g. ["git", "version"] in "git version 2.43.0", or
/// ["release"] in nvcc's "Cuda compilation tools, release 12.4, V12.4.131"; None without the marker. The marker
/// keeps other numbers out (a date, openrsync's "protocol version 29")
fn version(text: &str, marker: &[&str]) -> Option<String> {
    let words: Vec<&str> = text.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).collect();
    let at = words.windows(marker.len()).position(|w| w == marker)?;
    // The numeric head of a word: "v3.4.1" (rsync built from git) is 3.4.1, Git for Windows' "2.47.1.windows.1" 2.47.1
    let head = |w: &&str| {
        let w = w.strip_prefix('v').unwrap_or(w);
        let end = w.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(w.len());
        let head = w[..end].trim_end_matches('.');
        (head.starts_with(|c: char| c.is_ascii_digit()) && head.contains('.')).then(|| head.to_string())
    };
    words[at + marker.len()..].iter().find_map(head)
}

/// The probe's output as the host's status: GPUs (name, compute capability, memory, utilization in %), the driver, `cuda_arch`
/// for the build of the extension, the tool versions (null: missing) and the free disk of the workdir
pub fn parse_probe(stdout: &str) -> Value {
    let mut sections = std::collections::HashMap::new();
    for part in stdout.split("@@ ").skip(1) {
        let (name, body) = part.split_once('\n').unwrap_or((part, ""));
        sections.insert(name.trim(), body.trim());
    }
    let section = |name: &str| sections.get(name).copied().unwrap_or("");
    // name, compute capability, driver, memory and (from 5-P4 on) utilization; "[N/A]" where a GPU reports none
    let rows: Vec<Vec<&str>> = section("gpus").lines().map(|l| l.split(',').map(str::trim).collect()).filter(|f: &Vec<&str>| f.len() >= 4).collect();
    let gpus: Vec<Value> = rows
        .iter()
        .map(|f| {
            let util = f.get(4).and_then(|u| u.parse::<i64>().ok());
            json!({"name": f[0], "compute_cap": f[1], "memory_mib": f[3].parse::<i64>().ok(), "utilization": util})
        })
        .collect();
    let mut archs: Vec<&str> = rows.iter().map(|f| f[1]).collect();
    archs.sort();
    archs.dedup();
    let free_kib = section("disk").split_whitespace().nth(3).and_then(|v| v.parse::<f64>().ok());
    json!({
        "gpus": gpus,
        "driver": rows.first().map(|f| f[2]),
        "cuda_arch": if archs.is_empty() { None } else { Some(archs.join(";")) },
        "nvcc": version(section("nvcc"), &["release"]),
        "git": version(section("git"), &["git", "version"]),
        "uv": version(section("uv"), &["uv"]),
        "python3": version(section("python3"), &["Python"]),
        "rsync": version(section("rsync"), &["rsync", "version"]),
        "disk_free_gb": free_kib.map(|k| (k / 1024.0 / 1024.0 * 10.0).round() / 10.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU_VM: &str = "@@ gpus\nNVIDIA H100 80GB HBM3, 9.0, 550.54.15, 81559, 97\nNVIDIA H100 80GB HBM3, 9.0, 550.54.15, 81559, [N/A]\n\
        @@ nvcc\nnvcc: NVIDIA (R) Cuda compiler driver\nCopyright (c) 2005-2024 NVIDIA Corporation\n\
        Built on Thu_Mar_28_02:18:24_PDT_2024\nCuda compilation tools, release 12.4, V12.4.131\nBuild cuda_12.4.r12.4/compiler.34097967_0\n\
        @@ git\ngit version 2.34.1\n@@ uv\nuv 0.5.11\n@@ python3\nPython 3.10.12\n\
        @@ rsync\nrsync  version 3.2.7  protocol version 31\n@@ disk\n/dev/nvme0n1p1 1967163056 104857600 1862305456 6% /\n";
    const NO_GPU: &str = "@@ gpus\n@@ nvcc\n@@ git\ngit version 2.39.5 (Apple Git-154)\n@@ uv\nuv 0.9.2 (Homebrew 2025-10-10)\n\
        @@ python3\nPython 3.14.0\n@@ rsync\nopenrsync: protocol version 29\n@@ disk\n/dev/disk3s5 482797652 397411484 40894268 91% /System/Volumes/Data\n";
    const COLAB_T4: &str = "@@ gpus\nTesla T4, 7.5, 535.104.05, 15360\n@@ nvcc\nCuda compilation tools, release 12.2, V12.2.140\n\
        @@ git\ngit version 2.34.1\n@@ uv\n@@ python3\nPython 3.11.13\n@@ rsync\nrsync  version 3.2.3  protocol version 31\n\
        @@ disk\noverlay 235007500 40243712 194747404 18% /\n";

    #[test]
    fn probe_output_of_a_gpu_vm_a_mac_and_colab() {
        let without_gpus = |mut v: Value| {
            v.as_object_mut().unwrap().remove("gpus");
            v
        };
        let vm = parse_probe(GPU_VM);
        assert_eq!(vm["gpus"].as_array().unwrap().len(), 2);
        let h100 = |util| json!({"name": "NVIDIA H100 80GB HBM3", "compute_cap": "9.0", "memory_mib": 81559, "utilization": util});
        assert_eq!(vm["gpus"], json!([h100(json!(97)), h100(Value::Null)]), "utilization, or none where nvidia-smi has none");
        let expected = json!({"driver": "550.54.15", "cuda_arch": "9.0", "nvcc": "12.4", "git": "2.34.1", "uv": "0.5.11",
                              "python3": "3.10.12", "rsync": "3.2.7", "disk_free_gb": 1776.0});
        assert_eq!(without_gpus(vm), expected);

        // A Mac: no nvidia-smi, no nvcc; openrsync names no version of its own
        let mac = parse_probe(NO_GPU);
        assert_eq!(mac["gpus"], json!([]));
        let expected = json!({"driver": null, "cuda_arch": null, "nvcc": null, "git": "2.39.5", "uv": "0.9.2",
                              "python3": "3.14.0", "rsync": null, "disk_free_gb": 39.0});
        assert_eq!(without_gpus(mac), expected);

        let colab = parse_probe(COLAB_T4);
        // The answer of a probe before the utilization column
        assert_eq!(colab["gpus"], json!([{"name": "Tesla T4", "compute_cap": "7.5", "memory_mib": 15360, "utilization": null}]));
        let expected = json!({"driver": "535.104.05", "cuda_arch": "7.5", "nvcc": "12.2", "git": "2.34.1", "uv": null,
                              "python3": "3.11.13", "rsync": "3.2.3", "disk_free_gb": 185.7});
        assert_eq!(without_gpus(colab), expected);
        assert_eq!(parse_probe("")["gpus"], json!([]));

        // CRLF line endings (a Windows-side relay) parse the same
        assert_eq!(parse_probe(&GPU_VM.replace('\n', "\r\n")), parse_probe(GPU_VM));
    }

    /// A date or another number before the version does not pass for it
    #[test]
    fn versions_come_after_each_tools_marker() {
        let probe = "@@ nvcc\r\nBuilt on 2024.03.28\r\nCuda compilation tools, release 12.4, V12.4.131\r\n\
            @@ git\r\nwarning: 2024.06.01\tconfig is deprecated\r\ngit version 2.45.0.windows.1\r\n\
            @@ uv\nuv 0.9.2 (Homebrew 2025.10.10)\n@@ python3\nPython 3.12.1\n\
            @@ rsync\nrsync  version v3.4.1  protocol version 32\n";
        let v = parse_probe(probe);
        let got = ["nvcc", "git", "uv", "python3", "rsync"].map(|k| v[k].clone());
        assert_eq!(got, [json!("12.4"), json!("2.45.0"), json!("0.9.2"), json!("3.12.1"), json!("3.4.1")]);
    }

    /// The script runs in a real shell (here: this machine, through `Local`) and its output parses
    #[tokio::test]
    async fn probe_runs_in_one_shell_round_trip() {
        let root = tempfile::tempdir().unwrap();
        let local = Transport::Local { root: root.path().to_path_buf() };
        let workdir = root.path().join("not/yet/there");
        let status = probe(&local, workdir.to_str().unwrap()).await.unwrap();
        assert!(status["git"].is_string(), "{status}");
        assert!(status["disk_free_gb"].as_f64().unwrap() > 0.0, "{status}");
        assert!(!workdir.exists(), "a check changes nothing on the host");
    }

    #[test]
    fn hosts_roundtrip_and_patch_merges() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("db.sqlite")).unwrap();
        db.add_host("gpu1", "/nvme/expmgr", Some(4), &BTreeMap::new()).unwrap();
        assert!(db.add_host("gpu1", "/other", None, &BTreeMap::new()).unwrap_err().to_string().contains("exists"));
        let refused = [("-oProxyCommand=x", "/w"), ("a b", "/w"), ("local", "/w"), ("gpu2", "rel"), ("gpu2", "/a\nb"), ("gpu2", "/my work"), ("gpu2", "/w/$HOME"), ("gpu2", "/w/ä")];
        let refused = refused.into_iter().chain([("gpu2", "/"), ("gpu2", "//"), ("gpu2", "/c:/"), ("gpu2", "/C:")]);
        for (alias, workdir) in refused {
            assert!(db.add_host(alias, workdir, None, &BTreeMap::new()).is_err(), "{alias} {workdir}");
        }
        assert!(db.add_host("gpu2", "/w", Some(0), &BTreeMap::new()).unwrap_err().to_string().contains("at least 1"));
        let gpus = |n| HostChange { gpus: Some(n), ..Default::default() };
        assert!(db.update_host("gpu1", &gpus(Some(-1))).is_err());
        assert!(db.update_host("gpu1", &HostChange { workdir: Some("/w\0".into()), ..Default::default() }).is_err());
        assert!(db.update_host("gpu1", &HostChange { slots: Some(0), ..Default::default() }).unwrap_err().to_string().contains("--disable"));
        assert!(db.update_host("gpu1", &gpus(None)).unwrap());
        assert_eq!(db.host("gpu1").unwrap().unwrap().gpus, None);
        assert!(db.update_host("gpu1", &gpus(Some(2))).unwrap());
        assert!(db.update_host("gpu1", &HostChange { slots: Some(3), enabled: Some(false), ..Default::default() }).unwrap());
        assert!(db.update_host("gpu1", &HostChange::default()).unwrap());
        assert!(!db.update_host("nope", &gpus(Some(2))).unwrap());
        db.host_checked("gpu1", &Ok(parse_probe(COLAB_T4))).unwrap();
        db.host_checked("gpu1", &Err(anyhow::anyhow!("unreachable"))).unwrap();
        let h = db.host("gpu1").unwrap().unwrap();
        assert_eq!((h.workdir.as_str(), h.gpus, h.cuda_arch.as_deref()), ("/nvme/expmgr", Some(2), Some("7.5")));
        assert_eq!((h.slots, h.enabled), (3, false), "a change of other fields keeps them");
        assert!(h.last_seen.is_some() && h.last_status.unwrap()["error"] == "unreachable");
        let patch = |v: Value| db.patch_host_costs("gpu1", v.as_object().unwrap());
        patch(json!({"bwlimit_kbps": 500, "idle_shutdown_min": 30})).unwrap();
        patch(json!({"idle_shutdown_min": null, "shutdown_cmd": ["colab", "stop"], "gpus": 9})).unwrap();
        for bad in [json!({"bwlimit_kbps": 0}), json!({"idle_poll_hours": -1.0}), json!({"shutdown_cmd": []})] {
            assert!(patch(bad.clone()).is_err(), "{bad}");
        }
        let h = db.host("gpu1").unwrap().unwrap();
        let expected = Costs { bwlimit_kbps: Some(500), shutdown_cmd: Some(vec!["colab".into(), "stop".into()]), ..Default::default() };
        assert_eq!((h.costs, h.gpus), (expected, Some(2)), "merged; only cost keys");
        assert!(db.delete_host("gpu1").unwrap() && db.hosts().unwrap().is_empty());
    }

    /// A colab host names its session; the data keys merge like the cost keys
    #[test]
    fn colab_hosts_and_data_access() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("db.sqlite")).unwrap();
        db.add_host("c", "/content/expmgr", None, &BTreeMap::new()).unwrap();
        assert!(db.set_kind("c", Kind::Colab, None, None).unwrap_err().to_string().contains("--session"));
        assert!(db.set_kind("c", Kind::Ssh, Some("s"), None).is_err(), "a session only for colab");
        assert!(db.set_kind("c", Kind::Colab, Some("-x"), None).is_err());
        db.set_kind("c", Kind::Colab, Some("pf-train"), Some("T4")).unwrap();
        db.update_host("c", &HostChange { colab_gpu: Some(Some("A100".into())), ..Default::default() }).unwrap();
        let patch = |v: Value| db.patch_host_costs("c", v.as_object().unwrap());
        patch(json!({"stream_cache": "/content/cache"})).unwrap();
        patch(json!({"bwlimit_kbps": 9})).unwrap();
        for bad in [json!({"stream_cache": "rel"}), json!({"stream_cache": "/a b"})] {
            assert!(patch(bad.clone()).is_err(), "{bad}");
        }
        let h = db.host("c").unwrap().unwrap();
        assert_eq!((h.kind, h.colab_session.as_deref(), h.colab_gpu.as_deref()), (Kind::Colab, Some("pf-train"), Some("A100")));
        assert_eq!((h.costs.bwlimit_kbps, h.data.stream_cache.as_deref()), (Some(9), Some("/content/cache")), "merged");
        patch(json!({"stream_cache": null})).unwrap();
        assert_eq!(db.host("c").unwrap().unwrap().data.stream_cache, None, "null clears it");
        assert_eq!(serde_json::to_value(&h).unwrap()["kind"], "colab");
    }
}
