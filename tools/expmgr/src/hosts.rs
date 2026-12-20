//! Hosts: machines reached over a transport (ssh.rs) by their ~/.ssh/config alias, and `check`, which probes what
//! a host offers (GPUs, CUDA, tools, disk) in one round trip.

use std::time::Duration;

use anyhow::{Result, bail};
use rusqlite::{OptionalExtension, params};
use serde::Serialize;
use serde_json::{Value, json};

use crate::db::{Db, now};
use crate::ssh::Transport;

#[derive(Debug, Serialize)]
pub struct Host {
    pub alias: String,
    /// Absolute path on the host under which expmgr keeps its files
    pub workdir: String,
    /// How many GPUs a training there uses (as given; None: not set)
    pub gpus: Option<i64>,
    /// The GPUs' compute capabilities found by the last check, as `TORCH_CUDA_ARCH_LIST` ("7.5", "8.0;9.0")
    pub cuda_arch: Option<String>,
    /// The last successful check
    pub last_seen: Option<f64>,
    /// What the last check found (see `parse_probe`), or `{"error": ...}`
    pub last_status: Option<Value>,
}

/// An alias goes to ssh as its destination: a leading '-' would be read as an option
pub fn validate_alias(alias: &str) -> Result<()> {
    let ok = alias.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    if alias.is_empty() || alias.starts_with('-') || !ok {
        bail!("host alias {alias:?}: use the name of a Host entry in ~/.ssh/config (letters, digits, '.', '_', '-')");
    }
    Ok(())
}

pub fn validate_workdir(workdir: &str) -> Result<()> {
    if !workdir.starts_with('/') {
        bail!("workdir {workdir:?} must be an absolute path on the host, e.g. /nvme/expmgr");
    }
    Ok(())
}

const COLUMNS: &str = "alias, workdir, gpus, cuda_arch, last_seen, last_status";

fn host_from_row(r: &rusqlite::Row) -> rusqlite::Result<Host> {
    let status: Option<String> = r.get(5)?;
    Ok(Host {
        alias: r.get(0)?,
        workdir: r.get(1)?,
        gpus: r.get(2)?,
        cuda_arch: r.get(3)?,
        last_seen: r.get(4)?,
        last_status: status.and_then(|s| serde_json::from_str(&s).ok()),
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

    pub fn add_host(&self, alias: &str, workdir: &str, gpus: Option<i64>) -> Result<()> {
        validate_alias(alias)?;
        validate_workdir(workdir)?;
        let n = self.conn.execute(
            "INSERT INTO hosts (alias, workdir, gpus) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
            params![alias, workdir, gpus],
        )?;
        if n == 0 {
            bail!("host {alias} exists; change it with PATCH /api/hosts/{alias}, or `expmgr host rm {alias}` first");
        }
        Ok(())
    }

    /// Change the given fields only; false if there is no such host
    pub fn update_host(&self, alias: &str, workdir: Option<&str>, gpus: Option<i64>) -> Result<bool> {
        if let Some(w) = workdir {
            validate_workdir(w)?;
        }
        let sql = "UPDATE hosts SET workdir = COALESCE(?2, workdir), gpus = COALESCE(?3, gpus) WHERE alias = ?1";
        Ok(self.conn.execute(sql, params![alias, workdir, gpus])? > 0)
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

/// How long a check may take (the first connection of a proxied host, e.g. Colab's, is slow)
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// One shell script for every probe, so that a check costs one round trip. Non-interactive ssh shells often lack
/// the user's PATH additions, hence the usual places of uv and nvcc. Each section starts with `@@ <name>`; a missing
/// tool leaves its section empty. The disk is that of the workdir or, before it exists, of its nearest parent
const PROBE: &str = r#"PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin"
s() { printf '@@ %s\n' "$1"; }
s gpus; nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader,nounits 2>/dev/null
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

/// The first word that looks like a version ("git version 2.43.0" → 2.43.0, "release 12.4," → 12.4)
fn version(text: &str) -> Option<String> {
    text.split([' ', ',', '\n'])
        .find(|w| {
            let numeric = w.chars().all(|c| c.is_ascii_digit() || c == '.');
            numeric && w.starts_with(|c: char| c.is_ascii_digit()) && w.contains('.')
        })
        .map(String::from)
}

/// The probe's output as the host's status: GPUs (name, compute capability, memory), the driver, `cuda_arch` for
/// `TORCH_CUDA_ARCH_LIST`, the tool versions (null: missing) and the free disk of the workdir
pub fn parse_probe(stdout: &str) -> Value {
    let mut sections = std::collections::HashMap::new();
    for part in stdout.split("@@ ").skip(1) {
        let (name, body) = part.split_once('\n').unwrap_or((part, ""));
        sections.insert(name.trim(), body.trim());
    }
    let section = |name: &str| sections.get(name).copied().unwrap_or("");
    let rows: Vec<Vec<&str>> = section("gpus").lines().map(|l| l.split(',').map(str::trim).collect()).collect();
    let gpus: Vec<Value> = rows
        .iter()
        .filter(|f| f.len() == 4)
        .map(|f| json!({"name": f[0], "compute_cap": f[1], "memory_mib": f[3].parse::<i64>().ok()}))
        .collect();
    let mut archs: Vec<&str> = rows.iter().filter(|f| f.len() == 4).map(|f| f[1]).collect();
    archs.sort();
    archs.dedup();
    let free_kib = section("disk").split_whitespace().nth(3).and_then(|v| v.parse::<f64>().ok());
    json!({
        "gpus": gpus,
        "driver": rows.iter().find(|f| f.len() == 4).map(|f| f[2]),
        "cuda_arch": if archs.is_empty() { None } else { Some(archs.join(";")) },
        "nvcc": version(section("nvcc")),
        "git": version(section("git")),
        "uv": version(section("uv")),
        "python3": version(section("python3")),
        "rsync": version(section("rsync")),
        "disk_free_gb": free_kib.map(|k| (k / 1024.0 / 1024.0 * 10.0).round() / 10.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU_VM: &str = "@@ gpus\nNVIDIA H100 80GB HBM3, 9.0, 550.54.15, 81559\nNVIDIA H100 80GB HBM3, 9.0, 550.54.15, 81559\n\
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
        assert_eq!(vm["gpus"][0], json!({"name": "NVIDIA H100 80GB HBM3", "compute_cap": "9.0", "memory_mib": 81559}));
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
        assert_eq!(colab["gpus"], json!([{"name": "Tesla T4", "compute_cap": "7.5", "memory_mib": 15360}]));
        let expected = json!({"driver": "535.104.05", "cuda_arch": "7.5", "nvcc": "12.2", "git": "2.34.1", "uv": null,
                              "python3": "3.11.13", "rsync": "3.2.3", "disk_free_gb": 185.7});
        assert_eq!(without_gpus(colab), expected);
        assert_eq!(parse_probe("")["gpus"], json!([]));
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
        db.add_host("gpu1", "/nvme/expmgr", Some(4)).unwrap();
        assert!(db.add_host("gpu1", "/other", None).unwrap_err().to_string().contains("exists"));
        for (alias, workdir) in [("-oProxyCommand=x", "/w"), ("a b", "/w"), ("gpu2", "relative")] {
            assert!(db.add_host(alias, workdir, None).is_err(), "{alias} {workdir}");
        }
        assert!(db.update_host("gpu1", None, Some(2)).unwrap());
        assert!(!db.update_host("nope", None, Some(2)).unwrap());
        db.host_checked("gpu1", &Ok(parse_probe(COLAB_T4))).unwrap();
        db.host_checked("gpu1", &Err(anyhow::anyhow!("unreachable"))).unwrap();
        let h = db.host("gpu1").unwrap().unwrap();
        assert_eq!((h.workdir.as_str(), h.gpus, h.cuda_arch.as_deref()), ("/nvme/expmgr", Some(2), Some("7.5")));
        assert!(h.last_seen.is_some() && h.last_status.unwrap()["error"] == "unreachable");
        assert!(db.delete_host("gpu1").unwrap() && db.hosts().unwrap().is_empty());
    }
}
