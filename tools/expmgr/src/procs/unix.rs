//! Processes on Unix (macOS, Linux): signals with kill(2), process groups, `ps`, statvfs.

use std::os::unix::fs::MetadataExt;
use std::path::Path;

use super::{TrainingProcess, is_training};

/// Whether a process exists (and is not a zombie)
pub fn alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 only checks for existence/permission
    if unsafe { libc::kill(pid as libc::pid_t, 0) } != 0 {
        return false;
    }
    // A zombie (exited, not yet reaped) still "exists"
    !zombie(pid)
}

/// Whether a process that `kill(pid, 0)` found has exited but is not reaped yet (asked from the kernel, no `ps`).
/// macOS answers no process info for a zombie: ESRCH for a pid that signals still reach
#[cfg(target_os = "macos")]
fn zombie(pid: i64) -> bool {
    let mut info: libc::proc_bsdshortinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdshortinfo>() as libc::c_int;
    // SAFETY: the buffer is a proc_bsdshortinfo of the size given
    let n = unsafe { libc::proc_pidinfo(pid as libc::c_int, libc::PROC_PIDT_SHORTBSDINFO, 0, (&raw mut info).cast(), size) };
    if n == size {
        return info.pbsi_status == libc::SZOMB;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(not(target_os = "macos"))]
fn zombie(pid: i64) -> bool {
    // /proc/<pid>/stat: "pid (command) S ...", the state after the last ')' (the command may contain one)
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|s| s.rsplit_once(')').and_then(|(_, rest)| rest.trim_start().chars().next()))
        == Some('Z')
}

/// When the machine booted (seconds since the epoch; macOS `kern.boottime`, Linux `btime` of /proc/stat)
pub fn boot_time() -> Option<f64> {
    if let Ok(stat) = std::fs::read_to_string("/proc/stat") {
        return stat.lines().find_map(|l| l.strip_prefix("btime ")).and_then(|v| v.trim().parse().ok());
    }
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "kern.boottime"]).output().ok()?;
    parse_boottime(&String::from_utf8_lossy(&out.stdout))
}

/// `{ sec = 1796000000, usec = 123 } Sun Dec  6 ...` -> seconds
fn parse_boottime(text: &str) -> Option<f64> {
    let sec: f64 = text.split("sec =").nth(1)?.split(',').next()?.trim().parse().ok()?;
    let usec: f64 = text.split("usec =").nth(1).and_then(|r| r.split('}').next()).and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
    Some(sec + usec / 1e6)
}

/// Whether the process with this pid was started by `t`: always assumed here (the pid a waiter holds is not reused
/// while it waits; see the Windows side for why it is checked there)
pub fn started_by(_pid: i64, _t: f64) -> bool {
    true
}

/// Send a signal to the process group led by `pid` (training processes are started with setsid)
pub fn signal_group(pid: i64, signal: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: plain kill(2) on a negative pid (process group)
    unsafe { libc::kill(-(pid as libc::pid_t), signal) == 0 }
}

/// The process group of a process (the pid itself if unknown)
pub fn pgid_of(pid: i64) -> i64 {
    // SAFETY: getpgid(2) on any pid
    let g = unsafe { libc::getpgid(pid as libc::pid_t) };
    if g > 0 { g as i64 } else { pid }
}

/// Signal the process group of `pid` (training processes run in their own session, the group includes the DataLoader
/// workers); falls back to the process itself
pub fn signal_tree(pid: i64, signal: i32) -> bool {
    let pgid = pgid_of(pid);
    let own_group = pgid_of(std::process::id() as i64);
    if pgid > 1 && pgid != own_group && signal_group(pgid, signal) {
        return true;
    }
    // SAFETY: plain kill(2)
    unsafe { libc::kill(pid as libc::pid_t, signal) == 0 }
}

/// All training processes on the machine (see `is_training`)
pub fn training_processes(manifest: &crate::manifest::Manifest) -> Vec<TrainingProcess> {
    let Ok(out) = std::process::Command::new("ps").args(["-axo", "pid=,pgid=,command="]).output() else {
        return vec![];
    };
    parse_processes(&String::from_utf8_lossy(&out.stdout), manifest)
}

pub fn parse_processes(ps: &str, manifest: &crate::manifest::Manifest) -> Vec<TrainingProcess> {
    ps.lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let pid = parts.next()?.parse().ok()?;
            let pgid = parts.next()?.parse().ok()?;
            let command: String = parts.collect::<Vec<_>>().join(" ");
            is_training(&command, manifest).then(|| TrainingProcess { pid, pgid, command, kind: "training".into() })
        })
        .collect()
}

pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(path.to_string_lossy().as_bytes()).ok()?;
    // SAFETY: statvfs fills the struct for a valid NUL terminated path
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut s) == 0 { Some(s.f_bavail as u64 * s.f_frsize as u64) } else { None }
    }
}

/// What identifies a filesystem: its device id
pub type FsId = u64;

/// The filesystem a path lies on, to count disk needs per filesystem
pub fn filesystem_id(path: &Path) -> Option<FsId> {
    Some(std::fs::metadata(path).ok()?.dev())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exited_unreaped_child_is_not_alive() {
        assert!(alive(std::process::id() as i64));
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i64;
        // Not waited for: a zombie once it exits
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while alive(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!alive(pid) && zombie(pid));
        child.wait().unwrap();
        assert!(!alive(pid));
    }

    #[test]
    fn boot_time_is_parsed() {
        assert_eq!(parse_boottime("{ sec = 1796000000, usec = 500000 } Sun Dec  6 08:00:00 2026"), Some(1796000000.5));
        assert_eq!(parse_boottime("garbage"), None);
    }

    #[test]
    fn trainings_are_found_by_pattern() {
        let ps = "  717 57893 /opt/homebrew/Python.app/Contents/MacOS/Python -P -m point_frustums fit --config configs/point_frustums.yaml --config training_logs/configs-comparison/cmp-max-muon.yaml
 31504 31501 zsh training_logs/configs-comparison/run_next.sh
 31506 31504 caffeinate -i -s zsh training_logs/configs-comparison/run_next.sh
 4242 4242 /x/python -P -m point_frustums fit --config a.yaml --print_config
 5000 5000 /x/python -m expmgr.launch fit --config /e/experiment.yaml
 6000 6000 vim training_logs/configs-comparison/cmp-max.yaml";
        let mut manifest = crate::manifest::Manifest::default();
        manifest.external.patterns = vec!["point_frustums fit".into()];
        let p = parse_processes(ps, &manifest);
        let pids: Vec<i64> = p.iter().map(|x| x.pid).collect();
        assert_eq!(pids, [717, 5000], "trainings of the patterns and of the launcher; no config resolution, no editor, no shell");
    }

    #[tokio::test]
    async fn run_reports_failure() {
        let out = crate::procs::run("sh", &["-c", "echo out; echo err >&2; exit 3"], Path::new("/"), &[]).await.unwrap();
        assert!(!out.ok && out.code == Some(3) && out.log() == "out\n\nerr\n");
        assert!(out.check("x").is_err());
    }

    #[tokio::test]
    async fn environment_is_restricted_to_the_allowlist() {
        let set = [("EXPMGR_SET", "1".to_string())];
        let pass = ["PATH".to_string(), "EXPMGR_TEST_NOT_SET".to_string()];
        let out = crate::procs::run_with("sh", &["-c", "env"], Path::new("/"), &set, Some(&pass)).await.unwrap();
        let names: Vec<&str> = out.stdout.lines().filter_map(|l| l.split_once('=')).map(|(k, _)| k).collect();
        assert!(names.contains(&"PATH") && names.contains(&"EXPMGR_SET") && !names.contains(&"HOME"), "{names:?}");
        let all = crate::procs::run("sh", &["-c", "env"], Path::new("/"), &[]).await.unwrap();
        assert!(all.stdout.contains("HOME="));
    }
}
