//! Processes on Windows: liveness and identity through process handles, the boot from the tick count, the process
//! list through a Toolhelp snapshot, disk space and volumes of the file system API. Signals are the executor's
//! (`executor::local::windows`): Windows has no process-group signals but console events.

use std::collections::HashMap;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use windows_sys::Wdk::System::Threading::{NtQueryInformationProcess, ProcessCommandLineInformation};
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE, UNICODE_STRING, WAIT_TIMEOUT};
use windows_sys::Win32::Storage::FileSystem::{GetDiskFreeSpaceExW, GetVolumePathNameW};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::SystemInformation::GetTickCount64;
use windows_sys::Win32::System::Threading::{
    GetProcessTimes, OpenProcess, PROCESS_ACCESS_RIGHTS, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
    WaitForSingleObject,
};

use super::{TrainingProcess, is_training};

/// A kernel handle, closed when dropped
pub(crate) struct Owned(pub HANDLE);

impl Owned {
    /// Open a process with the given rights; None if it does not exist or may not be opened
    pub fn process(pid: i64, rights: PROCESS_ACCESS_RIGHTS) -> Option<Self> {
        let pid = u32::try_from(pid).ok().filter(|&p| p > 0)?;
        // SAFETY: plain OpenProcess; a null handle is the error
        let h = unsafe { OpenProcess(rights, 0, pid) };
        (!h.is_null()).then_some(Self(h))
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: the handle was returned open by the system and is closed once
        unsafe { CloseHandle(self.0) };
    }
}

/// A path as a NUL terminated UTF-16 string for the wide Win32 functions
pub(crate) fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

/// Whether a process exists and has not ended (a handle someone still holds keeps an ended process's object)
pub fn alive(pid: i64) -> bool {
    let Some(p) = Owned::process(pid, PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE) else {
        return false;
    };
    // SAFETY: a valid process handle with SYNCHRONIZE; a zero timeout only asks
    unsafe { WaitForSingleObject(p.0, 0) == WAIT_TIMEOUT }
}

/// Seconds since the epoch of a FILETIME (100 ns ticks since 1601)
fn epoch_seconds(t: FILETIME) -> f64 {
    const EPOCH_DIFFERENCE_100NS: u64 = 116_444_736_000_000_000;
    let ticks = (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    ticks.saturating_sub(EPOCH_DIFFERENCE_100NS) as f64 / 1e7
}

/// When a process was created (seconds since the epoch)
pub(crate) fn created_at(pid: i64) -> Option<f64> {
    let p = Owned::process(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: a valid process handle; the four out-pointers are FILETIMEs on the stack
    let ok = unsafe { GetProcessTimes(p.0, &mut created, &mut exited, &mut kernel, &mut user) };
    (ok != 0).then(|| epoch_seconds(created))
}

/// Whether the process with this pid was started by `t`. Windows hands out a freed pid again within seconds, so a
/// stored pid is only the process if that one was created no later than it was recorded (a little slack for the
/// clock's granularity). Unknown: no evidence of a reuse
pub fn started_by(pid: i64, t: f64) -> bool {
    const SLACK_S: f64 = 2.0;
    created_at(pid).is_none_or(|created| created <= t + SLACK_S)
}

/// When the machine booted (seconds since the epoch), from the milliseconds since the boot (sleep included)
pub fn boot_time() -> Option<f64> {
    // SAFETY: no arguments
    let up_ms = unsafe { GetTickCount64() };
    Some(crate::db::now() - up_ms as f64 / 1000.0)
}

/// Windows has no process group to ask for: a process is its own (see `training_processes` for how expmgr's own
/// trainings are told apart)
pub fn pgid_of(pid: i64) -> i64 {
    pid
}

/// One entry of the process list: parent and executable name
struct Entry {
    parent: u32,
    exe: String,
}

/// The processes of the machine by pid (Toolhelp snapshot)
fn process_table() -> HashMap<u32, Entry> {
    let mut table = HashMap::new();
    // SAFETY: a snapshot of all processes; the handle is closed by `Owned`
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return table;
    }
    let snapshot = Owned(snapshot);
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
    // SAFETY: `entry` is a PROCESSENTRY32W with its size set, as both calls require
    let mut more = unsafe { Process32FirstW(snapshot.0, &mut entry) } != 0;
    while more {
        let len = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(entry.szExeFile.len());
        let exe = String::from_utf16_lossy(&entry.szExeFile[..len]);
        table.insert(entry.th32ProcessID, Entry { parent: entry.th32ParentProcessID, exe });
        more = unsafe { Process32NextW(snapshot.0, &mut entry) } != 0;
    }
    table
}

/// The command line of another process (ProcessCommandLineInformation, Windows 8.1 and later)
fn command_line(pid: u32) -> Option<String> {
    let p = Owned::process(i64::from(pid), PROCESS_QUERY_LIMITED_INFORMATION)?;
    let mut len = 0u32;
    // SAFETY: asks for the size only (a null buffer of length 0)
    unsafe { NtQueryInformationProcess(p.0, ProcessCommandLineInformation, std::ptr::null_mut(), 0, &mut len) };
    if len == 0 {
        return None;
    }
    // u64 elements: aligned for the UNICODE_STRING at its start
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `buf` holds `len` bytes
    let status = unsafe { NtQueryInformationProcess(p.0, ProcessCommandLineInformation, buf.as_mut_ptr().cast(), len, &mut len) };
    if status < 0 {
        return None;
    }
    // SAFETY: on success the buffer starts with a UNICODE_STRING whose text lies within the buffer
    let text = unsafe {
        let s = &*(buf.as_ptr() as *const UNICODE_STRING);
        if s.Buffer.is_null() {
            return None;
        }
        std::slice::from_raw_parts(s.Buffer, usize::from(s.Length) / 2)
    };
    Some(String::from_utf16_lossy(text))
}

/// The expmgr waiter a process runs under (its nearest ancestor that is the expmgr binary), if any
fn waiter_of(pid: u32, table: &HashMap<u32, Entry>) -> Option<u32> {
    let mut current = table.get(&pid)?.parent;
    for _ in 0..16 {
        let entry = table.get(&current)?;
        if entry.exe.eq_ignore_ascii_case("expmgr.exe") {
            return Some(current);
        }
        current = entry.parent;
    }
    None
}

/// All training processes on the machine (see `is_training`). `pgid` is the expmgr waiter a process runs under (the
/// pid of a training's handle), else the process itself: what the queue compares to tell its own trainings apart
pub fn training_processes(manifest: &crate::manifest::Manifest) -> Vec<TrainingProcess> {
    let table = process_table();
    let mut out = vec![];
    for (&pid, entry) in &table {
        // Only Python runs trainings: the command line of other processes is not read
        if !entry.exe.to_ascii_lowercase().contains("python") {
            continue;
        }
        let Some(command) = command_line(pid) else { continue };
        if is_training(&command, manifest) {
            let pgid = i64::from(waiter_of(pid, &table).unwrap_or(pid));
            out.push(TrainingProcess { pid: i64::from(pid), pgid, command, kind: "training".into() });
        }
    }
    out.sort_by_key(|p| p.pid);
    out
}

/// The free space for this user on the volume of a path (a directory, or a file's directory)
pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    let dir = if path.is_file() { path.parent()? } else { path };
    let mut free = 0u64;
    // SAFETY: a NUL terminated path; the totals are not asked for
    let ok = unsafe { GetDiskFreeSpaceExW(wide(dir.as_os_str()).as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

/// What identifies a volume: its mount point, lower case (e.g. `c:\`)
pub type FsId = String;

/// The volume a path lies on, to count disk needs per volume
pub fn filesystem_id(path: &Path) -> Option<FsId> {
    let mut buf = [0u16; 1024];
    // SAFETY: a NUL terminated path and a buffer of the length given
    let ok = unsafe { GetVolumePathNameW(wide(path.as_os_str()).as_ptr(), buf.as_mut_ptr(), buf.len() as u32) };
    if ok == 0 {
        return None;
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..len]).to_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pid_created_after_it_was_recorded_is_another_process() {
        let me = i64::from(std::process::id());
        let created = created_at(me).expect("own creation time");
        assert!(created > 1.0e9 && created <= crate::db::now());
        assert!(started_by(me, crate::db::now()));
        assert!(!started_by(me, created - 60.0), "recorded a minute before this process existed: a reused pid");
    }

    #[test]
    fn an_ended_child_is_not_alive() {
        let mut child = std::process::Command::new("cmd").args(["/c", "exit 0"]).spawn().unwrap();
        let pid = i64::from(child.id());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while alive(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // Not waited for yet: our handle keeps its object, it still is not alive
        assert!(!alive(pid));
        child.wait().unwrap();
    }

    #[test]
    fn the_boot_lies_before_this_process() {
        let boot = boot_time().unwrap();
        assert!(boot <= created_at(i64::from(std::process::id())).unwrap() + 1.0);
    }

    #[tokio::test]
    async fn environment_is_restricted_to_the_allowlist() {
        let set = [("EXPMGR_SET", "1".to_string())];
        let pass = ["PATH".to_string(), "SYSTEMROOT".to_string(), "EXPMGR_TEST_NOT_SET".to_string()];
        let out = crate::procs::run_with("cmd", &["/c", "set"], Path::new("."), &set, Some(&pass)).await.unwrap();
        let names: Vec<String> = out.stdout.lines().filter_map(|l| l.split_once('=')).map(|(k, _)| k.to_uppercase()).collect();
        assert!(names.iter().any(|n| n == "PATH") && names.iter().any(|n| n == "EXPMGR_SET"), "{names:?}");
        assert!(!names.iter().any(|n| n == "USERPROFILE"), "{names:?}");
    }
}
