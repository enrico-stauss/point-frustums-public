//! Walking directory trees (checkpoints, sizes, overlay configs): one implementation for all of them.

use std::fs::Metadata;
use std::path::{Path, PathBuf};

/// The files below `roots` (recursively; symbolic links to directories are not followed, so a link cycle cannot
/// loop) for which `keep` holds, with their metadata. Unreadable directories are skipped
pub fn walk(roots: impl IntoIterator<Item = PathBuf>, keep: impl Fn(&Path) -> bool) -> Vec<(PathBuf, Metadata)> {
    let mut out = vec![];
    let mut stack: Vec<PathBuf> = roots.into_iter().collect();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                stack.push(path);
            } else if keep(&path) {
                if let Ok(meta) = entry.metadata() {
                    out.push((path, meta));
                }
            }
        }
    }
    out
}

/// A file's modification time in seconds since the epoch (0 if unknown)
pub fn mtime(meta: &Metadata) -> f64 {
    meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64())
}

/// The last `bytes` of a text file (all of it if it is shorter), and its size
pub fn tail(path: &Path, bytes: u64) -> std::io::Result<(String, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let size = file.metadata()?.len();
    file.seek(SeekFrom::Start(size.saturating_sub(bytes)))?;
    let mut buf = vec![];
    file.read_to_end(&mut buf)?;
    Ok((String::from_utf8_lossy(&buf).into_owned(), size))
}

/// `path` relative to `base` with `/` between components on every system: the form ids, URLs and the UI use for files
/// of a run or the repository (a Windows path would show and compare with `\`). A path outside `base` is returned as
/// it is (joining a drive and root with `/` would give `C:/\/x`)
pub fn rel_slash(path: &Path, base: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    if cfg!(windows) && rel.is_relative() && !rel.has_root() {
        rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")
    } else {
        rel.display().to_string()
    }
}

/// Rename `from` to `to`, tried again for about 2 s while another process has `to` open (on Windows a reader of the
/// file or a virus scanner makes the rename fail with access denied or a sharing violation); other errors at once
pub fn rename_retrying(from: &Path, to: &Path) -> std::io::Result<()> {
    retry_busy(|| std::fs::rename(from, to), 20, std::time::Duration::from_millis(100))
}

/// `op` until it succeeds, fails otherwise than with a busy file, or `attempts` are used up, `pause` between them
fn retry_busy(mut op: impl FnMut() -> std::io::Result<()>, attempts: u32, pause: std::time::Duration) -> std::io::Result<()> {
    const ERROR_SHARING_VIOLATION: i32 = 32;
    let busy = |e: &std::io::Error| e.kind() == std::io::ErrorKind::PermissionDenied || (cfg!(windows) && e.raw_os_error() == Some(ERROR_SHARING_VIOLATION));
    let mut left = attempts;
    loop {
        match op() {
            Err(e) if left > 1 && busy(&e) => {
                left -= 1;
                std::thread::sleep(pause);
            }
            other => return other,
        }
    }
}

/// Create a file that only the user can read (Windows: it takes the rights of its directory, which in the user's profile
/// are theirs)
pub fn create_private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// Replace a file as a whole by one that only the user could read at any time; if that fails, nothing of it is left
pub fn replace_private(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension(format!("{:016x}", rand::random::<u64>()));
    let written = create_private(&new).and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
    let replaced = written.and_then(|()| rename_retrying(&new, path));
    if replaced.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    replaced
}

/// Create a directory, and those above it that are missing, that only the user can enter (Windows: as `create_private`)
pub fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.recursive(true).create(path)
}

/// A private directory for intermediate files, deleted when dropped
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(parent: &Path) -> std::io::Result<Self> {
        let path = parent.join(format!("expmgr-{:016x}", rand::random::<u64>()));
        create_private_dir(&path)?;
        Ok(Self(path))
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The user's home directory: `HOME`, else (Windows) `USERPROFILE`
pub fn home_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"].iter().find_map(|k| std::env::var_os(k).filter(|v| !v.is_empty())).map(PathBuf::from)
}

/// A path with the platform's separators: on Windows `/` in a path joined from a slash-separated name (`g/b`,
/// `training_logs/expmgr`) becomes `\`; unchanged elsewhere
pub fn native(path: &Path) -> PathBuf {
    if cfg!(windows) { path.components().collect() } else { path.to_path_buf() }
}

/// `std::fs::canonicalize`, but on Windows without the verbatim prefix (`\\?\C:\...` becomes `C:\...`) where the
/// path does not need it: git, Python and shells handle verbatim paths badly, and paths compare with the ones users give
pub fn canonicalize(path: &Path) -> std::io::Result<PathBuf> {
    let real = std::fs::canonicalize(path)?;
    #[cfg(windows)]
    {
        if let Some(plain) = real.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
            // A drive path short enough for the classic API (a UNC share `\\?\UNC\...` stays verbatim)
            let drive = plain.as_bytes().get(1) == Some(&b':') && plain.len() < 260;
            if drive {
                return Ok(PathBuf::from(plain));
            }
        }
    }
    Ok(real)
}

/// Link `target` to `source` (a file or a directory). Windows allows symbolic links only with a privilege (developer
/// mode or an administrator): without it a copy takes their place, which does not follow later changes of the source.
/// Whether it copied
pub fn link(source: &Path, target: &Path) -> std::io::Result<bool> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(source, target).map(|()| false)
    }
    #[cfg(windows)]
    {
        const ERROR_PRIVILEGE_NOT_HELD: i32 = 1314;
        let linked = if source.is_dir() {
            std::os::windows::fs::symlink_dir(source, target)
        } else {
            std::os::windows::fs::symlink_file(source, target)
        };
        match linked {
            Err(e) if e.raw_os_error() == Some(ERROR_PRIVILEGE_NOT_HELD) => copy_tree(source, target).map(|()| true),
            other => other.map(|()| false),
        }
    }
}

/// Copy a file, or a directory with everything in it. Links inside the directory are not followed (one to a directory
/// above would copy it forever): see `copy_link`
pub fn copy_tree(source: &Path, target: &Path) -> std::io::Result<()> {
    if !source.is_dir() {
        return std::fs::copy(source, target).map(|_| ());
    }
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let (from, to) = (entry.path(), target.join(entry.file_name()));
        if entry.file_type()?.is_symlink() { copy_link(&from, &to)? } else { copy_tree(&from, &to)? }
    }
    Ok(())
}

/// A link inside a copied directory: a link to the same place where the system allows it, else left out (logged)
fn copy_link(source: &Path, target: &Path) -> std::io::Result<()> {
    let to = std::fs::read_link(source)?;
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&to, target);
    #[cfg(windows)]
    let linked = if source.is_dir() { std::os::windows::fs::symlink_dir(&to, target) } else { std::os::windows::fs::symlink_file(&to, target) };
    if let Err(e) = linked {
        tracing::warn!("copy of {}: left out the link {} ({e})", source.parent().unwrap_or(source).display(), source.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn walks_files_below_roots() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/b")).unwrap();
        std::fs::write(dir.path().join("a/b/last.ckpt"), "x").unwrap();
        std::fs::write(dir.path().join("a/other.txt"), "yy").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.path(), dir.path().join("a/loop")).unwrap();
        let ckpts = super::walk([dir.path().to_path_buf()], |p| p.extension().is_some_and(|x| x == "ckpt"));
        assert_eq!(ckpts.len(), 1, "{ckpts:?}");
        assert_eq!(ckpts[0].1.len(), 1);
        let listed = if cfg!(unix) { 3 } else { 2 };
        assert_eq!(super::walk([dir.path().to_path_buf()], |_| true).len(), listed, "the link is listed, not followed");
    }

    #[test]
    fn relative_paths_use_slashes() {
        let base = std::path::Path::new("run");
        assert_eq!(super::rel_slash(&base.join("ckpt").join("last.ckpt"), base), "ckpt/last.ckpt");
        // Outside the base: as it is
        assert_eq!(super::rel_slash(std::path::Path::new("/elsewhere/x.ckpt"), base), "/elsewhere/x.ckpt");
    }

    #[cfg(windows)]
    #[test]
    fn drive_paths_outside_the_base_stay_as_they_are() {
        let rel = super::rel_slash(std::path::Path::new(r"C:\foo\bar.ckpt"), std::path::Path::new(r"D:\run"));
        assert_eq!(rel, r"C:\foo\bar.ckpt");
    }

    #[test]
    fn a_busy_rename_is_tried_again_and_other_errors_are_not() {
        use std::io::{Error, ErrorKind};
        let pause = std::time::Duration::ZERO;
        let mut calls = 0;
        let fails_twice = || {
            calls += 1;
            if calls <= 2 { Err(Error::from(ErrorKind::PermissionDenied)) } else { Ok(()) }
        };
        assert!(super::retry_busy(fails_twice, 20, pause).is_ok());
        assert_eq!(calls, 3);
        let mut calls = 0;
        let always_busy = || {
            calls += 1;
            Err(Error::from(ErrorKind::PermissionDenied))
        };
        assert_eq!(super::retry_busy(always_busy, 20, pause).unwrap_err().kind(), ErrorKind::PermissionDenied);
        assert_eq!(calls, 20, "bounded");
        let mut calls = 0;
        let missing = || {
            calls += 1;
            Err(Error::from(ErrorKind::NotFound))
        };
        assert!(super::retry_busy(missing, 20, pause).is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_private_file_is_replaced_or_nothing_is_left() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logins.json");
        for text in ["one", "two"] {
            super::replace_private(&path, text).unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
        // Nothing can be renamed onto a directory
        let taken = dir.path().join("taken");
        std::fs::create_dir(&taken).unwrap();
        assert!(super::replace_private(&taken, "secret").is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn native_paths_use_the_platform_separator() {
        let joined = std::path::Path::new("repo").join("experiments/g/b");
        let expected = if cfg!(windows) { r"repo\experiments\g\b" } else { "repo/experiments/g/b" };
        assert_eq!(super::native(&joined).display().to_string(), expected);
    }

    #[test]
    fn canonical_paths_are_plain() {
        let dir = tempfile::tempdir().unwrap();
        let p = super::canonicalize(dir.path()).unwrap();
        assert!(p.is_absolute() && !p.to_string_lossy().starts_with(r"\\?\"), "{p:?}");
        assert_eq!(super::canonicalize(&p.join(".")).unwrap(), p);
    }

    #[test]
    fn links_point_to_their_source_or_copy_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src/sub")).unwrap();
        std::fs::write(dir.path().join("src/sub/a.yaml"), "a").unwrap();
        std::fs::write(dir.path().join("file.yaml"), "f").unwrap();
        super::link(&dir.path().join("src"), &dir.path().join("dir-link")).unwrap();
        super::link(&dir.path().join("file.yaml"), &dir.path().join("file-link.yaml")).unwrap();
        assert_eq!(std::fs::read_to_string(dir.path().join("dir-link/sub/a.yaml")).unwrap(), "a");
        assert_eq!(std::fs::read_to_string(dir.path().join("file-link.yaml")).unwrap(), "f");
        // The fallback where links need a privilege
        super::copy_tree(&dir.path().join("src"), &dir.path().join("copy")).unwrap();
        assert_eq!(std::fs::read_to_string(dir.path().join("copy/sub/a.yaml")).unwrap(), "a");
    }

    #[cfg(unix)]
    #[test]
    fn a_copied_tree_keeps_links_instead_of_following_them() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("sub/a.yaml"), "a").unwrap();
        // A loop: followed, the copy would never end
        std::os::unix::fs::symlink(&src, src.join("sub/loop")).unwrap();
        super::copy_tree(&src, &dir.path().join("copy")).unwrap();
        let copied = dir.path().join("copy/sub/loop");
        assert!(std::fs::symlink_metadata(&copied).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read_link(&copied).unwrap(), src);
        assert_eq!(std::fs::read_to_string(dir.path().join("copy/sub/a.yaml")).unwrap(), "a");
    }
}
