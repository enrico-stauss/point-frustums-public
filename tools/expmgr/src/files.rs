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

/// `path` relative to `base` (itself if outside it) with `/` between components on every system: the form ids, URLs
/// and the UI use for files of a run or the repository (a Windows path would show and compare with `\`)
pub fn rel_slash(path: &Path, base: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    if cfg!(windows) {
        rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")
    } else {
        rel.display().to_string()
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

/// Copy a file, or a directory with everything in it
#[cfg_attr(unix, allow(dead_code))]
fn copy_tree(source: &Path, target: &Path) -> std::io::Result<()> {
    if !source.is_dir() {
        return std::fs::copy(source, target).map(|_| ());
    }
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        copy_tree(&entry.path(), &target.join(entry.file_name()))?;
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
}
