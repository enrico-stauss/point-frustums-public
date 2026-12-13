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

pub fn is_checkpoint(path: &Path) -> bool {
    path.extension().is_some_and(|x| x == "ckpt")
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
        let ckpts = super::walk([dir.path().to_path_buf()], super::is_checkpoint);
        assert_eq!(ckpts.len(), 1, "{ckpts:?}");
        assert_eq!(ckpts[0].1.len(), 1);
        assert_eq!(super::walk([dir.path().to_path_buf()], |_| true).len(), 3, "the link is listed, not followed");
    }
}
