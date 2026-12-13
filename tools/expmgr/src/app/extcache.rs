//! The cache of built C++/CUDA extensions, keyed by the sources they were built from

use super::*;

impl App {
    /// The cache key of the extension sources at `commit`: their git hashes (empty without the first key path, or with
    /// no build configured)
    pub(super) async fn ext_key(&self, cwd: &Path, commit: &str) -> String {
        let mut parts = vec![];
        for (i, path) in self.manifest().build.key_paths.iter().enumerate() {
            let hash = git::tree_hash(cwd, commit, path).await;
            if i == 0 && hash.is_empty() {
                return String::new();
            }
            parts.push(hash[..12.min(hash.len())].to_string());
        }
        parts.join("-")
    }

    pub(super) async fn ext_from_cache(&self, worktree: &Path, commit: &str) -> Result<Option<String>> {
        let key = self.ext_key(worktree, commit).await;
        if key.is_empty() {
            return Ok(None);
        }
        let dir = self.settings.ext_cache().join(&key);
        let Ok(entries) = std::fs::read_dir(&dir) else { return Ok(None) };
        let manifest = self.manifest();
        // The cache is flat: a file goes back to the directory of the artifact pattern it matches
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some((rel, _)) = manifest.artifacts().find(|(_, pattern)| crate::manifest::glob_match(pattern, &name)) {
                std::fs::copy(entry.path(), worktree.join(rel).join(&name))?;
                return Ok(Some(name));
            }
        }
        Ok(None)
    }

    /// The built artifacts in a worktree
    fn ext_artifacts(&self, worktree: &Path) -> Vec<PathBuf> {
        let manifest = self.manifest();
        let mut files = vec![];
        for (rel, pattern) in manifest.artifacts() {
            let Ok(entries) = std::fs::read_dir(worktree.join(rel)) else { continue };
            files.extend(
                entries.flatten().filter(|e| crate::manifest::glob_match(pattern, &e.file_name().to_string_lossy())).map(|e| e.path()),
            );
        }
        files
    }

    pub(super) fn ext_to_cache(&self, worktree: &Path, key: &str) -> Result<()> {
        let dir = self.settings.ext_cache().join(key);
        for path in self.ext_artifacts(worktree) {
            let name = path.file_name().context("artifact name")?.to_string_lossy().to_string();
            std::fs::create_dir_all(&dir)?;
            let tmp = dir.join(format!("{name}.tmp"));
            std::fs::copy(&path, &tmp)?;
            std::fs::rename(&tmp, dir.join(&name))?;
        }
        Ok(())
    }

    /// Fill the cache from the existing worktrees whose extension sources are unmodified
    pub async fn seed_ext_cache(&self) -> Result<usize> {
        let key_paths = self.manifest().build.key_paths.clone();
        if key_paths.is_empty() {
            return Ok(0);
        }
        let mut added = 0;
        for (path, head) in git::worktrees(&self.settings.repo).await? {
            let wt = PathBuf::from(&path);
            if self.ext_artifacts(&wt).is_empty() {
                continue;
            }
            let mut args = vec!["status", "--porcelain", "--"];
            args.extend(key_paths.iter().map(String::as_str));
            let dirty = git::git(&wt, &args).await;
            if !dirty.map(|o| o.ok && o.stdout.trim().is_empty()).unwrap_or(false) {
                continue;
            }
            let key = self.ext_key(&wt, &head).await;
            if key.is_empty() || self.settings.ext_cache().join(&key).exists() {
                continue;
            }
            if self.ext_to_cache(&wt, &key).is_ok() {
                added += 1;
            }
        }
        Ok(added)
    }
}
