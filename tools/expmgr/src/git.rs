//! Git operations: a worktree and branch per experiment, the snapshot at start, diffs, refs.

use std::path::{Component, Path};

use anyhow::{Context, Result, bail, ensure};
use sha2::Digest;

use crate::locks::canonical;
use crate::procs::{Output, run};

/// Variables for a git command (see `quarantine`)
pub type Env = Vec<(&'static str, String)>;

pub async fn git(cwd: &Path, args: &[&str]) -> Result<Output> {
    run("git", args, cwd, &[]).await
}

pub async fn git_ok(cwd: &Path, args: &[&str]) -> Result<String> {
    Ok(git(cwd, args).await?.check(&format!("git {}", args.join(" ")))?.stdout.trim().to_string())
}

pub async fn resolve_commit(repo: &Path, reference: &str) -> Result<String> {
    if reference.starts_with('-') {
        bail!("invalid ref {reference}");
    }
    git_ok(repo, &["rev-parse", "--verify", "--quiet", &format!("{reference}^{{commit}}")]).await
}

pub async fn branch_exists(repo: &Path, branch: &str) -> Result<bool> {
    Ok(git(repo, &["show-ref", "--verify", "--quiet", &format!("refs/heads/{branch}")]).await?.ok)
}

/// Whether the branch has no commits of its own: its tip is also on another branch (or tag), so deleting or moving it
/// loses nothing (e.g. the branch of a deleted draft that never ran, still at its base commit)
pub async fn branch_is_redundant(repo: &Path, branch: &str) -> Result<bool> {
    let tip = resolve_commit(repo, &format!("refs/heads/{branch}")).await?;
    let refs = git_ok(repo, &["for-each-ref", "--contains", &tip, "--format=%(refname)", "refs/heads/", "refs/tags/"]).await?;
    Ok(refs.lines().any(|r| r.trim() != format!("refs/heads/{branch}")))
}

/// The ref that keeps the code which was submitted or fetched for an experiment: as long as the experiment exists
pub fn code_ref(id: &str) -> String {
    format!("refs/expmgr/{id}")
}

/// Create `branch` at `commit` and check it out into a new worktree at `path`. An existing branch without commits of
/// its own (left by a deleted experiment) is moved to `commit`; one with commits of its own is kept and refused.
/// `hooks`: false for code from elsewhere, where a relative `core.hooksPath` names hooks of the code itself
pub async fn add_worktree(repo: &Path, path: &Path, branch: &str, commit: &str, hooks: bool) -> Result<()> {
    let flag = if branch_exists(repo, branch).await? {
        if !branch_is_redundant(repo, branch).await? {
            bail!(
                "branch {branch} exists already with commits of its own (the snapshots of a deleted experiment): \
                 choose another name, or delete the branch (git branch -D {branch})"
            );
        }
        "-B"
    } else {
        "-b"
    };
    let no_hooks: &[&str] = if hooks { &[] } else { &["-c", "core.hooksPath=/dev/null"] };
    git_ok(repo, &[no_hooks, &["worktree", "add", flag, branch, &path.to_string_lossy(), commit]].concat()).await?;
    Ok(())
}

/// Delete the branch of an experiment if it has no commits of its own (see branch_is_redundant) or only the code that was
/// submitted for it, with no snapshot of a start; returns whether it was deleted
pub async fn delete_redundant_branch(repo: &Path, branch: &str) -> Result<bool> {
    if !branch_exists(repo, branch).await? {
        return Ok(false);
    }
    let submitted = resolve_commit(repo, &code_ref(branch.strip_prefix("exp/").unwrap_or(branch))).await.ok();
    let unchanged = submitted.is_some() && submitted == resolve_commit(repo, &format!("refs/heads/{branch}")).await.ok();
    if !unchanged && !branch_is_redundant(repo, branch).await? {
        return Ok(false);
    }
    git_ok(repo, &["branch", "-D", branch]).await?;
    Ok(true)
}

/// Remove a worktree (with its uncommitted changes); the branch is kept. `below`: the directory of the worktrees that
/// expmgr makes. Elsewhere a directory that is no worktree (any more) is refused, it could be anything
pub async fn remove_worktree(repo: &Path, path: &Path, below: &Path) -> Result<()> {
    if path.join(".git").exists() {
        git_ok(repo, &["worktree", "remove", "--force", &path.to_string_lossy()]).await?;
    } else if path.exists() {
        // Canonical too: a link on the way below it could lead anywhere
        let inside = path.strip_prefix(below).is_ok_and(|rest| {
            rest.components().all(|c| matches!(c, Component::Normal(_))) && canonical(path) == canonical(below).join(rest)
        });
        ensure!(inside && path != below, "{} is no worktree and not below {}: delete it by hand", path.display(), below.display());
        // What a removal cut short left: git refuses a worktree without its `.git`
        tokio::fs::remove_dir_all(path).await.with_context(|| format!("delete {}", path.display()))?;
    }
    git(repo, &["worktree", "prune"]).await?;
    Ok(())
}

/// Commit the complete state of the worktree (tracked changes and new files that are not ignored) onto its branch,
/// without touching the working tree and without running hooks (plumbing only). Returns the commit that is checked
/// out afterwards: HEAD itself when there is nothing to commit.
pub async fn snapshot(worktree: &Path, message: &str) -> Result<String> {
    let tree = worktree_tree(worktree).await?;
    let head = git_ok(worktree, &["rev-parse", "HEAD"]).await?;
    let head_tree = git_ok(worktree, &["rev-parse", "HEAD^{tree}"]).await?;
    if tree == head_tree {
        return Ok(head);
    }
    let commit = git_ok(worktree, &["commit-tree", &tree, "-p", &head, "-m", message]).await?;
    let branch = git_ok(worktree, &["symbolic-ref", "HEAD"]).await?;
    git_ok(worktree, &["update-ref", &branch, &commit, &head]).await?;
    // Align the worktree's index with the new commit (the files are unchanged)
    git_ok(worktree, &["reset", "-q"]).await?;
    Ok(commit)
}

/// The tree of the worktree's complete state (tracked changes and new files that are not ignored), written with a
/// temporary index so that neither the working tree nor the worktree's index change
pub async fn worktree_tree(worktree: &Path) -> Result<String> {
    // The temporary index lives in the worktree's git directory (not in the working tree, where `add -A` sees it)
    let git_dir = git_ok(worktree, &["rev-parse", "--absolute-git-dir"]).await?;
    let index = Path::new(&git_dir).join("expmgr-snapshot-index");
    let env = [("GIT_INDEX_FILE", index.to_string_lossy().to_string())];
    let _ = std::fs::remove_file(&index);
    let result = async {
        run("git", &["read-tree", "HEAD"], worktree, &env).await?.check("git read-tree")?;
        staged_tree(worktree, "-A", &env).await
    }
    .await;
    let _ = std::fs::remove_file(&index);
    result
}

/// The tree of the index that `env` names after `git add <what>`: `-A` with new files, `-u` without
pub async fn staged_tree(worktree: &Path, what: &str, env: &[(&str, String)]) -> Result<String> {
    run("git", &["add", what], worktree, env).await?.check("git add")?;
    Ok(run("git", &["write-tree"], worktree, env).await?.check("git write-tree")?.stdout.trim().to_string())
}

/// Make an empty repository at `dir` that sees the objects of `repo`. With the environment returned, what a git command
/// in `repo` writes goes there and `repo` stays as it is
pub async fn quarantine(repo: &Path, dir: &Path) -> Result<Env> {
    let format = git_ok(repo, &["rev-parse", "--show-object-format"]).await?;
    let shared = git_ok(repo, &["rev-parse", "--path-format=absolute", "--git-path", "objects"]).await?;
    let format = format!("--object-format={format}");
    git_ok(repo, &["init", "-q", "--bare", "--template=", &format, &dir.to_string_lossy()]).await?;
    let objects = dir.join("objects");
    std::fs::create_dir_all(objects.join("info"))?;
    std::fs::write(objects.join("info/alternates"), shared + "\n")?;
    Ok(vec![("GIT_OBJECT_DIRECTORY", objects.to_string_lossy().into_owned())])
}

/// Refuse a tree that names content outside of git's objects, which a submission would lack: submodules and Git LFS
pub async fn check_self_contained(repo: &Path, tree: &str, env: &[(&str, String)]) -> Result<()> {
    let files = run("git", &["ls-tree", "-r", tree], repo, env).await?.check("git ls-tree")?.stdout;
    if let Some((_, path)) = files.lines().find(|l| l.starts_with("160000 ")).and_then(|l| l.split_once('\t')) {
        bail!("{path} is a submodule or a repository of its own: its files are not part of this one, so it cannot be submitted");
    }
    let lfs = ["grep", "-l", "-F", "-e", "filter=lfs", tree, "--", ":(glob)**/.gitattributes"];
    let lfs = run("git", &lfs, repo, env).await?.stdout;
    let lfs = lfs.lines().next().and_then(|l| l.split_once(':'));
    ensure!(lfs.is_none(), "{} uses Git LFS: its files are not in git, so they cannot be submitted; push the branch and create \
             the experiment from it (expmgr new --fetch BRANCH)", lfs.unwrap_or_default().1);
    Ok(())
}

pub const REBASE_TEMP_MESSAGE: &str = "expmgr: uncommitted changes (temporary, during rebase)";

/// Move the branch checked out in `worktree` from `old_base` onto `new_base`, keeping the uncommitted changes
/// (tracked changes and new files that are not ignored) uncommitted. They are committed as a temporary commit with the
/// plumbing of `snapshot` (no stash: its stack is shared by all worktrees), rebased with the branch and turned back into
/// uncommitted changes. On a conflict the rebase is aborted and the previous state restored; returns the conflicting
/// files then (empty: rebased).
pub async fn rebase_worktree(worktree: &Path, old_base: &str, new_base: &str) -> Result<Vec<String>> {
    let branch = git_ok(worktree, &["symbolic-ref", "--short", "HEAD"]).await.context("the worktree has no branch checked out")?;
    let git_dir = git_ok(worktree, &["rev-parse", "--absolute-git-dir"]).await?;
    if ["rebase-merge", "rebase-apply"].iter().any(|d| Path::new(&git_dir).join(d).exists()) {
        bail!("a rebase is in progress in {}", worktree.display());
    }
    let head = git_ok(worktree, &["rev-parse", "HEAD"]).await?;
    let temp = snapshot(worktree, REBASE_TEMP_MESSAGE).await? != head;
    let out = run("git", &["rebase", "--onto", new_base, old_base, &branch], worktree, &[("GIT_EDITOR", "true".into())]).await?;
    let mut conflicts = vec![];
    let mut failure = None;
    if !out.ok {
        let files = git_ok(worktree, &["diff", "--name-only", "--diff-filter=U"]).await.unwrap_or_default();
        conflicts = files.lines().map(String::from).collect();
        if Path::new(&git_dir).join("rebase-merge").exists() || Path::new(&git_dir).join("rebase-apply").exists() {
            git_ok(worktree, &["rebase", "--abort"]).await?;
        }
        if conflicts.is_empty() {
            failure = Some(format!("git rebase failed: {}{}", out.stdout.trim(), out.stderr.trim()));
        }
    }
    if temp {
        // HEAD is the temporary commit again (rebased, or restored by the abort): only then is it safe to drop it
        let subject = git_ok(worktree, &["log", "-1", "--format=%s"]).await?;
        if subject != REBASE_TEMP_MESSAGE {
            bail!("unexpected state after the rebase: HEAD is not the temporary commit of the uncommitted changes");
        }
        git_ok(worktree, &["reset", "-q", "HEAD~1"]).await?;
    }
    if let Some(f) = failure {
        bail!(f);
    }
    Ok(conflicts)
}

/// Undo what an interrupted `rebase_worktree` left behind: abort a rebase in progress, and turn the temporary commit
/// of the uncommitted changes (if it is HEAD) back into uncommitted changes. Afterwards the branch is checked out,
/// either at its old place or rebased, with the changes uncommitted. Returns whether anything was undone
pub async fn undo_interrupted_rebase(worktree: &Path) -> Result<bool> {
    let git_dir = git_ok(worktree, &["rev-parse", "--absolute-git-dir"]).await?;
    let mut undone = false;
    if ["rebase-merge", "rebase-apply"].iter().any(|d| Path::new(&git_dir).join(d).exists()) {
        git_ok(worktree, &["rebase", "--abort"]).await?;
        undone = true;
    }
    if git_ok(worktree, &["log", "-1", "--format=%s"]).await? == REBASE_TEMP_MESSAGE {
        git_ok(worktree, &["reset", "-q", "HEAD~1"]).await?;
        undone = true;
    }
    Ok(undone)
}

/// Whether `ancestor` is reachable from `commit`
pub async fn is_ancestor(cwd: &Path, ancestor: &str, commit: &str) -> Result<bool> {
    Ok(git(cwd, &["merge-base", "--is-ancestor", ancestor, commit]).await?.ok)
}

/// The number of commits reachable from `to` but not from `from`, synchronously (for listings)
pub fn count_commits(repo: &Path, from: &str, to: &str) -> Option<u64> {
    let out = std::process::Command::new("git").args(["rev-list", "--count", &format!("{from}..{to}")]).current_dir(repo).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// The code changes of an experiment: its branch and working tree against the commit it was created from
pub async fn diff_against(worktree: &Path, base: &str) -> Result<String> {
    // Include new files: an intent-to-add in a temporary index would be cleaner; list them separately instead
    let tracked = git_ok(worktree, &["diff", base, "--stat", "--patch"]).await?;
    let untracked = git_ok(worktree, &["ls-files", "--others", "--exclude-standard"]).await?;
    let mut out = tracked;
    if !untracked.is_empty() {
        out.push_str("\n\nNew files not yet in git (included in the snapshot at start):\n");
        for f in untracked.lines() {
            out.push_str(&format!("  {f}\n"));
        }
    }
    Ok(out)
}

/// The uncommitted changes of tracked files as a patch (for forking a draft)
pub async fn uncommitted_patch(worktree: &Path) -> Result<String> {
    git_ok(worktree, &["diff", "HEAD", "--binary"]).await.map(|s| if s.is_empty() { s } else { s + "\n" })
}

pub async fn apply_patch(worktree: &Path, patch: &str) -> Result<()> {
    if patch.trim().is_empty() {
        return Ok(());
    }
    let file = worktree.join(".git-expmgr-fork.patch");
    std::fs::write(&file, patch)?;
    let out = git(worktree, &["apply", "--whitespace=nowarn", &file.to_string_lossy()]).await;
    let _ = std::fs::remove_file(&file);
    out?.check("git apply")?;
    Ok(())
}

/// The hash of the tree at `path` in `commit` (empty if missing)
pub async fn tree_hash(repo: &Path, commit: &str, path: &str) -> String {
    git_ok(repo, &["rev-parse", &format!("{commit}:{path}")]).await.unwrap_or_default()
}

#[derive(serde::Serialize)]
pub struct Ref {
    pub name: String,
    pub commit: String,
    pub date: String,
    pub subject: String,
}

/// Local branches, most recently committed first
pub async fn refs(repo: &Path, limit: usize) -> Result<Vec<Ref>> {
    let out = git_ok(
        repo,
        &[
            "for-each-ref",
            "--sort=-committerdate",
            &format!("--count={limit}"),
            "--format=%(refname:short)%09%(objectname:short)%09%(committerdate:iso8601)%09%(subject)",
            "refs/heads",
        ],
    )
    .await?;
    Ok(out
        .lines()
        .filter_map(|l| {
            let mut p = l.splitn(4, '\t');
            Some(Ref {
                name: p.next()?.into(),
                commit: p.next()?.into(),
                date: p.next()?.into(),
                subject: p.next().unwrap_or("").into(),
            })
        })
        .collect())
}

/// The version of the code in a worktree: its commit, with a hash of the uncommitted changes to tracked files if it
/// has any (as it may appear in a file name)
pub async fn code_version(worktree: &Path) -> Result<String> {
    let commit = git_ok(worktree, &["rev-parse", "--short=8", "HEAD"]).await?;
    let patch = uncommitted_patch(worktree).await?;
    if patch.is_empty() {
        return Ok(commit);
    }
    let hash = sha2::Sha256::digest(patch.as_bytes());
    Ok(format!("{commit}-{:02x}{:02x}{:02x}", hash[0], hash[1], hash[2]))
}

/// Worktrees of the repository: (path, HEAD commit)
pub async fn worktrees(repo: &Path) -> Result<Vec<(String, String)>> {
    let out = git_ok(repo, &["worktree", "list", "--porcelain"]).await?;
    let mut list = vec![];
    let mut path = None;
    for line in out.lines() {
        if let Some(p) = line.strip_prefix("worktree ") {
            path = Some(p.to_string());
        } else if let Some(h) = line.strip_prefix("HEAD ") {
            if let Some(p) = path.take() {
                list.push((p, h.to_string()));
            }
        }
    }
    Ok(list)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A repository with one commit on main
    pub async fn repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        for args in [
            vec!["init", "-q", "-b", "main"],
            vec!["config", "user.email", "test@example.com"],
            vec!["config", "user.name", "Test"],
            vec!["config", "commit.gpgsign", "false"],
            // Files as written (Git for Windows converts to CRLF by default)
            vec!["config", "core.autocrlf", "false"],
        ] {
            git_ok(p, &args).await.unwrap();
        }
        std::fs::write(p.join(".gitignore"), "*.so\n").unwrap();
        std::fs::write(p.join("a.txt"), "a\n").unwrap();
        git_ok(p, &["add", "."]).await.unwrap();
        git_ok(p, &["commit", "-q", "-m", "init"]).await.unwrap();
        dir
    }

    #[tokio::test]
    async fn worktree_snapshot_and_diff() {
        let repo = repo().await;
        let base = resolve_commit(repo.path(), "main").await.unwrap();
        let wt = repo.path().join("wt");
        add_worktree(repo.path(), &wt, "exp/x", &base, true).await.unwrap();
        assert!(add_worktree(repo.path(), &repo.path().join("wt2"), "exp/x", &base, true).await.is_err());
        // Nothing changed: the snapshot is HEAD
        assert_eq!(snapshot(&wt, "s").await.unwrap(), base);
        // A modified, a new and an ignored file
        std::fs::write(wt.join("a.txt"), "b\n").unwrap();
        std::fs::write(wt.join("new.py"), "x\n").unwrap();
        std::fs::write(wt.join("ext.so"), "binary").unwrap();
        let diff = diff_against(&wt, &base).await.unwrap();
        assert!(diff.contains("+b") && diff.contains("new.py"));
        let commit = snapshot(&wt, "expmgr: snapshot").await.unwrap();
        assert_ne!(commit, base);
        let files = git_ok(&wt, &["ls-tree", "-r", "--name-only", &commit]).await.unwrap();
        assert!(files.contains("new.py") && !files.contains("ext.so"));
        // The branch moved, the worktree is clean, nothing was lost, main is untouched
        assert_eq!(git_ok(&wt, &["rev-parse", "exp/x"]).await.unwrap(), commit);
        assert_eq!(git_ok(&wt, &["status", "--porcelain"]).await.unwrap(), "");
        assert_eq!(std::fs::read_to_string(wt.join("a.txt")).unwrap(), "b\n");
        assert_eq!(resolve_commit(repo.path(), "main").await.unwrap(), base);
        assert_eq!(git_ok(&wt, &["log", "-1", "--format=%s"]).await.unwrap(), "expmgr: snapshot");
        // Forking with uncommitted changes
        std::fs::write(wt.join("a.txt"), "c\n").unwrap();
        let patch = uncommitted_patch(&wt).await.unwrap();
        let wt2 = repo.path().join("wt2");
        add_worktree(repo.path(), &wt2, "exp/y", &commit, true).await.unwrap();
        apply_patch(&wt2, &patch).await.unwrap();
        assert_eq!(std::fs::read_to_string(wt2.join("a.txt")).unwrap(), "c\n");
        remove_worktree(repo.path(), &wt2, repo.path()).await.unwrap();
        assert!(!wt2.exists() && branch_exists(repo.path(), "exp/y").await.unwrap());
        let refs = refs(repo.path(), 10).await.unwrap();
        assert!(refs.iter().any(|r| r.name == "exp/x"));
        assert_eq!(worktrees(repo.path()).await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn only_an_own_directory_is_deleted_without_its_worktree() {
        let repo = tempfile::tempdir().unwrap();
        git_ok(repo.path(), &["init", "-q"]).await.unwrap();
        let below = repo.path().join("experiments");
        let dir = |p: &str| {
            let dir = repo.path().join(p);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("file"), "").unwrap();
            dir
        };
        let (own, other) = (dir("experiments/g/a/code"), dir("photos"));
        for path in [&other, &below, &below.join("../photos")] {
            let err = format!("{:#}", remove_worktree(repo.path(), path, &below).await.unwrap_err());
            assert!(err.contains("is no worktree"), "{err}");
        }
        assert!(other.join("file").exists() && own.join("file").exists());
        // Links below it that lead out of it: the directory itself, and one on the way
        #[cfg(unix)]
        for (link, path) in [("experiments/g/link", "experiments/g/link"), ("experiments/out", "experiments/out/photos")] {
            let target = if link == path { other.clone() } else { repo.path().to_path_buf() };
            std::os::unix::fs::symlink(target, repo.path().join(link)).unwrap();
            let err = format!("{:#}", remove_worktree(repo.path(), &repo.path().join(path), &below).await.unwrap_err());
            assert!(err.contains("is no worktree") && other.join("file").exists(), "{err}");
        }
        remove_worktree(repo.path(), &own, &below).await.unwrap();
        assert!(!own.exists());
    }
}
