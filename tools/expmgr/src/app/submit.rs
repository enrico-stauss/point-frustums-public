//! Code from elsewhere for a new experiment: a git bundle that a client sent (`expmgr new --here`). It is checked
//! and stored here, before the experiment exists; `create` then starts from its commit and keeps it under `refs/expmgr/<id>` for as long as the experiment exists.
//! What is refused or cut short leaves no ref: at most objects that git's next garbage collection removes

use super::*;
use crate::files::Scratch;
use crate::procs::run;

/// The bundle's file in its scratch directory
pub const BUNDLE: &str = "bundle";

/// A full commit id (SHA-1 or SHA-256)
fn is_commit_id(text: &str) -> bool {
    matches!(text.len(), 40 | 64) && text.bytes().all(|b| b.is_ascii_hexdigit())
}

impl App {
    /// A place for the next submission in the state directory
    pub fn upload_dir(&self) -> Result<Scratch> {
        Scratch::new(&self.settings.uploads_dir()).context("the directory for the submission")
    }

    /// Those of these commits that a ref here reaches: the repository has them with all of their history
    pub async fn known_commits(&self, commits: &[String]) -> Result<Vec<String>> {
        let all = git::git_ok(&self.settings.repo, &["rev-list", "--all"]).await?;
        let all: HashSet<&str> = all.lines().collect();
        Ok(commits.iter().filter(|c| all.contains(c.as_str())).cloned().collect())
    }

    /// Check a submission (`dir`/BUNDLE) and bring the code of a request to start from it into the repository. An empty
    /// file: a commit that is here already
    pub async fn receive(&self, req: &mut CreateRequest, dir: &Scratch, commit: &str) -> Result<()> {
        self.new_id(req)?;
        ensure!(is_commit_id(commit), "{commit:?} is not a full commit id");
        let repo = &self.settings.repo;
        let bundle = dir.join(BUNDLE);
        if std::fs::metadata(&bundle)?.len() == 0 {
            ensure!(!self.known_commits(&[commit.into()]).await?.is_empty(), "the server does not have the commit {commit}");
        } else {
            self.check_bundle(dir, commit).await.context("the submission is refused")?;
            // Objects only: a bundle's own refs are never written
            git::git_ok(repo, &["bundle", "unbundle", &bundle.to_string_lossy()]).await?;
        }
        (req.base_ref, req.brought) = (Some(commit.into()), true);
        Ok(())
    }

    /// Whether the bundle holds `commit`, complete with what is here, sound, and of this repository. Its objects are
    /// unpacked beside the repository for that
    async fn check_bundle(&self, dir: &Scratch, commit: &str) -> Result<()> {
        let repo = &self.settings.repo;
        let bundle = dir.join(BUNDLE).to_string_lossy().into_owned();
        let heads = git::git_ok(repo, &["bundle", "list-heads", &bundle]).await.context("it is not a git bundle")?;
        let heads: Vec<&str> = heads.lines().filter_map(|l| l.split(' ').next()).collect();
        ensure!(heads == [commit], "its commit is not the one announced ({commit})");
        git::git_ok(repo, &["bundle", "verify", &bundle]).await.context("it builds on commits that are not here")?;

        let env = git::quarantine(repo, &dir.join("quarantine")).await?;
        let git = async |args: &[&str], what: &'static str| {
            Ok::<_, anyhow::Error>(run("git", args, repo, &env).await?.check(&format!("git {}", args[0])).context(what)?.stdout)
        };
        git(&["bundle", "unbundle", &bundle], "it is corrupt").await?;
        for entry in std::fs::read_dir(dir.join("quarantine/objects/pack"))? {
            let pack = entry?.path();
            // Partial: marked as lacking objects that some remote would have to provide
            ensure!(pack.extension().is_none_or(|x| x != "promisor"), "it is a partial bundle");
            if pack.extension().is_some_and(|x| x == "pack") {
                // The checks of transfer.fsckObjects, which git does not apply to a bundle
                let index = dir.join("checked.idx");
                git(&["index-pack", "--strict", "-o", &index.to_string_lossy(), &pack.to_string_lossy()], "git finds broken objects in it").await?;
            }
        }
        // Down to what a ref here reaches: an object that lies about without one may lack what it names
        git(&["rev-list", "--quiet", "--objects", commit, "--not", "--all"], "it is incomplete").await?;
        let roots = git(&["rev-list", "--max-parents=0", commit], "it holds no commit").await?;
        let roots: Vec<String> = roots.lines().map(String::from).collect();
        ensure!(!self.known_commits(&roots).await?.is_empty(), "it is from another repository: they share no commit");
        git::check_self_contained(repo, commit, &env).await
    }
}
