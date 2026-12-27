//! `expmgr new --here`: the state of the working tree, uncommitted changes included, as a commit for a new experiment,
//! sent to the server as a git bundle of what it lacks. The commit is written into a scratch repository, so the clone
//! stays as it is: no branch, HEAD, index, file or object of it changes

use std::future::Future;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use super::{Client, enc};
use crate::files::Scratch;
use crate::git::{self, Env, git_ok};
use crate::procs::{run, run_input};

/// What to do with files that git neither tracks nor ignores
#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
pub enum Untracked {
    /// Send them too
    Include,
    /// Leave them out
    Skip,
}

/// The newest commits offered as common ones (the first ones are always offered)
const OFFERED: &str = "--max-count=2000";
/// Names shown of a longer list
const SHOWN: usize = 20;

/// Whether a file's name says that it holds a secret
fn looks_secret(path: &str) -> bool {
    let path = path.to_lowercase();
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", &path));
    if [".example", ".sample", ".template", ".dist", ".pub"].iter().any(|x| name.ends_with(x)) {
        return false;
    }
    let (stem, ext) = name.rsplit_once('.').unwrap_or((name, ""));
    let data = ["", "json", "yaml", "yml", "toml", "ini", "cfg", "conf", "txt", "csv", "xml"].contains(&ext);
    name.starts_with(".env")
        || ["env", "pem", "key", "p8", "p12", "pfx", "ppk", "jks", "keystore", "kdbx"].contains(&ext)
        || ["id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"].iter().any(|k| name.starts_with(k))
        || [".netrc", "_netrc", ".npmrc", ".pypirc", ".pgpass", ".htpasswd", ".git-credentials", "kubeconfig", "cli-key"].contains(&name)
        || data && ["secret", "secrets", "token"].contains(&stem.trim_start_matches('.'))
        || data && ["credential", "service-account", "service_account"].iter().any(|k| stem.contains(k))
        || dir.split('/').any(|d| [".ssh", ".aws", ".gnupg"].contains(&d))
}

fn listed(names: &[&str]) -> String {
    let more = names.len().saturating_sub(SHOWN);
    let shown: String = names.iter().take(SHOWN).map(|n| format!("\n  {n}")).collect();
    if more > 0 { format!("{shown}\n  ... and {more} more") } else { shown }
}

fn size(bytes: u64) -> String {
    if bytes < 100_000 { format!("{:.1} kB", bytes as f64 / 1e3) } else { format!("{:.1} MB", bytes as f64 / 1e6) }
}

/// Submit the working tree the current directory is in, for the experiment of `request`
pub fn submit(c: &Client, request: &Value, untracked: Option<Untracked>) -> Result<Value> {
    // The commands run on a thread of the async runtime
    wait(async {
        let top = git_ok(&std::env::current_dir()?, &["rev-parse", "--show-toplevel"]).await;
        let top = PathBuf::from(top.context("--here submits the clone you are in: run it inside one")?);
        let scratch = Scratch::new(&std::env::temp_dir())?;
        let (commit, env) = commit_of(&top, &scratch, untracked).await?;
        let (bundle, max) = bundle_of(c, &top, &scratch, &commit, &env).await?;
        let bytes = bundle.metadata()?.len();
        if bytes > max {
            let largest = largest(&top, &scratch, &commit, &env).await?;
            bail!("the submission is {}, the server takes {} MB at most. The largest files in it:{largest}", size(bytes), max >> 20);
        }
        let route = format!("/api/submissions?commit={commit}&request={}", enc(&request.to_string()));
        let r = c.agent.post(&format!("{}{route}", c.base)).header("Authorization", &format!("Bearer {}", c.token));
        let answer = c.handle(r.content_type("application/octet-stream").send(&bundle))?;
        eprintln!("sent {} (commit {})", size(bytes), &commit[..10]);
        Ok(serde_json::from_str(&answer)?)
    })
}

fn wait<T>(work: impl Future<Output = T>) -> T {
    tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(work))
}

/// Write the working tree as a commit on HEAD into the scratch repository, or take HEAD itself if nothing changed;
/// returns it with the environment that shows it to git
async fn commit_of(top: &Path, scratch: &Scratch, untracked: Option<Untracked>) -> Result<(String, Env)> {
    let head = git::resolve_commit(top, "HEAD").await.context("there is no commit yet in this repository")?;
    let new = git_ok(top, &["ls-files", "--others", "--exclude-standard", "-z"]).await?;
    let new: Vec<&str> = new.split('\0').filter(|n| !n.is_empty()).collect();
    ensure!(
        new.is_empty() || untracked.is_some(),
        "{} files are not tracked by git:{}\nSend them too with --untracked include, or leave them out with --untracked skip",
        new.len(),
        listed(&new)
    );
    let mut env = git::quarantine(top, &scratch.join("repo")).await?;
    // Onto a copy of the clone's index: it has the files added since HEAD, and which files did not change. Its time is
    // the original's, by which git tells a file that was changed right after it
    let own = PathBuf::from(git_ok(top, &["rev-parse", "--path-format=absolute", "--git-path", "index"]).await?);
    let index = scratch.join("index");
    std::fs::copy(&own, &index).with_context(|| format!("copy {}", own.display()))?;
    std::fs::File::options().write(true).open(&index)?.set_modified(own.metadata()?.modified()?)?;
    env.push(("GIT_INDEX_FILE", index.to_string_lossy().into_owned()));
    let what = if untracked == Some(Untracked::Include) { "-A" } else { "-u" };
    let tree = git::staged_tree(top, what, &env).await?;
    git::check_self_contained(top, &tree, &env).await?;

    let git = async |args: &[&str]| Ok::<_, anyhow::Error>(run("git", args, top, &env).await?.check(&format!("git {}", args[0]))?.stdout);
    let added = git(&["diff-tree", "-r", "-z", "--no-renames", "--diff-filter=A", "--name-only", &head, &tree]).await?;
    let secrets: Vec<&str> = added.split('\0').filter(|n| looks_secret(n)).collect();
    ensure!(
        secrets.is_empty(),
        "nothing was sent: these new files look like secrets, and the server's users could read them:{}\nLeave them out \
         (--untracked skip, or list them in .gitignore); a file that holds no secret is sent once it is committed",
        listed(&secrets)
    );
    let changes = git(&["diff-tree", "-r", "--no-renames", "--name-status", &head, &tree]).await?;
    let changes: Vec<&str> = changes.lines().collect();
    let on = git::git(top, &["symbolic-ref", "--short", "-q", "HEAD"]).await?.stdout;
    let on = if on.is_empty() { "a detached HEAD" } else { on.trim() };
    eprintln!("{} changed files on {} ({on}){}", changes.len(), &head[..10], listed(&changes));
    if changes.is_empty() {
        return Ok((head, env));
    }
    let commit = git(&["commit-tree", &tree, "-p", &head, "-m", "expmgr: working tree submitted with `expmgr new --here`"]).await?;
    Ok((commit.trim().to_string(), env))
}

/// The bundle with what the server lacks of `commit` (empty: nothing), and the largest size it takes
async fn bundle_of(c: &Client, top: &Path, scratch: &Scratch, commit: &str, env: &Env) -> Result<(std::fs::File, u64)> {
    let git = async |args: &[&str]| Ok::<_, anyhow::Error>(run("git", args, top, env).await?.check(&format!("git {}", args[0]))?.stdout);
    let offered = git(&["rev-list", OFFERED, commit]).await? + &git(&["rev-list", "--max-parents=0", commit]).await?;
    let offered: Vec<&str> = offered.lines().collect();
    let answer = c.send("POST", "/api/submissions/known", Some(json!({"commits": offered})));
    let answer = answer.map_err(|e| match format!("{e}").starts_with("404") {
        true => e.context("this server is too old for --here: update it"),
        false => e,
    })?;
    let known: Vec<&str> = answer["known"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    ensure!(!known.is_empty(), "the server at {} has no commit of this clone: it serves another repository", c.base);
    let file = scratch.join("bundle");
    if known.contains(&commit) {
        std::fs::File::create(&file)?;
    } else {
        // A bundle needs a ref to name: one of the scratch repository
        let dir = format!("--git-dir={}", scratch.join("repo").display());
        git(&[&dir, "update-ref", "refs/heads/submission", commit]).await?;
        let except: String = known.iter().map(|k| format!("^{k}\n")).collect();
        std::fs::write(scratch.join("except"), &except)?;
        let args = [&dir, "bundle", "create", "-q", &file.to_string_lossy(), "refs/heads/submission", "--stdin"];
        run_input("git", &args, top, env, &except).await?.check("git bundle")?;
    }
    Ok((std::fs::File::open(&file)?, answer["max_bytes"].as_u64().unwrap_or(u64::MAX)))
}

/// The five largest files in the bundle, each on a line
async fn largest(top: &Path, scratch: &Scratch, commit: &str, env: &Env) -> Result<String> {
    let except = std::fs::read_to_string(scratch.join("except"))?;
    let objects = run_input("git", &["rev-list", "--objects", "--stdin", commit], top, env, &except).await?.check("git rev-list")?.stdout;
    let format = "--batch-check=%(objecttype) %(objectsize) %(rest)";
    let sizes = run_input("git", &["cat-file", format], top, env, &objects).await?.check("git cat-file")?.stdout;
    let blobs = sizes.lines().filter_map(|l| l.strip_prefix("blob ")?.split_once(' '));
    let mut blobs: Vec<(u64, &str)> = blobs.filter_map(|(bytes, path)| Some((bytes.parse().ok()?, path))).collect();
    blobs.sort_unstable_by(|a, b| b.cmp(a));
    Ok(blobs.iter().take(5).map(|(bytes, path)| format!("\n  {} {path}", size(*bytes))).collect())
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_of_secrets() {
        for secret in [
            ".env", "a/.env.local", "prod.env", "certs/server.PEM", "id_ed25519", "x/credentials.json", ".aws/config", ".netrc",
            "secrets.yaml", "gcp-credentials", "deploy.key",
        ] {
            assert!(super::looks_secret(secret), "{secret}");
        }
        for plain in [
            ".env.example", "id_rsa.pub", "environment.py", "src/tokenizer.py", "keys.py", "src/credentials.py", "secrets.py",
            "secretary.txt",
        ] {
            assert!(!super::looks_secret(plain), "{plain}");
        }
    }
}
