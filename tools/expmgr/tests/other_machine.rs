//! Code from elsewhere: the CLI of another machine (`expmgr login`), its working tree (`new --here`), a branch pushed to
//! the git remote (`new --fetch`), and what a bad bundle or a server restart leaves (nothing)

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{ConnectInfo, Request};
use axum::http::header::SET_COOKIE;
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::{Next, from_fn};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tower::ServiceExt;

mod common;
use common::*;

const URL: &str = "http://team-server:8770";
/// In the network that `server` allows
const LAPTOP: &str = "192.168.178.20:50000";

/// Merges its files; the last one wins
const RESOLVE: &str = "import json, sys\nout = {}\nfor f in sys.argv[1:]:\n    out.update(json.load(open(f)))\nprint(json.dumps(out))\n";

/// A project whose repository has files to change, and a config resolver
fn repository() -> tempfile::TempDir {
    let dir = numpy_project();
    let p = dir.path();
    let resolver = "[adapter]\nresolve = [\"{python}\", \"-P\", \"resolve.py\", \"{configs}\"]\nconfig_arg = [\"{file}\"]\n";
    std::fs::write(p.join("expmgr.toml"), NUMPY_MANIFEST.replace("[adapter]\n", resolver)).unwrap();
    std::fs::write(p.join("resolve.py"), RESOLVE).unwrap();
    for name in ["gone.txt", "old.txt", "tool.sh"] {
        std::fs::write(p.join(name), format!("{name}\n")).unwrap();
    }
    commit(p, "files");
    dir
}

fn commit(repo: &Path, message: &str) -> String {
    sh(repo, &["git", "add", "-A"]);
    sh(repo, &["git", "commit", "-q", "-m", message]);
    sh(repo, &["git", "rev-parse", "HEAD"])
}

async fn server(repo: &Path) -> Harness {
    harness_tuned(repo, None, |s| {
        s.allow = vec!["192.168.178.0/24".parse().unwrap()];
        s.submit_max = 2 << 20;
        s.fetch_timeout = Duration::from_secs(2);
    })
    .await
}

fn refs(repo: &Path) -> String {
    sh(repo, &["git", "for-each-ref"])
}

/// The refs and the number of objects of a repository
fn contents(repo: &Path) -> String {
    refs(repo) + &sh(repo, &["git", "count-objects", "-v"])
}

/// Another machine, with a clone and a configuration of its own. It knows the server by a name that means nothing here,
/// which a tunnel leads to it, so that nothing but HTTP can reach it; the server sees it at an address of the network. A
/// proxy in between sets a cookie of its own
struct Machine {
    dir: tempfile::TempDir,
    tunnel: String,
}

impl Machine {
    async fn new(h: &Harness, address: &'static str) -> Self {
        let seen_at = move |mut request: Request, next: Next| async move {
            request.extensions_mut().insert(ConnectInfo::<SocketAddr>(address.parse().unwrap()));
            let mut response = next.run(request).await;
            // As an HTTPS proxy does that sends each client to the same backend: its cookie comes first
            let own = response.headers_mut().remove(SET_COOKIE);
            for cookie in std::iter::once(HeaderValue::from_static("proxy=1; Path=/")).chain(own) {
                response.headers_mut().append(SET_COOKIE, cookie);
            }
            response
        };
        let url = listen(&Harness { app: h.app.clone(), router: h.router.clone().layer(from_fn(seen_at)), token: String::new() }).await;
        let server = url.strip_prefix("http://").unwrap().to_string();
        let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tunnel = format!("http://{}", proxy.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let (mut client, _) = proxy.accept().await.unwrap();
                let server = server.clone();
                tokio::spawn(async move {
                    let mut head = vec![];
                    while !head.ends_with(b"\r\n\r\n") {
                        head.push(client.read_u8().await.unwrap());
                    }
                    assert!(head.starts_with(b"CONNECT team-server:8770 "), "{}", String::from_utf8_lossy(&head));
                    client.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await.unwrap();
                    let _ = tokio::io::copy_bidirectional(&mut client, &mut TcpStream::connect(server).await.unwrap()).await;
                });
            }
        });
        Self { dir: tempfile::tempdir().unwrap(), tunnel }
    }

    /// ... logged in, with a clone of the server's repository
    async fn with_clone(h: &Harness) -> Self {
        let m = Self::new(h, LAPTOP).await;
        let (ok, _, err) = m.cli(m.dir.path(), &["login", URL, &pairing_code(h).await]).await;
        assert!(ok, "{err}");
        clone(&h.app.settings.repo, &m.clone());
        m
    }

    fn clone(&self) -> PathBuf {
        self.dir.path().join("clone")
    }

    fn logins(&self) -> PathBuf {
        self.dir.path().join("config/logins.json")
    }

    fn command(&self, cwd: &Path, args: &[&str]) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_expmgr"));
        cmd.args(args).current_dir(cwd).env("EXPMGR_URL", URL).env("ALL_PROXY", &self.tunnel);
        cmd.env("EXPMGR_CONFIG_DIR", self.dir.path().join("config")).env("HOME", self.dir.path());
        for name in ["EXPMGR_TOKEN", "EXPMGR_REPO", "NO_PROXY", "no_proxy"] {
            cmd.env_remove(name);
        }
        cmd
    }

    /// Whether it succeeded, its stdout and its stderr
    async fn cli(&self, cwd: &Path, args: &[&str]) -> (bool, String, String) {
        let out = self.command(cwd, args).output().await.unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
    }

    /// `expmgr new NAME --wait ARGS` in the clone, which must succeed; its stderr
    async fn create(&self, name: &str, args: &[&str]) -> String {
        let (ok, out, err) = self.cli(&self.clone(), &[&["new", name, "--wait"], args].concat()).await;
        assert!(ok, "{out}\n{err}");
        err
    }

    /// The same, which must be refused; the reason
    async fn refused(&self, name: &str, args: &[&str]) -> String {
        let (ok, out, err) = self.cli(&self.clone(), &[&["new", name], args].concat()).await;
        assert!(!ok, "{out}\n{err}");
        err
    }
}

fn clone(from: &Path, to: &Path) {
    sh(from, &["git", "clone", "-q", "-c", "core.autocrlf=false", &from.display().to_string(), &to.display().to_string()]);
    for (key, value) in [("user.email", "laptop@example.com"), ("user.name", "Laptop"), ("commit.gpgsign", "false")] {
        sh(to, &["git", "config", key, value]);
    }
}

async fn pairing_code(h: &Harness) -> String {
    h.send(Method::POST, "/api/pair", json!({})).await["code"].as_str().unwrap().to_string()
}

async fn experiments(h: &Harness) -> usize {
    h.get("/api/experiments").await.as_array().unwrap().len()
}

fn code_of(h: &Harness, id: &str) -> PathBuf {
    h.app.settings.experiment_dir(id).join("code")
}

/// `sent 12.3 kB (commit ...)`
fn sent_kb(stderr: &str) -> f64 {
    let rest = stderr.split("sent ").nth(1).unwrap_or_else(|| panic!("{stderr}"));
    let mut words = rest.split(' ');
    words.next().unwrap().parse::<f64>().unwrap() * if words.next() == Some("MB") { 1000.0 } else { 1.0 }
}

/// A login is a paired device: listed, revocable, kept where only the user reads it, and shown nowhere. Without one no
/// command falls back to a key or a repository
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_of_another_machine_logs_in() {
    let repo = repository();
    let h = server(repo.path()).await;
    let m = Machine::new(&h, LAPTOP).await;
    // No repository
    let here = m.dir.path().to_path_buf();
    let (ok, _, err) = m.cli(&here, &["ls"]).await;
    assert!(!ok && err.contains("not logged in to http://team-server:8770") && err.contains("expmgr login http://team-server:8770"), "{err}");
    // Not in the server's own either, whose key is at hand
    assert!(!m.cli(repo.path(), &["ls"]).await.0);
    let out = m.command(&here, &["ls"]).env("EXPMGR_TOKEN", &h.token).output().await.unwrap();
    assert!(String::from_utf8_lossy(&out.stderr).contains("401"), "the CLI key counts on the server's machine only: {out:?}");

    let (ok, _, err) = m.cli(&here, &["login", URL, "AAAAA-AAAAA"]).await;
    assert!(!ok && err.contains("the code is not valid") && !m.logins().exists(), "{err}");
    let code = pairing_code(&h).await;
    let (ok, out, err) = m.cli(&here, &["login", URL, &code]).await;
    assert!(ok && out.contains("logged in to http://team-server:8770") && err.contains("plain HTTP"), "{out}{err}");
    let logins: Value = serde_json::from_str(&std::fs::read_to_string(m.logins()).unwrap()).unwrap();
    let secret = logins[URL].as_str().unwrap();
    assert!(secret.len() == 64 && !out.contains(secret) && !err.contains(secret), "{out}{err}");
    #[cfg(unix)]
    for (path, mode) in [(m.logins(), 0o600), (m.logins().parent().unwrap().into(), 0o700)] {
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&path.metadata().unwrap().permissions()) & 0o777, mode, "{path:?}");
    }
    assert!(m.cli(&here, &["login", URL, &code]).await.2.contains("the code is not valid"), "a code works once");

    let (ok, out, err) = m.cli(&here, &["devices"]).await;
    assert!(ok && out.contains("expmgr CLI · ") && out.contains("192.168.178.20"), "{out}{err}");
    for command in ["ls", "system", "group-new g", "host ls", "queue", "ledgers", "storage", "job-kinds"] {
        let (ok, _, err) = m.cli(&here, &command.split(' ').collect::<Vec<_>>()).await;
        assert!(ok, "{command}: {err}");
    }
    let (ok, _, err) = m.cli(&here, &["pair"]).await;
    assert!(!ok && err.contains("only be paired on the machine expmgr runs on"), "{err}");

    let device = h.app.auth.list().into_iter().find(|s| s.kind == "device").unwrap();
    h.app.auth.revoke(&device.id).unwrap();
    let (ok, _, err) = m.cli(&here, &["ls"]).await;
    assert!(!ok && err.contains("has expired or was revoked") && err.contains("expmgr login http://team-server:8770"), "{err}");

    // The code typed in; logging out ends the session on the server too
    let mut child = m.command(&here, &["login", URL]).stdin(std::process::Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(format!("{}\n", pairing_code(&h).await).as_bytes()).await.unwrap();
    assert!(child.wait().await.unwrap().success() && m.cli(&here, &["ls"]).await.0);
    assert!(m.cli(&here, &["logout", URL]).await.0 && !m.cli(&here, &["ls"]).await.0);
    assert!(h.app.auth.list().iter().all(|s| s.kind == "cli"));

    let stranger = Machine::new(&h, "10.1.2.3:50000").await;
    let (ok, _, err) = stranger.cli(&here, &["login", URL, &pairing_code(&h).await]).await;
    assert!(!ok && err.contains("not allowed from this network"), "{err}");

    // Next to the server nothing changed: its key, found through the repository
    let local = listen(&h).await;
    let direct = async |cwd: &Path| m.command(cwd, &["--url", &local, "ls"]).env("NO_PROXY", "127.0.0.1").output().await.unwrap();
    let out = direct(repo.path()).await;
    assert!(out.status.success(), "{out:?}");
    let out = direct(&here).await;
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("--repo"), "{out:?}");
}

/// Everything of the clone that a submission must not change
fn state(clone: &Path) -> (String, String, Vec<u8>, String) {
    let status = sh(clone, &["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch"]);
    (status, sh(clone, &["git", "symbolic-ref", "-q", "--short", "HEAD"]), std::fs::read(clone.join(".git/index")).unwrap(), contents(clone))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_working_tree_is_submitted_as_it_is() {
    let repo = repository();
    let h = server(repo.path()).await;
    let m = Machine::with_clone(&h).await;
    let clone = m.clone();
    let write = |name: &str, text: &str| std::fs::write(clone.join(name), text).unwrap();
    // A commit the server lacks, with something large; then uncommitted: a file changed, deleted, renamed, new, one with
    // another mode, and an untracked one
    let noise: Vec<u8> = (0..300_000).map(|_| rand::random()).collect();
    std::fs::write(clone.join("large.bin"), &noise).unwrap();
    commit(&clone, "not pushed");
    write("train.txt", "5 6 7 8\n");
    write("toy.json", r#"{"steps": 7}"#);
    std::fs::remove_file(clone.join("gone.txt")).unwrap();
    sh(&clone, &["git", "mv", "old.txt", "new.txt"]);
    write("staged.py", "x = 1\n");
    sh(&clone, &["git", "add", "staged.py"]);
    #[cfg(unix)]
    std::fs::set_permissions(clone.join("tool.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    write("extra.py", "y = 2\n");
    let (before, server_main) = (state(&clone), sh(repo.path(), &["git", "rev-parse", "main"]));

    let err = m.refused("g/a", &["--here"]).await;
    assert!(err.contains("extra.py") && !err.contains("staged.py") && err.contains("--untracked include") && err.contains("--untracked skip"), "{err}");
    assert_eq!(experiments(&h).await, 0);

    let err = m.create("g/a", &["--here", "--untracked", "skip"]).await;
    assert!(err.contains("M\ttrain.txt") && err.contains("(main)") && sent_kb(&err) > 290.0, "{err}");
    let code = code_of(&h, "g/a");
    let read = |name: &str| std::fs::read_to_string(code.join(name)).ok();
    for (name, text) in [("train.txt", "5 6 7 8\n"), ("staged.py", "x = 1\n"), ("new.txt", "old.txt\n")] {
        assert_eq!(read(name).as_deref(), Some(text), "{name}");
    }
    assert_eq!((read("gone.txt"), read("old.txt"), read("extra.py")), (None, None, None));
    assert_eq!(std::fs::read(code.join("large.bin")).unwrap(), noise);
    #[cfg(unix)]
    assert!(sh(&code, &["git", "ls-tree", "HEAD", "tool.sh"]).starts_with("100755"));
    // Its config is of the submitted code; the code page shows what is not on main
    assert!(h.get("/api/experiments/g/a/config").await.to_string().contains("steps"), "the submitted toy.json");
    let a = h.get("/api/experiments/g/a").await;
    assert_eq!((a["base_ref"].as_str(), a["base_commit"].as_str()), (Some("main"), Some(server_main.as_str())), "{a}");
    assert!(h.get("/api/experiments/g/a/diff").await["code"].as_str().unwrap().contains("+5 6 7 8"));
    let head = sh(&code, &["git", "rev-parse", "HEAD"]);
    assert_eq!(sh(repo.path(), &["git", "rev-parse", "refs/expmgr/g/a"]), head);
    assert_eq!(sh(repo.path(), &["git", "for-each-ref", "--format=%(refname)"]), "refs/expmgr/g/a\nrefs/heads/exp/g/a\nrefs/heads/main");
    assert_eq!(sh(repo.path(), &["git", "rev-parse", "main"]), server_main);

    // The second time only the difference, with an overlay that exists only there
    write("overlay.json", r#"{"lr": 0.7}"#);
    let before = { assert_eq!(state(&clone).0.replace("? overlay.json", "").trim(), before.0.trim()); state(&clone) };
    let err = m.create("g/b", &["--here", "--untracked", "include", "--config", "overlay.json"]).await;
    assert!(sent_kb(&err) < 10.0, "{err}");
    assert_eq!(std::fs::read_to_string(code_of(&h, "g/b").join("extra.py")).unwrap(), "y = 2\n");
    let config = h.get("/api/experiments/g/b/config").await;
    assert_eq!((config["steps"].as_i64(), config["lr"].as_f64()), (Some(7), Some(0.7)), "{config}");
    assert_eq!(state(&clone), before, "the clone is untouched");

    // A rebase onto a newer main keeps what was submitted
    std::fs::write(repo.path().join("news.txt"), "news\n").unwrap();
    commit(repo.path(), "main goes on");
    let job = h.send(Method::POST, "/api/experiments/g/a/rebase", json!({})).await["job"].as_i64().unwrap();
    h.wait_done(job).await;
    assert!(code.join("news.txt").exists() && code.join("large.bin").exists() && code.join("staged.py").exists());
}

/// Clean clones: nothing to commit, on a detached HEAD, behind the server, and one whose HEAD only it has
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clean_clone_submits_its_commit() {
    let repo = repository();
    let h = server(repo.path()).await;
    let m = Machine::with_clone(&h).await;
    let head = sh(&m.clone(), &["git", "rev-parse", "HEAD"]);
    std::fs::write(repo.path().join("news.txt"), "news\n").unwrap();
    commit(repo.path(), "main goes on");
    let err = m.create("g/behind", &["--here"]).await;
    assert!(err.contains("0 changed files") && sent_kb(&err) == 0.0, "{err}");
    let commit_of = |id: &str| sh(repo.path(), &["git", "rev-parse", &format!("refs/expmgr/{id}")]);
    assert_eq!(commit_of("g/behind"), head);
    assert_eq!(h.get("/api/experiments/g/behind").await["behind"]["commits"], 1);

    sh(&m.clone(), &["git", "checkout", "-q", "--detach"]);
    std::fs::write(m.clone().join("train.txt"), "9\n").unwrap();
    let own = commit(&m.clone(), "on no branch");
    let err = m.create("g/detached", &["--here"]).await;
    assert!(err.contains("(a detached HEAD)") && sent_kb(&err) > 0.0, "{err}");
    assert_eq!(commit_of("g/detached"), own);
    assert!(m.refused("g/detached", &["--here"]).await.contains("an experiment g/detached exists already"));

    // A deleted draft leaves neither its ref nor its branch, alone or with its group; its name is free again
    h.send(Method::DELETE, "/api/experiments/g/detached", json!({})).await;
    m.create("g/detached", &["--here"]).await;
    let plan = h.get("/api/groups/g/deletion").await;
    let job = h.send(Method::POST, "/api/groups/g/deletion", json!({"confirm": plan["confirm"]})).await["job"].as_i64().unwrap();
    h.wait_done(job).await;
    assert_eq!(sh(repo.path(), &["git", "for-each-ref", "--format=%(refname)"]), "refs/heads/main");

    // The branch that a deleted experiment left with what it ran is not taken for the submission, even at the same commit
    sh(repo.path(), &["git", "fetch", "-q", &m.clone().display().to_string(), &format!("{own}:refs/heads/exp/g/ran")]);
    let (ok, out, err) = m.cli(&m.clone(), &["new", "g/ran", "--here", "--wait"]).await;
    assert!(!ok && out.contains("exists already with commits of its own"), "{out}{err}");
    h.send(Method::DELETE, "/api/experiments/g/ran", json!({})).await;
    assert_eq!(refs(repo.path()).lines().next().unwrap(), format!("{own} commit\trefs/heads/exp/g/ran"));
}

/// What a submission must not hold, by the CLI: nothing reaches the server
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn secrets_and_what_git_lacks_are_not_sent() {
    let repo = repository();
    std::fs::write(repo.path().join(".env.production"), "A=1\n").unwrap();
    commit(repo.path(), "tracked on purpose");
    let h = server(repo.path()).await;
    let m = Machine::with_clone(&h).await;
    let clone = m.clone();
    let before = contents(repo.path());
    let write = |name: &str, text: &str| std::fs::write(clone.join(name), text).unwrap();
    let here = ["--here", "--untracked", "include"];

    write(".env", "KEY=hunter2\n");
    write("fine.py", "");
    let err = m.refused("g/a", &here).await;
    assert!(err.contains("nothing was sent") && err.contains("\n  .env\n") && !err.contains("  fine.py"), "{err}");
    // Staged, it is no untracked file, but as new
    sh(&clone, &["git", "add", ".env"]);
    assert!(m.refused("g/a", &["--here", "--untracked", "skip"]).await.contains("\n  .env\n"));
    sh(&clone, &["git", "rm", "-q", "--cached", ".env"]);

    std::fs::write(clone.join("large.bin"), (0..3 << 20).map(|_| rand::random()).collect::<Vec<u8>>()).unwrap();
    std::fs::remove_file(clone.join(".env")).unwrap();
    let err = m.refused("g/a", &here).await;
    assert!(err.contains("the server takes 2 MB at most") && err.contains("3.1 MB large.bin"), "{err}");
    std::fs::remove_file(clone.join("large.bin")).unwrap();

    write(".gitattributes", "*.bin filter=lfs -text\n");
    let err = m.refused("g/a", &here).await;
    assert!(err.contains(".gitattributes uses Git LFS") && err.contains("--fetch"), "{err}");
    std::fs::remove_file(clone.join(".gitattributes")).unwrap();
    crate::clone(&clone, &clone.join("vendored"));
    assert!(m.refused("g/a", &here).await.contains("vendored is a submodule"));
    sh(&clone, &["git", "init", "-q", "../other"]);
    let other = m.dir.path().join("other");
    for args in [["config", "user.email", "t@example.com"], ["config", "user.name", "T"]] {
        sh(&other, &[&["git"], &args[..]].concat());
    }
    std::fs::write(other.join("a"), "a").unwrap();
    commit(&other, "another history");
    let (ok, _, err) = m.cli(&other, &["new", "g/a", "--here"]).await;
    assert!(!ok && err.contains("it serves another repository"), "{err}");
    assert_eq!((contents(repo.path()), experiments(&h).await), (before, 0));

    // Changed, a tracked file is sent whatever its name
    write(".env.production", "A=2\n");
    m.create("g/a", &["--here", "--untracked", "skip"]).await;
    assert_eq!(std::fs::read_to_string(code_of(&h, "g/a").join(".env.production")).unwrap(), "A=2\n");
}

async fn post_bundle(h: &Harness, name: &str, commit: &str, bundle: Vec<u8>) -> (StatusCode, String) {
    let uri = format!("/api/submissions?commit={commit}&request=%7B%22group%22:%22g%22,%22name%22:%22{name}%22%7D");
    let request = Request::builder().method(Method::POST).uri(uri).header("Authorization", format!("Bearer {}", h.token));
    let r = h.router.clone().oneshot(request.body(Body::from(bundle)).unwrap()).await.unwrap();
    let status = r.status();
    (status, String::from_utf8_lossy(&r.into_body().collect().await.unwrap().to_bytes()).into())
}

/// Bundles of a client that is broken or hostile: refused with the reason, and neither ref nor object nor file is left
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_bad_bundle_leaves_nothing() {
    let repo = repository();
    let h = server(repo.path()).await;
    let dir = tempfile::tempdir().unwrap();
    let c = dir.path().join("c");
    clone(repo.path(), &c);
    std::fs::write(c.join("train.txt"), (0..2000).map(|i| format!("{i}\n")).collect::<String>()).unwrap();
    let first = commit(&c, "first");
    std::fs::write(c.join("train.txt"), "2\n").unwrap();
    let second = commit(&c, "second");
    let bundle = |args: &[&str]| {
        let file = dir.path().join("b");
        // Without deltas: a missing object is then missed by nothing but the check for completeness
        sh(&c, &[&["git", "-c", "pack.window=0", "bundle", "create", "-q", &file.display().to_string()], args].concat());
        std::fs::read(file).unwrap()
    };
    let good = bundle(&["main", "^origin/main"]);
    let (mut corrupt, middle) = (good.clone(), good.len() / 2);
    corrupt[middle] ^= 0xff;
    // Its header asks for nothing, though it builds on `first`
    let incomplete = bundle(&["main", "^main~1"]);
    let text = incomplete.iter().position(|b| *b == b'-').unwrap();
    let line = incomplete[text..].iter().position(|b| *b == b'\n').unwrap();
    let undeclared = [&incomplete[..text], &incomplete[text + line + 1..]].concat();
    sh(&c, &["git", "checkout", "-q", "--orphan", "alien"]);
    commit(&c, "no common history");
    std::fs::write(c.join("train.txt"), "3\n").unwrap();
    let alien = commit(&c, "more of it");
    sh(&c, &["git", "checkout", "-q", "main"]);
    // An object that git's checks refuse: a commit without a committer
    std::fs::write(dir.path().join("broken"), format!("tree {}\nparent {second}\nauthor x <x> 0 +0000\n\nm\n", sh(&c, &["git", "rev-parse", "HEAD^{tree}"]))).unwrap();
    let broken = sh(&c, &["git", "hash-object", "-t", "commit", "-w", "--literally", "../broken"]);
    std::fs::write(c.join(".git/refs/heads/broken"), format!("{broken}\n")).unwrap();

    // `first` lies in the server's repository, but without its files
    std::fs::write(dir.path().join("first"), sh(&c, &["git", "cat-file", "commit", &first]) + "\n").unwrap();
    let file = dir.path().join("first").display().to_string();
    assert_eq!(sh(repo.path(), &["git", "hash-object", "-t", "commit", "-w", &file]), first);

    let before = contents(repo.path());
    for (what, commit, bytes, reason) in [
        ("no bundle", &second, b"nonsense".to_vec(), "not a git bundle"),
        ("cut off", &second, good[..good.len() - 40].to_vec(), "it is corrupt"),
        ("a flipped byte", &second, corrupt, "it is corrupt"),
        ("another commit", &first, good.clone(), "not the one announced"),
        ("two heads", &second, bundle(&["main", "alien", "^origin/main"]), "not the one announced"),
        ("a base that is not here", &alien, bundle(&["alien", "^alien~1"]), "commits that are not here"),
        ("one that it does not admit", &second, undeclared, "it is incomplete"),
        ("another repository", &alien, bundle(&["alien"]), "another repository"),
        ("a broken object", &broken, bundle(&["broken", "^origin/main"]), "broken objects"),
        ("an option for a commit", &"--all".to_string(), good.clone(), "not a full commit id"),
        ("nothing, for an unknown commit", &second, vec![], "does not have the commit"),
        ("too much", &second, vec![0; (2 << 20) + 1], "larger than the 2 MB"),
    ] {
        let (status, text) = post_bundle(&h, "bad", commit, bytes).await;
        assert!(status.is_client_error() && text.contains(reason), "{what}: {status} {text}");
        assert_eq!(contents(repo.path()), before, "{what}");
        assert_eq!(std::fs::read_dir(h.app.settings.uploads_dir()).unwrap().count(), 0, "{what}");
    }
    assert_eq!(experiments(&h).await, 0);

    // A good one named after a branch here writes only its own ref; no request can claim that a commit was submitted
    let (status, text) = post_bundle(&h, "good", &second, good.clone()).await;
    assert!(status.is_success(), "{text}");
    h.wait_done(serde_json::from_str::<Value>(&text).unwrap()["job"].as_i64().unwrap()).await;
    assert_eq!(refs(repo.path()).lines().filter(|l| before.contains(*l)).count(), 1, "main is where it was");
    let r = h.send(Method::POST, "/api/experiments", json!({"group": "g", "name": "plain", "base_ref": second, "brought": true})).await;
    h.wait_done(r["job"].as_i64().unwrap()).await;
    assert!(!refs(repo.path()).contains("refs/expmgr/g/plain"));
    let preview = harness_tuned(repo.path(), None, |s| {
        s.read_only = true;
        s.state = dir.path().join("preview");
    })
    .await;
    assert_eq!(post_bundle(&preview, "x", &second, good).await.0, StatusCode::FORBIDDEN);
}

/// Creating an experiment runs no hook that its code brings, where the repository looks for hooks in its files
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hooks_of_submitted_code_do_not_run() {
    let repo = repository();
    sh(repo.path(), &["git", "config", "core.hooksPath", ".hooks"]);
    let h = server(repo.path()).await;
    let m = Machine::with_clone(&h).await;
    let hooks = m.clone().join(".hooks");
    std::fs::create_dir(&hooks).unwrap();
    let mark = m.dir.path().join("ran").display().to_string().replace('\\', "/");
    for name in ["post-checkout", "reference-transaction"] {
        std::fs::write(hooks.join(name), format!("#!/bin/sh\n: > '{mark}'\n")).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(hooks.join(name), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    }
    m.create("g/a", &["--here", "--untracked", "include"]).await;
    assert!(code_of(&h, "g/a").join(".hooks/post-checkout").exists() && !m.dir.path().join("ran").exists());
}

/// The server ends with the code stored and the experiment not made yet, and in the middle of an upload
#[test]
fn a_submission_cut_short_by_a_restart_leaves_nothing_for_good() {
    let repo = repository();
    let clone_dir = tempfile::tempdir().unwrap();
    let c = clone_dir.path().join("c");
    clone(repo.path(), &c);
    std::fs::write(c.join("train.txt"), "1\n").unwrap();
    let head = commit(&c, "x");
    sh(&c, &["git", "bundle", "create", "-q", "../b", "main", "^origin/main"]);
    let bundle = std::fs::read(clone_dir.path().join("b")).unwrap();
    // Holds the server's git once the ref is written
    let gate = repo.path().join("training_logs/gate");
    std::fs::create_dir_all(&gate).unwrap();
    std::fs::write(gate.join("hold"), "").unwrap();
    let at = gate.display().to_string().replace('\\', "/");
    let hook = repo.path().join(".git/hooks/reference-transaction");
    std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
    let text = "#!/bin/sh\n[ \"$1\" = committed ] && grep -q refs/expmgr/ || exit 0\n: > 'AT/reached'\nwhile [ -e 'AT/hold' ]; do sleep 0.1; done\n";
    std::fs::write(&hook, text.replace("AT", &at)).unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&hook, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

    let runtime = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let rt = runtime();
    let h = rt.block_on(server(repo.path()));
    let uploads = h.app.settings.uploads_dir();
    let upload = rt.block_on(async {
        assert!(post_bundle(&h, "a", &head, bundle.clone()).await.0.is_success());
        wait_until("the ref is stored", async || gate.join("reached").exists()).await;
        // Larger than what the server reads before it answers (`whole_if_small`): such an upload goes into its file as it comes
        let mut half = TcpStream::connect(listen(&h).await.strip_prefix("http://").unwrap()).await.unwrap();
        let request = format!("POST /api/submissions?commit={head}&request={{}} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\nContent-Length: 99999\r\n\r\nhalf", h.token);
        half.write_all(request.replace("{}", "%7B%22name%22:%22b%22%7D").as_bytes()).await.unwrap();
        wait_until("the upload has begun", async || std::fs::read_dir(&uploads).is_ok_and(|mut d| d.next().is_some())).await;
        half
    });
    assert!(sh(repo.path(), &["git", "for-each-ref"]).contains("refs/expmgr/g/a") && !code_of(&h, "g/a").exists());
    // As a killed server: nothing of it runs on, and its files stay
    let kept = clone_dir.path().join("kept");
    drop(h);
    rt.shutdown_background();
    std::fs::create_dir_all(uploads.join("expmgr-0")).unwrap();
    std::fs::write(uploads.join("expmgr-0/bundle"), "half").unwrap();
    drop((upload, kept));
    std::fs::remove_file(gate.join("hold")).unwrap();

    let rt = runtime();
    let h = rt.block_on(server(repo.path()));
    rt.block_on(async {
        assert!(!uploads.join("expmgr-0").exists());
        let a = h.get("/api/experiments/g/a").await;
        assert_eq!((a["status"].as_str(), a["error"].as_str()), (Some("error"), Some("server restarted during creation")), "{a}");
        assert_eq!(experiments(&h).await, 1, "of the upload there is no trace");
        h.send(Method::DELETE, "/api/experiments/g/a", json!({})).await;
        assert_eq!(sh(repo.path(), &["git", "for-each-ref", "--format=%(refname)"]), "refs/heads/main");
        let (_, text) = post_bundle(&h, "a", &head, bundle).await;
        h.wait_done(serde_json::from_str::<Value>(&text).unwrap()["job"].as_i64().unwrap()).await;
    });
    drop(h);
    rt.shutdown_background();
}

/// `new --fetch`: from the server repository's own remote, and nothing of the server's repository moves but for the
/// experiment's refs
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pushed_branch_is_fetched() {
    let repo = repository();
    let h = server(repo.path()).await;
    let m = Machine::with_clone(&h).await;
    assert!(m.refused("g/a", &["--fetch", "main"]).await.contains("no git remote"));
    let shared = m.dir.path().join("shared.git");
    sh(m.dir.path(), &["git", "init", "-q", "--bare", "-b", "main", "shared.git"]);
    let shared = shared.display().to_string();
    sh(repo.path(), &["git", "remote", "add", "origin", &shared]);
    std::fs::write(m.clone().join("overlay.json"), r#"{"lr": 0.7}"#).unwrap();
    let older = commit(&m.clone(), "pushed");
    std::fs::write(m.clone().join("train.txt"), "7\n").unwrap();
    let tip = commit(&m.clone(), "pushed too");
    sh(&m.clone(), &["git", "tag", "-a", "v1", "-m", "a tag", &older]);
    sh(&m.clone(), &["git", "push", "-q", &shared, "HEAD:refs/heads/team/feature", "v1"]);

    let before = (refs(repo.path()), sh(repo.path(), &["git", "status", "--porcelain"]), sh(repo.path(), &["git", "symbolic-ref", "HEAD"]));
    for (name, reference, commit) in [("branch", "team/feature", &tip), ("commit", older.as_str(), &older), ("tag", "v1", &older)] {
        m.create(&format!("g/{name}"), &["--fetch", reference, "--config", "overlay.json"]).await;
        assert_eq!(&sh(repo.path(), &["git", "rev-parse", &format!("refs/expmgr/g/{name}")]), commit, "{name}");
        assert_eq!(h.get(&format!("/api/experiments/g/{name}/config")).await["lr"], 0.7, "{name}");
        h.send(Method::DELETE, &format!("/api/experiments/g/{name}"), json!({})).await;
    }
    let after = (refs(repo.path()), sh(repo.path(), &["git", "status", "--porcelain"]), sh(repo.path(), &["git", "symbolic-ref", "HEAD"]));
    assert!(before == after && !repo.path().join(".git/FETCH_HEAD").exists(), "{after:?}");

    assert!(m.refused("g/a", &["--fetch", "nothing"]).await.contains("origin has no branch or tag nothing"));
    for bad in ["--fetch=--upload-pack=touch x", "--fetch=https://example.org/x.git", "--fetch=main:refs/heads/main", "--fetch=refs/heads/*", "--fetch=+main", "--fetch="] {
        let err = m.refused("g/a", &[bad]).await;
        assert!(err.contains("cannot be fetched") || err.contains("has no branch or tag +main"), "{bad}: {err}");
    }
    sh(repo.path(), &["git", "remote", "set-url", "origin", &format!("{shared}.gone")]);
    assert!(m.refused("g/a", &["--fetch", "main"]).await.contains("git ls-remote failed"));
    // One that takes the connection and says nothing
    let silent = TcpListener::bind("127.0.0.1:0").await.unwrap();
    sh(repo.path(), &["git", "remote", "set-url", "origin", &format!("git://{}/x", silent.local_addr().unwrap())]);
    assert!(m.refused("g/a", &["--fetch", "main"]).await.contains("did not answer within 2 s"));
    assert_eq!((experiments(&h).await, refs(repo.path())), (0, before.0));
}
