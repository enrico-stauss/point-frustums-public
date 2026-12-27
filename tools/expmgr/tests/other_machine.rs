//! The CLI of another machine than the server's (`expmgr login`)

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use axum::extract::{ConnectInfo, Request};
use axum::http::Method;
use axum::middleware::{Next, from_fn};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

mod common;
use common::*;

const URL: &str = "http://team-server:8770";
/// In the network that `server` allows
const LAPTOP: &str = "192.168.178.20:50000";

async fn server(repo: &Path) -> Harness {
    harness_tuned(repo, None, |s| {
        s.allow = vec!["192.168.178.0/24".parse().unwrap()];
    })
    .await
}

/// Another machine, with a configuration of its own. It knows the server by a name that means nothing here,
/// which a tunnel leads to it, so that nothing but HTTP can reach it; the server sees it at an address of the network
struct Machine {
    dir: tempfile::TempDir,
    tunnel: String,
}

impl Machine {
    async fn new(h: &Harness, address: &'static str) -> Self {
        let seen_at = move |mut request: Request, next: Next| async move {
            request.extensions_mut().insert(ConnectInfo::<SocketAddr>(address.parse().unwrap()));
            next.run(request).await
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
}

async fn pairing_code(h: &Harness) -> String {
    h.send(Method::POST, "/api/pair", json!({})).await["code"].as_str().unwrap().to_string()
}

/// A login is a paired device: listed, revocable, kept where only the user reads it, and shown nowhere. Without one no
/// command falls back to a key or a repository
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cli_of_another_machine_logs_in() {
    let repo = numpy_project();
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
