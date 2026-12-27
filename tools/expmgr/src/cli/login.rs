//! `expmgr login` and `logout`: the CLI on another machine than the server is a paired device. Its session secret lies
//! in the user's configuration directory (`logins.json`, one entry per server) and is shown nowhere. Next to the server
//! no login is needed: there the repository's `cli-key` counts (auth.rs)

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ureq::http::Uri;

use crate::{files, settings};

/// `http://host:port`, as logins are stored under
fn normal(url: &str) -> Result<String> {
    let uri: Uri = url.trim().trim_end_matches('/').parse().with_context(|| format!("{url} is not a URL"))?;
    let scheme = uri.scheme_str().filter(|s| ["http", "https"].contains(s));
    match (scheme, uri.authority()) {
        (Some(scheme), Some(a)) if !a.as_str().contains('@') && uri.path() == "/" => Ok(format!("{scheme}://{a}").to_lowercase()),
        _ => bail!("{url} is not the address of a server: give http://HOST:PORT or https://HOST"),
    }
}

/// Whether the URL is a loopback address: the server runs on this machine (or behind a tunnel, which needs a login)
pub fn is_local(url: &str) -> bool {
    let Ok(uri) = url.parse::<Uri>() else { return false };
    let host = uri.host().unwrap_or_default().trim_matches(['[', ']']);
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn how(base: &str) -> String {
    format!("make a code on the server's machine (expmgr pair, or its System page), then here: expmgr login {base}")
}

/// `$EXPMGR_CONFIG_DIR`, else `expmgr` in the user's configuration directory
fn file() -> Result<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let user = || match cfg!(windows) {
        true => var("APPDATA"),
        false => var("XDG_CONFIG_HOME").or_else(|| Some(files::home_dir()?.join(".config"))),
    };
    let dir = var("EXPMGR_CONFIG_DIR").or_else(|| Some(user()?.join("expmgr")));
    Ok(dir.context("no home directory: set EXPMGR_CONFIG_DIR")?.join("logins.json"))
}

/// The secrets by server
fn read() -> Result<BTreeMap<String, String>> {
    let path = file()?;
    let text = match std::fs::read_to_string(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "{}".into(),
        text => text.with_context(|| format!("read {}", path.display()))?,
    };
    // Without the parser's reason: it can quote a secret
    serde_json::from_str(&text).ok().with_context(|| format!("{} is damaged: delete it and log in again", path.display()))
}

/// Replace the file as a whole, by one that was never readable by others
fn write(logins: &BTreeMap<String, String>) -> Result<PathBuf> {
    let path = file()?;
    let dir = path.parent().context("a directory")?;
    files::create_private_dir(dir).with_context(|| format!("create {}", dir.display()))?;
    let new = path.with_extension(format!("{:016x}", rand::random::<u64>()));
    let written = files::create_private(&new).and_then(|mut f| f.write_all(serde_json::to_string(logins)?.as_bytes()));
    written.and_then(|()| std::fs::rename(&new, &path)).with_context(|| format!("write {}", path.display()))?;
    Ok(path)
}

fn given_token() -> Option<String> {
    std::env::var("EXPMGR_TOKEN").ok().filter(|t| !t.is_empty())
}

/// What a command presents to the server: `$EXPMGR_TOKEN`, the login for this URL, or next to the server its CLI key,
/// found through the repository `dir` is in
pub fn credential(url: &str, dir: &Path) -> Result<String> {
    if let Some(token) = given_token() {
        return Ok(token);
    }
    let base = normal(url)?;
    if let Some(secret) = read()?.remove(&base) {
        return Ok(secret);
    }
    ensure!(is_local(&base), "not logged in to {base}: {}", how(&base));
    let repo = settings::main_checkout(dir)
        .context("the key of a server on this machine is found through its repository: run this inside of it, or give --repo")?;
    let (settings, warning) = settings::Settings::for_client(&repo)?;
    if let Some(w) = warning {
        eprintln!("warning: {}", w.replace('\n', " "));
    }
    settings.cli_key()
}

/// How to go on after the server refused the credential for `url`; None if it was not a login's
pub fn refused(url: &str) -> Option<String> {
    let base = normal(url).ok()?;
    let login = !is_local(&base) || read().is_ok_and(|l| l.contains_key(&base));
    (login && given_token().is_none()).then(|| format!("the login to {base} has expired or was revoked; {}", how(&base)))
}

/// Redeem a pairing code as a browser does on the login page, and keep the session
pub fn login(url: &str, code: Option<String>) -> Result<()> {
    let base = normal(url)?;
    let code = match code {
        Some(code) => code,
        None => {
            eprint!("Pairing code (from `expmgr pair` on the server's machine): ");
            std::io::stdin().lines().next().context("no code given")??
        }
    };
    let host = std::process::Command::new("hostname").output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).max_redirects(0).build().into();
    let request = agent.post(&format!("{base}/login"));
    let request = request.header("User-Agent", format!("expmgr/{} ({})", env!("CARGO_PKG_VERSION"), host.unwrap_or_default()));
    let mut r = request.send_form([("code", code.trim()), ("next", "/")]).with_context(|| format!("no expmgr server answers at {base}"))?;
    let header = |name: &str| r.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
    let (location, cookie) = (header("location"), header("set-cookie"));
    if location.contains("failed=limit") {
        bail!("too many wrong codes were tried on this server: wait 10 minutes, then {}", how(&base));
    } else if location.contains("failed=") {
        bail!("the code is not valid (mistyped, expired or already used): {}", how(&base));
    }
    let secret = cookie.split(';').next().and_then(|c| c.split_once('=')).filter(|(name, _)| name.starts_with("expmgr_session"));
    let Some((_, secret)) = secret else {
        bail!("{base} did not log in ({}): {}", r.status(), r.body_mut().read_to_string().unwrap_or_default().chars().take(200).collect::<String>());
    };
    let mut logins = read()?;
    logins.insert(base.clone(), secret.to_string());
    let path = write(&logins)?;
    println!("logged in to {base} (kept in {}); use it with EXPMGR_URL={base} or --url", path.display());
    if base.starts_with("http://") && !is_local(&base) {
        eprintln!("note: over plain HTTP the network in between can read the login: use a VPN such as Tailscale, or an HTTPS proxy");
    }
    Ok(())
}

/// End the session and forget it here
pub fn logout(url: &str) -> Result<()> {
    let base = normal(url)?;
    let mut logins = read()?;
    let secret = logins.remove(&base).with_context(|| format!("not logged in to {base}"))?;
    write(&logins)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().max_redirects(0).build().into();
    match agent.get(&format!("{base}/logout")).header("Authorization", format!("Bearer {secret}")).call() {
        Ok(_) => println!("logged out of {base}"),
        Err(e) => eprintln!("forgotten here, but the server did not end the session ({e}): revoke it there (expmgr revoke)"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_server_is_known_by_its_address() {
        assert_eq!(normal("HTTP://Mac.local:8770/").unwrap(), "http://mac.local:8770");
        for bad in ["mac.local:8770", "ftp://mac", "http://user:pw@mac", "http://mac/login?code=A", ""] {
            assert!(normal(bad).is_err(), "{bad}");
        }
        for url in ["http://127.0.0.1:1", "http://localhost", "http://[::1]:1"] {
            assert!(is_local(url), "{url}");
        }
        for url in ["http://192.168.0.2:1", "http://127.example.org"] {
            assert!(!is_local(url), "{url}");
        }
    }
}
