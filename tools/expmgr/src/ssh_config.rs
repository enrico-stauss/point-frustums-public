//! The host entries of the user's `~/.ssh/config`, for the choice when a host is added: their names, and the Colab
//! session an entry's ProxyCommand is for; and the path of a key that an entry for a new Colab host can name. Nothing else
//! of the file is answered (addresses and users stay ssh's), and no key is read. Entries of an `Include` are not listed; their names can be typed.

use std::path::Path;

use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Entry {
    pub alias: String,
    /// The session a Colab entry connects to
    pub colab_session: Option<String>,
}

/// The entries of the file in its order, without patterns (`*`, `?`, `!`) and names a host cannot have; none if there is
/// no file
pub fn entries(path: &Path) -> Vec<Entry> {
    std::fs::read_to_string(path).map(|text| parse(&text)).unwrap_or_default()
}

fn parse(text: &str) -> Vec<Entry> {
    let mut found: Vec<Entry> = vec![];
    // The entries of the block being read
    let mut block: Vec<usize> = vec![];
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (key, value) = line.split_once(|c: char| c.is_whitespace() || c == '=').unwrap_or((line, ""));
        let value = value.trim_start_matches(|c: char| c.is_whitespace() || c == '=');
        match key.to_ascii_lowercase().as_str() {
            "host" => {
                block.clear();
                for alias in value.split_whitespace().map(|a| a.trim_matches('"')).filter(|a| crate::hosts::validate_alias(a).is_ok()) {
                    if !found.iter().any(|e| e.alias == alias) {
                        block.push(found.len());
                        found.push(Entry { alias: alias.into(), colab_session: None });
                    }
                }
            }
            "match" => block.clear(),
            "proxycommand" => {
                for i in &block {
                    found[*i].colab_session = colab_session(value);
                }
            }
            _ => {}
        }
    }
    found
}

/// The path of a key pair for a new Colab entry, `~/.ssh/...`: the one an existing Colab entry names, else a usual name;
/// only one whose private and public file exist beside the configuration. None if there is none
pub fn colab_key(path: &Path) -> Option<String> {
    let dir = path.parent()?;
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let named = parse(&text).into_iter().filter(|e| e.colab_session.is_some()).filter_map(|e| identity(&text, &e.alias));
    let usual = ["id_ed25519", "id_ecdsa", "id_rsa"].map(str::to_string);
    let pair = |name: &String| dir.join(name).is_file() && dir.join(format!("{name}.pub")).is_file();
    named.chain(usual).find(pair).map(|name| format!("~/.ssh/{name}"))
}

/// The file name of the `IdentityFile ~/.ssh/NAME` in the block of `alias`
fn identity(text: &str, alias: &str) -> Option<String> {
    let mut within = false;
    for line in text.lines().map(str::trim) {
        let mut words = line.split(|c: char| c.is_whitespace() || c == '=').filter(|w| !w.is_empty()).map(|w| w.trim_matches('"'));
        match words.next().unwrap_or_default().to_ascii_lowercase().as_str() {
            "host" => within = words.any(|w| w == alias),
            "match" => within = false,
            "identityfile" if within => {
                return words.next()?.rsplit_once("/.ssh/").map(|(_, name)| name.to_string()).filter(|n| !n.contains('/') && crate::ssh::is_plain_path(n));
            }
            _ => {}
        }
    }
    None
}

/// The session of a ProxyCommand that runs the Colab CLI (`colab ssh --proxy-mode -s NAME ...`) or a wrapper of it with
/// `colab` in its name (`-s NAME`, or NAME as its first argument)
fn colab_session(command: &str) -> Option<String> {
    let words: Vec<&str> = command.split_whitespace().map(|w| w.trim_matches(['"', '\''])).collect();
    let at = words.iter().position(|w| w.rsplit('/').next().is_some_and(|program| program.contains("colab")))?;
    let args = &words[at + 1..];
    let named = args.iter().position(|a| *a == "-s" || *a == "--session").and_then(|i| args.get(i + 1));
    let first = args.first().filter(|a| !a.starts_with('-') && **a != "ssh");
    named.or(first).map(|s| s.to_string())
}

/// An error if the ssh entry `alias` is for another session than `session`: expmgr would look after one runtime while ssh
/// connects to (and creates) the other
pub fn check_session(path: &Path, alias: &str, session: &str) -> Result<()> {
    let named = entries(path).into_iter().find(|e| e.alias == alias).and_then(|e| e.colab_session);
    if let Some(other) = named {
        ensure!(
            other == session,
            "the entry {alias} in {} connects to the colab session {other}, not {session}: use {other} here, or change the entry",
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_with_their_colab_session() {
        let text = "# mine\nHost *\n  ServerAliveInterval 30\nHost gpu1 gpu2\n  HostName 192.0.2.1\n  User me\n\
                    host=c1\n\tProxyCommand ~/.local/bin/colab ssh --proxy-mode -s pf1 -i ~/.ssh/k.pub\n\
                    Host c2\n  proxycommand /x/colab-proxy-guard pf2 ~/.ssh/k.pub\nHost !no jump?\n\
                    Host via\n  ProxyCommand ssh -W %h:%p gpu1\nMatch host gpu1\n  ProxyCommand colab ssh -s no\nHost c1\n  User root\n";
        let e = |alias: &str, s: Option<&str>| Entry { alias: alias.into(), colab_session: s.map(str::to_string) };
        assert_eq!(parse(text), [e("gpu1", None), e("gpu2", None), e("c1", Some("pf1")), e("c2", Some("pf2")), e("via", None)]);
    }

    /// The key suggested exists: that of a Colab entry first, else a usual one with both files
    #[test]
    fn the_suggested_key_exists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        let key = |name: &str| {
            std::fs::write(dir.path().join(name), "").unwrap();
            std::fs::write(dir.path().join(format!("{name}.pub")), "").unwrap();
        };
        std::fs::write(dir.path().join("id_ed25519"), "").unwrap();
        assert_eq!(colab_key(&path), None, "no public file");
        key("id_rsa");
        assert_eq!(colab_key(&path).as_deref(), Some("~/.ssh/id_rsa"));
        let text = "Host g\n  IdentityFile ~/.ssh/other\nHost c0\n  ProxyCommand colab ssh -s a\n  IdentityFile ~/.ssh/gone\n\
                    Host c1\n  ProxyCommand colab ssh -s b\n  IdentityFile ~/.ssh/mine\n";
        std::fs::write(&path, text).unwrap();
        key("other");
        key("mine");
        assert_eq!(colab_key(&path).as_deref(), Some("~/.ssh/mine"));
    }

    #[test]
    fn an_entry_for_another_session_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        std::fs::write(&path, "Host c1\n  ProxyCommand colab ssh --proxy-mode -s pf1\nHost g\n").unwrap();
        assert!(check_session(&path, "c1", "pf1").is_ok() && check_session(&path, "g", "x").is_ok() && check_session(&path, "new", "x").is_ok());
        let why = check_session(&path, "c1", "pf2").unwrap_err().to_string();
        assert!(why.contains("connects to the colab session pf1, not pf2"), "{why}");
        assert!(entries(&dir.path().join("none")).is_empty());
    }
}
