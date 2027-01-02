//! The host entries of the user's `~/.ssh/config`, for the choice when a host is added: their names, and the Colab
//! session an entry's ProxyCommand is for; and the paths of the keys an entry for a new host can name. Nothing else
//! of the file is answered (addresses and users stay ssh's), and no private key is read. Entries of an `Include` are not
//! listed; their names can be typed.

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
    let mut proxied = false;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (key, value) = line.split_once(|c: char| c.is_whitespace() || c == '=').unwrap_or((line, ""));
        let value = value.trim_start_matches(|c: char| c.is_whitespace() || c == '=');
        match key.to_ascii_lowercase().as_str() {
            "host" => {
                block.clear();
                proxied = false;
                for alias in value.split_whitespace().map(|a| a.trim_matches('"')).filter(|a| crate::hosts::validate_alias(a).is_ok()) {
                    if !found.iter().any(|e| e.alias == alias) {
                        block.push(found.len());
                        found.push(Entry { alias: alias.into(), colab_session: None });
                    }
                }
            }
            "match" => block.clear(),
            "proxycommand" => {
                // The first one counts, as in ssh
                if !proxied {
                    for i in &block {
                        found[*i].colab_session = colab_session(value);
                    }
                }
                proxied = true;
            }
            _ => {}
        }
    }
    found
}

/// A key pair an ssh entry can name
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Key {
    /// `~/.ssh/NAME`, the private file
    pub path: String,
    /// Colab accepts it (Ed25519 and ECDSA; its server refuses RSA)
    pub colab: bool,
}

/// The key pairs beside the configuration and in the directories there, by name: a `NAME.pub` with its private file. Only
/// the type in the public file is read
pub fn keys(path: &Path) -> Vec<Key> {
    let Some(home) = path.parent() else { return vec![] };
    let list = |dir: &Path| std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path()).collect::<Vec<_>>();
    let mut files = list(home);
    files.extend(files.clone().iter().filter(|p| p.is_dir()).flat_map(|d| list(d)));
    let mut keys: Vec<Key> = files
        .iter()
        .filter(|p| p.extension().is_some_and(|e| e == "pub") && p.with_extension("").is_file())
        .filter_map(|p| {
            let public = std::fs::read_to_string(p).ok()?;
            let colab = public.starts_with("ssh-ed25519 ") || public.starts_with("ecdsa-sha2-nistp");
            let name = crate::files::rel_slash(&p.with_extension(""), home);
            let known = colab || ["ssh-", "sk-"].iter().any(|kind| public.starts_with(kind));
            (known && crate::ssh::is_plain_path(&name)).then(|| Key { path: format!("~/.ssh/{name}"), colab })
        })
        .collect();
    keys.sort_by(|a, b| a.path.cmp(&b.path));
    keys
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
                    host=c1\n\tProxyCommand ~/.local/bin/colab ssh --proxy-mode -s pf1 -i ~/.ssh/k.pub\n  ProxyCommand colab ssh -s second\n\
                    Host c2\n  proxycommand /x/colab-proxy-guard pf2 ~/.ssh/k.pub\nHost !no jump?\n\
                    Host via\n  ProxyCommand ssh -W %h:%p gpu1\nMatch host gpu1\n  ProxyCommand colab ssh -s no\nHost c1\n  User root\n";
        let e = |alias: &str, s: Option<&str>| Entry { alias: alias.into(), colab_session: s.map(str::to_string) };
        assert_eq!(parse(text), [e("gpu1", None), e("gpu2", None), e("c1", Some("pf1")), e("c2", Some("pf2")), e("via", None)]);
    }

    #[test]
    fn the_keys_listed_are_pairs_and_say_what_colab_accepts() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("gcp")).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        for (name, kind) in [("work", "ssh-ed25519"), ("gcp/vm", "ecdsa-sha2-nistp256"), ("id_rsa", "ssh-rsa"), ("other", "certificate")] {
            write(name, "");
            write(&format!("{name}.pub"), &format!("{kind} AAAA me@mac"));
        }
        write("public-only.pub", "ssh-ed25519 AAAA me@mac");
        write("private-only", "");
        let key = |path: &str, colab| Key { path: path.into(), colab };
        assert_eq!(keys(&dir.path().join("config")), [key("~/.ssh/gcp/vm", true), key("~/.ssh/id_rsa", false), key("~/.ssh/work", true)]);
        assert!(keys(&dir.path().join("none/config")).is_empty());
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
