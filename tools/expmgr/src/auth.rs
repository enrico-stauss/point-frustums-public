//! Authentication without stored secrets.
//!
//! - **Devices** (browsers) are paired: `expmgr pair` (or System → Pair a device, on this Mac) creates a one-time code
//!   that is valid for 10 minutes; redeeming it (the link/QR code, or typing it on the login page) creates a session
//!   for that device. Every device has its own session, listed and revocable on the System page; a session ends 90
//!   days after its last use.
//! - **The CLI** authenticates with a key in `<state>/cli-key` (readable by the user only; a client has to hold its
//!   credential). The key is only accepted from this machine, so it is worthless on the network.
//! - The server stores only SHA-256 hashes of session secrets, CLI key and pairing codes (secrets are 256 bit random,
//!   so a plain hash is enough; there is nothing to guess or to crack).
//! - Requests from other machines are only answered if they come from an allowed network (`serve --allow`).
//! - A session may belong to a **user** (users.rs): the name is bound to the pairing code on this machine (`expmgr pair
//!   --user`), or to the CLI key by `serve --user`. No request names its own user.

use std::collections::HashMap;
use std::net::IpAddr;
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, params};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::db::now;

/// A device session ends this long after its last use
pub const SESSION_SECS: f64 = 90.0 * 86400.0;
/// A pairing code is valid this long
pub const PAIRING_SECS: f64 = 600.0;
/// Failed code entries (of any code) within PAIRING_SECS before all pending codes are discarded
const MAX_FAILURES: usize = 20;
/// Unambiguous characters (no 0/O, 1/I/L)
const CODE_ALPHABET: &[u8] = b"ABCDEFGHJKMNPQRSTUVWXYZ23456789";

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    hash TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    created REAL NOT NULL,
    last_seen REAL NOT NULL,
    last_ip TEXT
);";

#[derive(Clone, Debug, Serialize)]
pub struct Session {
    /// Public id (a prefix of the hash), for listing and revoking
    pub id: String,
    /// device | cli
    pub kind: String,
    pub label: String,
    pub created: f64,
    pub last_seen: f64,
    pub last_ip: Option<String>,
    /// Whose it is; None: made without a name, or before there were users
    pub user: Option<String>,
}

impl Session {
    /// Of a request that a reverse proxy logged in: kept nowhere, the proxy says it anew each time
    pub fn of_proxy() -> Self {
        Self { id: String::new(), kind: "proxy".into(), label: String::new(), created: now(), last_seen: now(), last_ip: None, user: None }
    }
}

struct Pairing {
    hash: String,
    label: String,
    user: Option<String>,
    expires: f64,
}

pub struct Auth {
    conn: Mutex<Connection>,
    /// By hash
    sessions: Mutex<HashMap<String, Session>>,
    pairings: Mutex<Vec<Pairing>>,
    failures: Mutex<Vec<f64>>,
}

pub fn hash(secret: &str) -> String {
    hex(&Sha256::digest(secret.as_bytes()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn new_secret() -> String {
    hex(&rand::random::<[u8; 32]>())
}

fn new_code() -> String {
    let c: String = (0..10).map(|_| CODE_ALPHABET[rand::random_range(0..CODE_ALPHABET.len())] as char).collect();
    format!("{}-{}", &c[..5], &c[5..])
}

/// Codes are typed on phones: case, spaces and dashes do not matter
fn normalize_code(code: &str) -> String {
    code.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_uppercase()).collect()
}

/// "iPhone · Safari" from a User-Agent
pub fn device_label(user_agent: &str) -> String {
    let ua = user_agent;
    // `expmgr login`: "expmgr/<version> (<host name>)"
    if let Some((_, host)) = ua.strip_prefix("expmgr/").and_then(|rest| rest.split_once(" (")) {
        let host: String = host.chars().filter(|c| c.is_ascii_alphanumeric() || "-._".contains(*c)).take(40).collect();
        return format!("expmgr CLI · {host}");
    }
    let device = ["iPhone", "iPad", "Android", "Macintosh", "Windows", "Linux"]
        .into_iter()
        .find(|d| ua.contains(d))
        .map(|d| if d == "Macintosh" { "Mac" } else { d })
        .unwrap_or("Browser");
    let browser = if ua.contains("Firefox") || ua.contains("FxiOS") {
        "Firefox"
    } else if ua.contains("Edg") {
        "Edge"
    } else if ua.contains("Chrome") || ua.contains("CriOS") {
        "Chrome"
    } else if ua.contains("Safari") {
        "Safari"
    } else {
        ""
    };
    if browser.is_empty() { device.to_string() } else { format!("{device} · {browser}") }
}

impl Auth {
    /// A second connection to the central database, after `Db::open` checked its version and migrated it
    pub fn open(db_path: &Path) -> Result<Self> {
        let conn = Connection::open(db_path).with_context(|| format!("open {db_path:?}"))?;
        conn.pragma_update(None, "busy_timeout", 10000)?;
        conn.execute_batch(SCHEMA)?;
        let named = "SELECT COUNT(*) > 0 FROM pragma_table_info('sessions') WHERE name = 'user'";
        if !conn.query_row(named, [], |r| r.get::<_, bool>(0))? {
            conn.execute_batch("ALTER TABLE sessions ADD COLUMN user TEXT;")?;
        }
        conn.execute("DELETE FROM sessions WHERE kind = 'device' AND last_seen < ?", params![now() - SESSION_SECS])?;
        let sessions = {
            let mut stmt = conn.prepare("SELECT hash, id, kind, label, created, last_seen, last_ip, user FROM sessions")?;
            stmt.query_map([], |r| {
                let s = Session {
                    id: r.get(1)?,
                    kind: r.get(2)?,
                    label: r.get(3)?,
                    created: r.get(4)?,
                    last_seen: r.get(5)?,
                    last_ip: r.get(6)?,
                    user: r.get(7)?,
                };
                Ok((r.get::<_, String>(0)?, s))
            })?
            .collect::<rusqlite::Result<HashMap<_, _>>>()?
        };
        Ok(Self {
            conn: Mutex::new(conn),
            sessions: Mutex::new(sessions),
            pairings: Mutex::new(vec![]),
            failures: Mutex::new(vec![]),
        })
    }

    fn insert(&self, kind: &str, label: &str, user: Option<String>, ip: Option<&str>) -> Result<(String, Session)> {
        let secret = new_secret();
        let h = hash(&secret);
        let t = now();
        let s = Session {
            id: h[..12].to_string(),
            kind: kind.into(),
            label: label.into(),
            created: t,
            last_seen: t,
            last_ip: ip.map(str::to_string),
            user,
        };
        self.conn.lock().unwrap().execute(
            "INSERT INTO sessions (id, hash, kind, label, created, last_seen, last_ip, user) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            params![s.id, h, s.kind, s.label, s.created, s.last_seen, s.last_ip, s.user],
        )?;
        self.sessions.lock().unwrap().insert(h, s.clone());
        Ok((secret, s))
    }

    /// Make sure the CLI key in `path` is valid; create a new one (replacing any other) if not
    pub fn ensure_cli_key(&self, path: &Path) -> Result<()> {
        if let Ok(key) = std::fs::read_to_string(path) {
            if self.sessions.lock().unwrap().get(&hash(key.trim())).is_some_and(|s| s.kind == "cli") {
                return Ok(());
            }
        }
        self.conn.lock().unwrap().execute("DELETE FROM sessions WHERE kind = 'cli'", [])?;
        self.sessions.lock().unwrap().retain(|_, s| s.kind != "cli");
        let (key, _) = self.insert("cli", "expmgr CLI (this machine only)", None, None)?;
        let _ = std::fs::remove_file(path);
        let mut file = crate::files::create_private(path).with_context(|| format!("create {path:?}"))?;
        std::io::Write::write_all(&mut file, key.as_bytes())?;
        Ok(())
    }

    /// The user of the CLI key, as `serve --user` says at every start (None: nobody)
    pub fn name_cli_key(&self, user: Option<&str>) -> Result<()> {
        self.conn.lock().unwrap().execute("UPDATE sessions SET user = ? WHERE kind = 'cli'", [user])?;
        for s in self.sessions.lock().unwrap().values_mut().filter(|s| s.kind == "cli") {
            s.user = user.map(String::from);
        }
        Ok(())
    }

    /// The session of a presented secret (cookie or bearer). The CLI key is only accepted from this machine.
    pub fn check(&self, secret: &str, local: bool, ip: Option<&str>) -> Option<Session> {
        let h = hash(secret);
        let mut sessions = self.sessions.lock().unwrap();
        let s = sessions.get_mut(&h)?;
        if s.kind == "cli" && !local {
            return None;
        }
        let t = now();
        if s.kind == "device" && t - s.last_seen > SESSION_SECS {
            sessions.remove(&h);
            let _ = self.conn.lock().unwrap().execute("DELETE FROM sessions WHERE hash = ?", [&h]);
            return None;
        }
        // Remember the last use (not on every request)
        if t - s.last_seen > 300.0 || s.last_ip.as_deref() != ip {
            s.last_seen = t;
            s.last_ip = ip.map(str::to_string);
            let _ = self.conn.lock().unwrap().execute(
                "UPDATE sessions SET last_seen = ?, last_ip = ? WHERE hash = ?",
                params![t, s.last_ip, h],
            );
        }
        Some(s.clone())
    }

    /// A new one-time pairing code for a device of `user`: (code, expiry)
    pub fn pair(&self, label: &str, user: Option<String>) -> (String, f64) {
        let code = new_code();
        let expires = now() + PAIRING_SECS;
        let mut p = self.pairings.lock().unwrap();
        p.retain(|x| x.expires > now());
        p.push(Pairing { hash: hash(&normalize_code(&code)), label: label.trim().into(), user, expires });
        (code, expires)
    }

    /// Redeem a pairing code: the secret of a new device session
    pub fn redeem(&self, code: &str, user_agent: &str, ip: Option<&str>) -> Result<String> {
        let t = now();
        {
            let mut f = self.failures.lock().unwrap();
            f.retain(|x| t - x < PAIRING_SECS);
            if f.len() >= MAX_FAILURES {
                bail!("too many wrong codes: wait 10 minutes, then pair again");
            }
        }
        let h = hash(&normalize_code(code));
        let found = {
            let mut p = self.pairings.lock().unwrap();
            p.retain(|x| x.expires > t);
            p.iter().position(|x| x.hash == h).map(|i| p.remove(i))
        };
        let Some(pairing) = found else {
            let mut f = self.failures.lock().unwrap();
            f.push(t);
            if f.len() >= MAX_FAILURES {
                self.pairings.lock().unwrap().clear();
            }
            bail!("the code is not valid (mistyped, expired or already used)");
        };
        let label = if pairing.label.is_empty() { device_label(user_agent) } else { pairing.label };
        Ok(self.insert("device", &label, pairing.user, ip)?.0)
    }

    /// All sessions, most recently used first
    pub fn list(&self) -> Vec<Session> {
        let mut v: Vec<Session> = self.sessions.lock().unwrap().values().cloned().collect();
        v.sort_by(|a, b| b.last_seen.total_cmp(&a.last_seen));
        v
    }

    /// End a device session by its id
    pub fn revoke(&self, id: &str) -> Result<()> {
        let mut sessions = self.sessions.lock().unwrap();
        let Some((h, s)) = sessions.iter().find(|(_, s)| s.id == id).map(|(h, s)| (h.clone(), s.clone())) else {
            bail!("no session {id}");
        };
        if s.kind == "cli" {
            bail!("the CLI key is not revoked here: delete <state>/cli-key and restart the server to replace it");
        }
        sessions.remove(&h);
        self.conn.lock().unwrap().execute("DELETE FROM sessions WHERE hash = ?", [&h])?;
        Ok(())
    }

    /// End the session of a secret (logout)
    pub fn end(&self, secret: &str) {
        let h = hash(secret);
        if self.sessions.lock().unwrap().get(&h).is_some_and(|s| s.kind == "device") {
            self.sessions.lock().unwrap().remove(&h);
            let _ = self.conn.lock().unwrap().execute("DELETE FROM sessions WHERE hash = ?", [&h]);
        }
    }
}

/// A network (`192.168.178.0/24`, or a single address) whose machines may connect
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    addr: IpAddr,
    prefix: u8,
}

impl FromStr for Net {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let (a, p) = s.split_once('/').unwrap_or((s, ""));
        let addr: IpAddr = a.trim().parse().with_context(|| format!("not an IP address: {a}"))?;
        let max = if addr.is_ipv4() { 32 } else { 128 };
        let prefix = if p.is_empty() { max } else { p.trim().parse().with_context(|| format!("not a prefix length: {p}"))? };
        if prefix > max {
            bail!("prefix /{prefix} is too long for {addr}");
        }
        Ok(Self { addr, prefix })
    }
}

impl std::fmt::Display for Net {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.addr, self.prefix)
    }
}

impl Net {
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (self.addr, ip.to_canonical()) {
            (IpAddr::V4(n), IpAddr::V4(a)) => {
                let mask = if self.prefix == 0 { 0 } else { u32::MAX << (32 - self.prefix) };
                u32::from(n) & mask == u32::from(a) & mask
            }
            (IpAddr::V6(n), IpAddr::V6(a)) => {
                let mask = if self.prefix == 0 { 0 } else { u128::MAX << (128 - self.prefix) };
                u128::from(n) & mask == u128::from(a) & mask
            }
            _ => false,
        }
    }
}

/// The address of this machine in the network of the default route (where other devices reach it)
pub fn primary_ip() -> Option<IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    // connect() on UDP sends nothing; it only selects the route and thereby the local address
    socket.connect("192.0.2.1:9").ok()?;
    socket.local_addr().ok().map(|a| a.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
}

/// The QR code of a text as SVG (for the UI) and as text with half blocks (for the terminal)
pub fn qr(text: &str) -> Result<(String, String)> {
    use qrcode::render::{svg, unicode};
    let code = qrcode::QrCode::new(text.as_bytes())?;
    let svg = code.render::<svg::Color>().min_dimensions(200, 200).quiet_zone(true).build();
    let term = code.render::<unicode::Dense1x2>().dark_color(unicode::Dense1x2::Light).light_color(unicode::Dense1x2::Dark).build();
    Ok((svg, term))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth() -> (tempfile::TempDir, Auth) {
        let dir = tempfile::tempdir().unwrap();
        let a = Auth::open(&dir.path().join("x.db")).unwrap();
        (dir, a)
    }

    #[test]
    fn pairing_is_one_time_and_stores_no_secrets() {
        let (dir, a) = auth();
        let (code, _) = a.pair("", None);
        let secret = a.redeem(&code.to_lowercase().replace('-', " "), "Mozilla/5.0 (iPhone; …) Safari/604.1", Some("192.168.178.20")).unwrap();
        assert!(a.redeem(&code, "", None).is_err(), "a code works once");
        let (late, _) = a.pair("", None);
        a.pairings.lock().unwrap()[0].expires = now();
        assert!(a.redeem(&late, "", None).is_err(), "it has expired");
        let s = a.check(&secret, false, Some("192.168.178.20")).unwrap();
        assert_eq!((s.kind.as_str(), s.label.as_str()), ("device", "iPhone · Safari"));
        assert!(a.check("wrong", true, None).is_none());
        // Neither the session secret nor the code is in the database
        drop(a);
        let raw = std::fs::read(dir.path().join("x.db")).unwrap();
        let raw = String::from_utf8_lossy(&raw);
        assert!(!raw.contains(&secret) && !raw.contains(&normalize_code(&code)));
        // Sessions survive a restart; revoking ends them
        let a = Auth::open(&dir.path().join("x.db")).unwrap();
        let s = a.check(&secret, false, None).unwrap();
        a.revoke(&s.id).unwrap();
        assert!(a.check(&secret, false, None).is_none());
    }

    #[test]
    fn cli_key_only_locally() {
        let (dir, a) = auth();
        let path = dir.path().join("cli-key");
        a.ensure_cli_key(&path).unwrap();
        let key = std::fs::read_to_string(&path).unwrap();
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&path).unwrap().permissions()) & 0o777, 0o600);
        assert!(a.check(&key, true, None).is_some());
        assert!(a.check(&key, false, Some("192.168.178.20")).is_none());
        a.ensure_cli_key(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), key, "a valid key is kept");
        assert!(a.revoke(&a.list()[0].id).is_err());
    }

    /// A database from before users: its sessions go on without a name, and the older server can use it again
    #[test]
    fn sessions_from_before_users_name_nobody() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.db");
        let add = "INSERT INTO sessions (id, hash, kind, label, created, last_seen) VALUES (?, ?, 'device', 'phone', 1, ?)";
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        conn.execute(add, params!["old", hash("old"), now()]).unwrap();
        let a = Auth::open(&path).unwrap();
        let (code, _) = a.pair("", Some("alice".into()));
        let secret = a.redeem(&code, "", None).unwrap();
        conn.execute(add, params!["older server", hash("older server"), now()]).unwrap();
        drop(a);
        let a = Auth::open(&path).unwrap();
        let user = |secret: &str| a.check(secret, false, None).expect("a session").user;
        assert_eq!((user("old"), user("older server"), user(&secret).as_deref()), (None, None, Some("alice")));
    }

    #[test]
    fn wrong_codes_are_limited() {
        let (_dir, a) = auth();
        let (code, _) = a.pair("phone", None);
        for _ in 0..MAX_FAILURES {
            assert!(a.redeem("AAAAA-AAAAA", "", None).is_err());
        }
        assert!(a.redeem(&code, "", None).is_err(), "pending codes are discarded after too many failures");
    }

    #[test]
    fn networks() {
        let n: Net = "192.168.178.0/24".parse().unwrap();
        assert!(n.contains("192.168.178.201".parse().unwrap()));
        assert!(n.contains("::ffff:192.168.178.3".parse().unwrap()));
        assert!(!n.contains("192.168.179.3".parse().unwrap()));
        assert!("10.0.0.1".parse::<Net>().unwrap().contains("10.0.0.1".parse().unwrap()));
        assert!("10.0.0.0/33".parse::<Net>().is_err());
        assert!("fd00::/8".parse::<Net>().unwrap().contains("fd12::1".parse().unwrap()));
    }
}
