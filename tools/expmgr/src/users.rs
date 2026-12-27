//! Who somebody is on a server that several people share: a name, given on the server's side when a device is paired
//! (auth.rs) or by a trusted proxy (api/access.rs). A name is no permission: whoever has a session may do everything.
//! The guard keeps people from ending or changing each other's experiments by accident, and gives way when forced

use anyhow::{Result, ensure};

use crate::db::Experiment;

/// An e-mail address fits: proxies name people by it
const NAME_MAX: usize = 254;

/// A user's name in its one spelling, in lower case (a proxy may send `Alice@Example.org`), or why it is none
pub fn user_name(text: &str) -> Result<String> {
    let valid = (1..=NAME_MAX).contains(&text.len())
        && text.starts_with(|c: char| c.is_ascii_alphanumeric())
        && text.chars().all(|c| c.is_ascii_alphanumeric() || "._+-@".contains(c));
    let shown: String = text.chars().take(40).collect();
    ensure!(valid, "{shown:?} is not a user name: at most {NAME_MAX} letters, digits and . _ + - @, the first a letter or a digit");
    Ok(text.to_ascii_lowercase())
}

/// Who asks for a change: the user of the session, if it names one, and whether they force it (`--force`, `force=1`)
#[derive(Clone, Debug)]
pub struct Actor {
    pub user: Option<String>,
    pub force: bool,
}

impl Actor {
    /// The server itself: the guard is for people
    pub const SERVER: Self = Self { user: None, force: true };

    /// The guard: refuse to `act` (such as "stop") on experiments of others, naming all their owners. Each change it
    /// covers asks this itself, under the lock (the database's, a busy mark) under which it then happens. An experiment
    /// without an owner is everybody's; a session without a name owns none
    pub fn may<'a>(&self, act: &str, experiments: impl IntoIterator<Item = &'a Experiment>) -> Result<()> {
        let others = experiments.into_iter().filter(|e| e.owner != self.user);
        let owned: Vec<String> = others.filter_map(|e| Some(format!("{} belongs to {}", e.name, e.owner.as_ref()?))).collect();
        if self.force || owned.is_empty() {
            return Ok(());
        }
        let you = self.user.as_ref().map_or("your login has no user name".into(), |u| format!("you are {u}"));
        Err(Owned(format!("{} ({you})\nto {act} anyway: --force (in the API ?force=1)", owned.join(", "))).into())
    }
}

/// Refused by the guard: the first line says whose it is, the second how to go on
#[derive(Debug)]
pub struct Owned(String);

impl std::fmt::Display for Owned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Owned {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_short_plain_text() {
        assert_eq!(user_name("Alice.B+lab@Example.org").unwrap(), "alice.b+lab@example.org");
        assert!(user_name(&"a".repeat(NAME_MAX)).is_ok());
        let long = "a".repeat(NAME_MAX + 1);
        for bad in ["", " ", " alice", "alice ", "alice, bob", "-a", "@a", "(null)", "<b>", "a\"b", "a/b", "a\nb", "älice", &long] {
            let err = user_name(bad).unwrap_err().to_string();
            assert!(err.contains("not a user name") && err.len() < 200, "{bad:?}: {err}");
        }
    }
}
