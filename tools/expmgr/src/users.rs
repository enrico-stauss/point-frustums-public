//! Who somebody is on a server that several people share: a name, given on the server's side when a device is paired
//! (auth.rs) or by a trusted proxy (api/access.rs). A name is no permission: whoever has a session may do everything.

use anyhow::{Result, ensure};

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
