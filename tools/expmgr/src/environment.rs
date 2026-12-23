//! The environment a run trained in (store meta `environment`, written by the launcher: python/expmgr/environment.py),
//! and what two of them differ in

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::db::Experiment;
use crate::metrics;

#[derive(Deserialize, Debug)]
pub struct Environment {
    python: String,
    platform: String,
    lock_sha256: Option<String>,
    /// The packages a difference names first, as the launcher of the framework names them
    key_packages: Vec<String>,
    packages: BTreeMap<String, String>,
}

/// A version that differs; None: not installed
#[derive(Serialize, Debug, PartialEq)]
pub struct Change {
    name: String,
    from: Option<String>,
    to: Option<String>,
}

/// The record in a run's meta; None if the run has none (or one this version cannot read): not recorded
pub fn parse(meta: Option<&Value>) -> Option<Environment> {
    Environment::deserialize(meta?).ok()
}

pub fn of(e: &Experiment) -> Option<Environment> {
    let path = e.metrics_db.as_deref().map(Path::new).filter(|p| p.exists())?;
    let conn = metrics::open_readonly(path).ok()?;
    parse(metrics::meta_key(&conn, "environment").ok()?.as_ref())
}

/// What differs, the most telling first: python, platform, the key packages, then changed, added and removed ones. The
/// lock is left out: it belongs to the code, and another lock does not change what is installed. The launcher finds the
/// changes of a resume by the same rule (tests/data/environment_changes.json holds the two together)
pub fn changes(from: &Environment, to: &Environment) -> Vec<Change> {
    let row = |name: &str, a: Option<&String>, b: Option<&String>| {
        Change { name: name.into(), from: a.cloned(), to: b.cloned() }
    };
    let mut rows = vec![
        row("python", Some(&from.python), Some(&to.python)),
        row("platform", Some(&from.platform), Some(&to.platform)),
    ];
    let mut names: Vec<&String> = from.packages.keys().chain(to.packages.keys()).collect();
    names.sort_by_key(|n| {
        let key = to.key_packages.iter().chain(&from.key_packages).position(|k| k == *n);
        let group = match (key, from.packages.contains_key(*n), to.packages.contains_key(*n)) {
            (Some(_), ..) => 0,
            (None, true, true) => 1,
            (None, false, _) => 2,
            (None, true, false) => 3,
        };
        (group, key, *n)
    });
    names.dedup();
    rows.extend(names.into_iter().map(|n| row(n, from.packages.get(n), to.packages.get(n))));
    rows.retain(|c| c.from != c.to);
    rows
}

/// An environment as shown: the packages only as a count and the key ones, and its `changes` from another run's
/// (`against`; null changes: that run's is not recorded)
pub fn view(env: &Environment, against: Option<(&str, Option<&Environment>)>) -> Value {
    let key: BTreeMap<_, _> = env.key_packages.iter().map(|k| (k, env.packages.get(k))).collect();
    json!({
        "python": env.python,
        "platform": env.platform,
        "key_packages": key,
        "lock_sha256": env.lock_sha256,
        "packages": env.packages.len(),
        "against": against.map(|(name, _)| name),
        "changes": against.and_then(|(_, other)| other).map(|other| changes(other, env)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_match_the_shared_cases() {
        let cases: Vec<Value> = serde_json::from_str(include_str!("../tests/data/environment_changes.json")).unwrap();
        for case in &cases {
            let (from, to) = (parse(case.get("from")).unwrap(), parse(case.get("to")).unwrap());
            assert_eq!(json!(changes(&from, &to)), case["changes"], "{}", case["what"]);
        }
    }

    #[test]
    fn a_missing_or_foreign_record_is_not_recorded() {
        assert!(parse(None).is_none());
        assert!(parse(Some(&json!({"python": "3.14.0"}))).is_none());
    }
}
