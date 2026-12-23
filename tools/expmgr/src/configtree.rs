//! The config as a tree, compared with another config: every node carries its status (same, changed, added,
//! removed) and the number of differing leaves below it, for the foldable config viewer.
//!
//! Node paths (`trainer.callbacks[2].init_args.monitor`) are the keys of the parameter descriptions (see
//! python/expmgr/configdocs.py). Lists of `class_path` entries (callbacks, loggers, augmentations) are matched by class
//! (the k-th entry of a class with the k-th of the same class), so inserting an entry does not mark the following ones
//! as changed. Several configs are compared side by side as a table of the keys that differ (`table`).

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value as Json;
use serde_yaml::Value as Yaml;

#[derive(Serialize, Debug, Clone)]
pub struct Node {
    /// The key (or `[i]` / `[i] ClassName` in lists)
    pub k: String,
    /// The path (`a.b[1].c`)
    pub p: String,
    /// map | seq | val
    pub t: &'static str,
    /// The value of this config (leaves)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v: Option<Json>,
    /// The value of the other config (leaves that differ)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub o: Option<Json>,
    /// same | changed | added | removed
    pub s: &'static str,
    /// The number of differing leaves at and below this node
    pub n: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub c: Vec<Node>,
}

pub fn parse(text: &str) -> Result<Yaml> {
    let value: Yaml = serde_yaml::from_str(text).context("the config is not valid YAML")?;
    Ok(value)
}

/// Output locations differ between any two runs by construction: they are not counted as differences
const OUTPUT_KEYS: [&str; 3] = ["default_root_dir", "save_dir", "dirpath"];

fn json(y: &Yaml) -> Json {
    serde_json::to_value(y).unwrap_or(Json::Null)
}

fn equal(a: &Yaml, b: &Yaml) -> bool {
    match (a, b) {
        (Yaml::Number(x), Yaml::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn kind(y: &Yaml) -> &'static str {
    match y {
        Yaml::Mapping(_) => "map",
        Yaml::Sequence(_) => "seq",
        _ => "val",
    }
}

fn key_str(k: &Yaml) -> String {
    match k {
        Yaml::String(s) => s.clone(),
        other => serde_yaml::to_string(other).unwrap_or_default().trim().to_string(),
    }
}

fn class_of(y: &Yaml) -> Option<String> {
    y.as_mapping()?.get("class_path")?.as_str().map(str::to_string)
}

fn short_class(path: &str) -> &str {
    path.rsplit('.').next().unwrap_or(path)
}

/// The tree of `this`, compared with `other` (None: no comparison, everything is `same`)
pub fn tree(this: &Yaml, other: Option<&Yaml>) -> Node {
    build("", "", Some(this), other, other.is_some())
}

/// `compare`: whether there is another config at all (a missing side is then added/removed, else ignored)
fn build(key: &str, path: &str, this: Option<&Yaml>, other: Option<&Yaml>, compare: bool) -> Node {
    let status = match (this, other) {
        (Some(_), None) if compare => "added",
        (None, Some(_)) => "removed",
        _ => "same",
    };
    let main = this.or(other).expect("one side exists");
    let mut node = Node { k: key.into(), p: path.into(), t: kind(main), v: None, o: None, s: status, n: 0, c: vec![] };
    let other_side = if compare { other } else { None };
    match (this, other_side) {
        (Some(Yaml::Mapping(a)), b) if b.is_none_or(|b| b.is_mapping()) || !compare => {
            let b = b.and_then(Yaml::as_mapping);
            let mut keys: Vec<&Yaml> = a.keys().collect();
            if let Some(b) = b {
                keys.extend(b.keys().filter(|k| !a.contains_key(*k)));
            }
            for k in keys {
                let ks = key_str(k);
                let p = if path.is_empty() { ks.clone() } else { format!("{path}.{ks}") };
                let child = build(&ks, &p, a.get(k), b.and_then(|b| b.get(k)), compare && b.is_some());
                node.n += child.n;
                node.c.push(child);
            }
        }
        (Some(Yaml::Sequence(a)), b) if b.is_none_or(|b| b.is_sequence()) || !compare => {
            let b = b.and_then(Yaml::as_sequence);
            for (k, label, x, y, index) in pair_sequences(a, b) {
                let p = format!("{path}[{index}]");
                let child = build(&label, &p, x, y, compare && b.is_some());
                let _ = k;
                node.n += child.n;
                node.c.push(child);
            }
        }
        (None, Some(o)) => {
            // Removed subtree: show it from the other side
            node = build(key, path, Some(o), None, false);
            mark(&mut node, "removed");
        }
        (Some(a), Some(b)) if kind(a) != "val" || kind(b) != "val" => {
            // Structure changed (e.g. a value became a mapping): one changed leaf
            node.t = "val";
            node.v = Some(json(a));
            node.o = Some(json(b));
            node.s = "changed";
            node.n = 1;
        }
        (Some(a), b) => {
            node.v = Some(json(a));
            if let Some(b) = b {
                if !equal(a, b) && !OUTPUT_KEYS.contains(&key) {
                    node.o = Some(json(b));
                    node.s = "changed";
                    node.n = 1;
                }
            }
        }
        (None, None) => {}
    }
    if node.s == "added" && node.n == 0 {
        mark(&mut node, "added");
    }
    node
}

/// The differing leaves of a compared tree: (path, status, value of the other config, value of this one)
pub fn differences(node: &Node) -> Vec<(String, &'static str, Option<Json>, Option<Json>)> {
    if node.n == 0 {
        return vec![];
    }
    if node.c.is_empty() {
        return vec![(node.p.clone(), node.s, node.o.clone(), node.v.clone())];
    }
    node.c.iter().flat_map(differences).collect()
}

/// Mark a whole subtree (added or removed); every leaf counts as one difference
fn mark(node: &mut Node, status: &'static str) {
    node.s = status;
    if node.c.is_empty() {
        node.n = 1;
        if status == "removed" {
            node.o = node.v.take();
        }
        return;
    }
    node.n = 0;
    for c in &mut node.c {
        mark(c, status);
        node.n += c.n;
    }
}

/// A key that differs between several configs, with its value per config (by name; a config without the key is absent)
#[derive(Serialize, Debug)]
pub struct Row {
    pub path: String,
    pub values: BTreeMap<String, Json>,
}

/// The keys in which these configs differ, in the order of the first config that has them. Unlike `tree` it has no
/// side to compare with, so a list entry with a `class_path` is named by its class: `callbacks[EMA].init_args.decay`
pub fn table(configs: &[(String, Yaml)]) -> Vec<Row> {
    let sides: Vec<_> = configs.iter().map(|(name, config)| (name.as_str(), config)).collect();
    let mut rows = vec![];
    collect_rows("", "", &sides, configs.len(), &mut rows);
    rows
}

/// `sides`: the configs that have this node (of `n` in all)
fn collect_rows(key: &str, path: &str, sides: &[(&str, &Yaml)], n: usize, rows: &mut Vec<Row>) {
    let everywhere = sides.len() == n;
    if everywhere && (OUTPUT_KEYS.contains(&key) || sides.iter().all(|(_, y)| equal(y, sides[0].1))) {
        return;
    }
    let same_kind = sides.iter().all(|(_, y)| kind(y) == kind(sides[0].1));
    let by_class = sides.iter().flat_map(|(_, y)| y.as_sequence().into_iter().flatten()).all(|x| class_of(x).is_some());
    let mut children: Vec<(String, Vec<(&str, &Yaml)>)> = vec![];
    for (name, y) in sides.iter().filter(|_| same_kind) {
        for (label, child) in entries(y, by_class) {
            match children.iter_mut().find(|(l, _)| *l == label) {
                Some((_, holders)) => holders.push((*name, child)),
                None => children.push((label, vec![(*name, child)])),
            }
        }
    }
    if children.is_empty() {
        let values = sides.iter().map(|(name, y)| (name.to_string(), json(y))).collect();
        rows.push(Row { path: path.into(), values });
    }
    let list = sides[0].1.is_sequence();
    for (label, holders) in children {
        let p = match (list, path.is_empty()) {
            (true, _) => format!("{path}[{label}]"),
            (false, true) => label.clone(),
            (false, false) => format!("{path}.{label}"),
        };
        collect_rows(&label, &p, &holders, n, rows);
    }
}

/// The entries of a mapping by key, of a list by position or (`by_class`) by class, the second of a class as `EMA 2`
fn entries(y: &Yaml, by_class: bool) -> Vec<(String, &Yaml)> {
    if let Yaml::Mapping(m) = y {
        return m.iter().map(|(k, v)| (key_str(k), v)).collect();
    }
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut label = |i: usize, x: &Yaml| {
        let Some(class) = class_of(x).filter(|_| by_class) else { return i.to_string() };
        let class = short_class(&class).to_string();
        let nth = seen.entry(class.clone()).or_default();
        *nth += 1;
        if *nth == 1 { class } else { format!("{class} {nth}") }
    };
    y.as_sequence().into_iter().flatten().enumerate().map(|(i, x)| (label(i, x), x)).collect()
}

/// Pair list entries: entries with a class_path by class (k-th with k-th), others by position.
/// Returns (unused, label, this, other, index for the path)
type Pair<'a> = (usize, String, Option<&'a Yaml>, Option<&'a Yaml>, usize);

fn pair_sequences<'a>(a: &'a [Yaml], b: Option<&'a Vec<Yaml>>) -> Vec<Pair<'a>> {
    let by_class = a.iter().chain(b.into_iter().flatten()).all(|x| class_of(x).is_some()) && !a.is_empty();
    let mut out = vec![];
    match b {
        Some(b) if by_class => {
            let mut used = vec![false; b.len()];
            for (i, x) in a.iter().enumerate() {
                let class = class_of(x).unwrap();
                let j = (0..b.len()).find(|&j| !used[j] && class_of(&b[j]).as_deref() == Some(class.as_str()));
                if let Some(j) = j {
                    used[j] = true;
                }
                out.push((i, format!("[{i}] {}", short_class(&class)), Some(x), j.map(|j| &b[j]), i));
            }
            for (j, y) in b.iter().enumerate().filter(|(j, _)| !used[*j]) {
                let class = class_of(y).unwrap();
                out.push((j, format!("[–] {}", short_class(&class)), None, Some(y), j));
            }
        }
        _ => {
            let n = a.len().max(b.map_or(0, Vec::len));
            for i in 0..n {
                let x = a.get(i);
                let y = b.and_then(|b| b.get(i));
                let label = match x.or(y).and_then(class_of) {
                    Some(c) => format!("[{i}] {}", short_class(&c)),
                    None => format!("[{i}]"),
                };
                out.push((i, label, x, y, i));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(a: &str, b: Option<&str>) -> Node {
        let a = parse(a).unwrap();
        let b = b.map(|b| parse(b).unwrap());
        tree(&a, b.as_ref())
    }

    fn find<'a>(n: &'a Node, path: &str) -> &'a Node {
        if n.p == path {
            return n;
        }
        n.c.iter().find(|c| path == c.p || path.starts_with(&format!("{}.", c.p)) || path.starts_with(&format!("{}[", c.p)))
            .map(|c| find(c, path))
            .unwrap_or_else(|| panic!("no {path} under {}", n.p))
    }

    #[test]
    fn counts_and_statuses() {
        let n = t(
            "trainer:\n  max_epochs: 12\n  lr: 1.0\n  new: x\nmodel:\n  a: [1, 2]\n",
            Some("trainer:\n  max_epochs: 10\n  lr: 1\n  gone: y\nmodel:\n  a: [1, 3, 4]\n"),
        );
        assert_eq!(n.n, 5); // max_epochs, new, gone, a[1], a[2]
        assert_eq!(find(&n, "trainer").n, 3);
        let me = find(&n, "trainer.max_epochs");
        assert_eq!((me.s, me.v.clone(), me.o.clone()), ("changed", Some(12.into()), Some(10.into())));
        assert_eq!(find(&n, "trainer.lr").s, "same"); // 1.0 == 1
        assert_eq!(find(&n, "trainer.new").s, "added");
        let gone = find(&n, "trainer.gone");
        assert_eq!((gone.s, gone.o.clone()), ("removed", Some("y".into())));
        assert_eq!(find(&n, "model.a[2]").s, "removed");
        // Key order: this config's keys first, then the removed ones
        assert_eq!(find(&n, "trainer").c.iter().map(|c| c.k.as_str()).collect::<Vec<_>>(), ["max_epochs", "lr", "new", "gone"]);
    }

    #[test]
    fn class_lists_are_paired_by_class() {
        let a = "cb:\n- class_path: x.A\n- class_path: x.New\n- class_path: x.B\n  init_args: {m: 2}\n";
        let b = "cb:\n- class_path: x.A\n- class_path: x.B\n  init_args: {m: 1}\n- class_path: x.Old\n";
        let n = t(a, Some(b));
        let cb = find(&n, "cb");
        let labels: Vec<_> = cb.c.iter().map(|c| (c.k.as_str(), c.s, c.n)).collect();
        assert_eq!(labels, [("[0] A", "same", 0), ("[1] New", "added", 1), ("[2] B", "same", 1), ("[–] Old", "removed", 1)]);
        assert_eq!(find(&n, "cb[2].init_args.m").s, "changed");
    }

    /// The rows of a table as `path: value | value | -`
    fn rows(configs: &[&str]) -> Vec<String> {
        let configs: Vec<_> = configs.iter().enumerate().map(|(i, c)| (i.to_string(), parse(c).unwrap())).collect();
        let cell = |r: &Row, i: usize| r.values.get(&i.to_string()).map_or("-".into(), Json::to_string);
        let line = |r: &Row| (0..configs.len()).map(|i| cell(r, i)).collect::<Vec<_>>().join(" | ");
        table(&configs).iter().map(|r| format!("{}: {}", r.path, line(r))).collect()
    }

    #[test]
    fn a_table_has_the_keys_that_differ_between_any_two() {
        let a = "seed: 0\ntrainer: {default_root_dir: /a, lr: 1.0, max_epochs: 1}\n";
        let b = "seed: 0\ntrainer: {default_root_dir: /b, lr: 1, max_epochs: 1}\n";
        let c = "seed: 0\ntrainer: {default_root_dir: /c, lr: 1, max_epochs: 2, clip: null}\nnew: {x: [1, 2]}\n";
        assert_eq!(rows(&[a, b]), Vec::<String>::new());
        assert_eq!(
            rows(&[a, b, c]),
            ["trainer.max_epochs: 1 | 1 | 2", "trainer.clip: - | - | null", "new.x[0]: - | - | 1", "new.x[1]: - | - | 2"]
        );
        // One config, a changed structure, empty mappings and lists
        assert_eq!(rows(&[a]), Vec::<String>::new());
        assert_eq!(rows(&["a: 1", "a: {b: 1}", "a: {}"]), ["a: 1 | {\"b\":1} | {}"]);
        assert_eq!(rows(&["a: {}\nb: []", "a: {c: 1}"]), ["a.c: - | 1", "b: [] | -"]);
    }

    #[test]
    fn a_table_pairs_list_entries_by_class() {
        let a = "cb:\n- class_path: x.A\n- {class_path: x.B, init_args: {m: 1}}\n- {class_path: x.B, init_args: {m: 5}}\n";
        let b = "cb:\n- {class_path: x.B, init_args: {m: 2}}\n- {class_path: x.B, init_args: {m: 5}}\n- class_path: x.A\n";
        assert_eq!(rows(&[a, b]), ["cb[B].init_args.m: 1 | 2"]);
        assert_eq!(rows(&[a, "cb: []"])[2], "cb[B].init_args.m: 1 | -");
        assert_eq!(rows(&[a, "cb: []"])[3], "cb[B 2].class_path: \"x.B\" | -");
    }

    #[test]
    fn output_locations_are_not_differences() {
        let n = t("trainer:\n  default_root_dir: /a\n  max_epochs: 1\n", Some("trainer:\n  default_root_dir: /b\n  max_epochs: 2\n"));
        assert_eq!(n.n, 1);
        assert_eq!(find(&n, "trainer.default_root_dir").s, "same");
    }

    #[test]
    fn no_comparison_and_structure_changes() {
        let n = t("a:\n  b: 1\n", None);
        assert_eq!((n.n, find(&n, "a.b").s), (0, "same"));
        let n = t("a: 1\n", Some("a:\n  b: 1\n"));
        let a = find(&n, "a");
        assert_eq!((a.s, a.n, a.t), ("changed", 1, "val"));
        let n = t("a:\n  b: {c: 1, d: 2}\n", Some("a: {}\n"));
        assert_eq!((find(&n, "a.b").s, find(&n, "a.b").n), ("added", 2));
        assert!(parse("a: [").is_err());
    }
}
