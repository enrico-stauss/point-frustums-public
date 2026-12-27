//! The formats of a config file, by its extension: JSON, TOML and, for every other one, YAML. All are read as the same
//! value (configtree.rs), and the keys that expmgr sets (`[adapter]`: output_keys, path_keys, stream) are set in the
//! text itself, so that comments, order and layout of the file stay.

use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result};
use serde_yaml::Value;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Yaml,
    Json,
    Toml,
}

impl Format {
    pub fn of(path: impl AsRef<Path>) -> Self {
        match path.as_ref().extension().and_then(|x| x.to_str()) {
            Some("json") => Self::Json,
            Some("toml") => Self::Toml,
            _ => Self::Yaml,
        }
    }

    /// The extension of a file that expmgr writes in this format
    pub fn extension(self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Json => "json",
            Self::Toml => "toml",
        }
    }

    pub fn parse(self, text: &str) -> Result<Value> {
        match self {
            Self::Yaml => serde_yaml::from_str(text).context("the config is not valid YAML"),
            Self::Json => serde_json::from_str(text).context("the config is not valid JSON"),
            Self::Toml => text.parse::<toml::Table>().map(|t| from_toml(toml::Value::Table(t))).context("the config is not valid TOML"),
        }
    }

    /// The text with the value of each `key: value` line set to what `new` returns for its key and value (unquoted, `None`
    /// for null or nothing), at any depth; `new` returns it as it is to be written (see `quoted`)
    pub fn edit(self, text: &str, new: impl Fn(&str, Option<&str>) -> Option<String>) -> String {
        let text = text.replace("\r\n", "\n");
        let (mut out, mut at) = (String::with_capacity(text.len()), 0);
        for (key, range) in self.values(&text) {
            if let Some(value) = new(key, unquoted(&text[range.clone()]).as_deref()) {
                out += &text[at..range.start];
                out += " ";
                out += &value;
                at = range.end;
            }
        }
        out + &text[at..]
    }

    /// The first value of `key` (unquoted, without a comment); None if it has none or it is null
    pub fn value(self, text: &str, key: &str) -> Option<String> {
        let (_, range) = self.values(text).into_iter().find(|(k, _)| *k == key)?;
        unquoted(&text[range]).map(Cow::into_owned)
    }

    /// A string as a value. Every format reads JSON's quotes; in YAML it stays bare if it is read back as it is, like most
    /// paths (also `C:\run`)
    pub fn quoted(self, value: &str) -> String {
        match self {
            Self::Yaml if serde_yaml::from_str::<Value>(value).is_ok_and(|v| v.as_str() == Some(value)) => value.into(),
            _ => serde_json::Value::from(value).to_string(),
        }
    }

    /// The keys with one value on their line, and where it is: what follows the separator, with a comment behind it
    fn values(self, text: &str) -> Vec<(&str, Range<usize>)> {
        if self == Self::Json {
            return json_values(text);
        }
        let mut at = 0;
        let mut found = vec![];
        for line in text.split_inclusive('\n') {
            let start = at;
            at += line.len();
            let line = line.trim_end_matches(['\n', '\r']);
            // What a comment says is no value; a key that has a `#` in its quotes is not found either
            let commented = |i: usize| line[..i].contains('#');
            let separator = match self {
                // `a:b` is a value, `a: b` a key and its value
                Self::Yaml => line.match_indices(':').map(|(i, _)| i).find(|i| line[i + 1..].chars().next().is_none_or(char::is_whitespace)),
                _ => line.find('=').filter(|i| !line[i + 1..].trim_start().starts_with(['[', '{']) && !line[i + 1..].contains("\"\"\"") && !line[i + 1..].contains("'''")),
            };
            let Some(i) = separator.filter(|i| !commented(*i)) else { continue };
            let key = match self {
                Self::Yaml => line[..i].trim_start(),
                // `trainer.out_dir = "x"` is the key `out_dir` of a table
                _ => line[..i].rsplit('.').next().unwrap_or_default().trim().trim_matches(['"', '\'']),
            };
            found.push((key, start + i + 1..start + line.len()));
        }
        found
    }
}

/// `"key": <string, number, true, false or null>` in JSON, also several on one line
fn json_values(text: &str) -> Vec<(&str, Range<usize>)> {
    let bytes = text.as_bytes();
    let blank = |mut i: usize| {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        i
    };
    // The end of the string that starts at `i`
    let string = |mut i: usize| {
        i += 1;
        while i < bytes.len() && bytes[i] != b'"' {
            i += if bytes[i] == b'\\' { 2 } else { 1 };
        }
        (i + 1).min(bytes.len())
    };
    let (mut found, mut i) = (vec![], 0);
    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let end = string(i);
        let colon = blank(end);
        if bytes.get(colon) != Some(&b':') {
            i = end;
            continue;
        }
        let start = blank(colon + 1);
        let stop = match bytes.get(start) {
            Some(b'"') => string(start),
            Some(b'{' | b'[') | None => start,
            Some(_) => text[start..].find([',', '}', ']', '\n']).map_or(text.len(), |n| start + n),
        };
        if stop > start {
            found.push((&text[i + 1..end - 1], colon + 1..start + text[start..stop].trim_end().len()));
        }
        i = stop.max(end);
    }
    found
}

/// The value of a scalar as the text has it: without its quotes or a comment; None for null or nothing
fn unquoted(raw: &str) -> Option<Cow<'_, str>> {
    let raw = raw.trim();
    if let Some(rest) = raw.strip_prefix('\'') {
        // Doubled, it is one of YAML's own (`it''s`)
        let rest = rest.replace("''", "\0");
        return Some(rest.split('\'').next().unwrap_or(&rest).replace('\0', "'").into());
    }
    if raw.starts_with('"') {
        // The first of the values: the string, whatever comment follows it
        if let Some(Ok(s)) = serde_json::Deserializer::from_str(raw).into_iter::<String>().next() {
            return Some(s.into());
        }
    }
    let value = if raw.starts_with('#') { "" } else { raw.split(" #").next().unwrap_or(raw).trim().trim_matches(['"', '\'']) };
    (!matches!(value, "" | "null" | "~")).then(|| value.into())
}

fn from_toml(value: toml::Value) -> Value {
    match value {
        toml::Value::String(s) => s.into(),
        toml::Value::Integer(n) => n.into(),
        toml::Value::Float(x) => x.into(),
        toml::Value::Boolean(b) => b.into(),
        toml::Value::Datetime(d) => d.to_string().into(),
        toml::Value::Array(values) => Value::Sequence(values.into_iter().map(from_toml).collect()),
        toml::Value::Table(t) => Value::Mapping(t.into_iter().map(|(k, v)| (k.into(), from_toml(v))).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const YAML: &str = "# the run\ntrainer:\n  out_dir: old  # here\n  steps: 5\n  cache: null\n  url: 's3://b/p'\n";
    const TOML: &str = "# the run\n[trainer]\nout_dir = \"old\"  # here\nsteps = 5\nnested.out_dir = 'C:\\old'\nurl = \"s3://b/p\"\n";
    const JSON: &str = "{\n\t\"trainer\": {\"out_dir\": \"old\", \"steps\": 5, \"cache\": null,\n\t\t\"url\" : \"s3://b/p\", \"say\": \"\\\"out_dir\\\": 1\"}\n}\n";

    #[test]
    fn a_file_has_the_format_of_its_extension() {
        for (name, format) in [("a/config.yaml", Format::Yaml), ("c.yml", Format::Yaml), ("c", Format::Yaml), ("c.json", Format::Json), ("c.toml", Format::Toml)] {
            assert_eq!(Format::of(name), format, "{name}");
        }
    }

    #[test]
    fn every_format_is_read_as_the_same_config() {
        let json = r#"{"z": {"b": [1, 2.5, {"c": "x"}], "a": true}, "day": "2026-01-02"}"#;
        let want = Format::Json.parse(json).unwrap();
        assert_eq!(Format::Yaml.parse(json).unwrap(), want);
        assert_eq!(Format::Toml.parse("day = 2026-01-02\n[z]\nb = [1, 2.5, {c = 'x'}]\na = true\n").unwrap(), want);
        // The order of the file is the order shown
        let keys = |v: &Value| v.as_mapping().unwrap().keys().map(|k| k.as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(keys(&Format::Json.parse(r#"{"z": 1, "a": 2}"#).unwrap()), ["z", "a"]);
        assert_eq!(keys(&Format::Toml.parse("z = 1\na = 2\n").unwrap()), ["z", "a"]);
        for (format, name) in [(Format::Yaml, "YAML"), (Format::Json, "JSON"), (Format::Toml, "TOML")] {
            assert!(format.parse("{a: [").unwrap_err().to_string().contains(name));
        }
    }

    #[test]
    fn values_are_found_in_every_format() {
        for (format, text) in [(Format::Yaml, YAML), (Format::Toml, TOML), (Format::Json, JSON)] {
            let value = |key| format.value(text, key);
            assert_eq!((value("out_dir").as_deref(), value("steps").as_deref()), (Some("old"), Some("5")), "{text}");
            assert_eq!((value("url").as_deref(), value("cache"), value("trainer")), (Some("s3://b/p"), None, None), "{text}");
        }
        assert_eq!(Format::Yaml.value("a: 'it''s'  # b", "a").as_deref(), Some("it's"));
        for (format, text) in [
            (Format::Toml, "# data.root = \"old\"\n[data]  # was data.root = \"old\"\nroot = \"new\"\n"),
            (Format::Yaml, "# root: old\ndata:  # was root: old\n  root: new\n"),
        ] {
            assert_eq!(format.value(text, "root").as_deref(), Some("new"), "{text}");
            assert_eq!(format.edit(text, |key, _| (key == "root").then(|| "1".into())), text.replace("\"new\"", "1").replace("new", "1"), "a comment stays");
        }
        assert_eq!(Format::Json.value(r#"{"a": "C:\\x"}"#, "a").as_deref(), Some(r"C:\x"));
    }

    /// Only the values change, and they are read back as given, also a Windows path
    #[test]
    fn values_are_set_in_the_text() {
        let run = r"C:\new run";
        let set = |format: Format, text: &str| format.edit(text, |key, _| (key == "out_dir").then(|| format.quoted(run)));
        let quoted = r#""C:\\new run""#;
        assert_eq!(set(Format::Yaml, YAML), YAML.replace("old  # here", run));
        for special in ["a #b", "a: b", "a:", "5", "null", "@a", " a", ""] {
            assert_eq!(Format::Yaml.quoted(special), format!("\"{special}\""));
        }
        assert_eq!(set(Format::Toml, TOML), TOML.replace("\"old\"  # here", quoted).replace("'C:\\old'", quoted));
        assert_eq!(set(Format::Json, JSON), JSON.replace("\"old\"", quoted));
        for (format, text) in [(Format::Yaml, YAML), (Format::Toml, TOML), (Format::Json, JSON)] {
            let out = set(format, text);
            assert_eq!(format.parse(&out).unwrap()["trainer"]["out_dir"].as_str(), Some(run), "{out}");
            assert_eq!(format.edit(text, |_, _| None), text);
        }
        let json = r#"{"tube": "5\" wide", "out_dir":1,"b":{"out_dir":[1]}}"#;
        assert_eq!(set(Format::Json, json), json.replace(":1,", &format!(": {quoted},")));
        assert_eq!(set(Format::Toml, "out_dir = [\n1]\n"), "out_dir = [\n1]\n");
    }
}
