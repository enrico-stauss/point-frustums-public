//! What the charts of the project's metrics show (`[[charts]]` of the manifest): a help text per chart, and the tags that
//! are drawn together in another way than as a line chart each. The server only checks and passes them on (`GET
//! /system`); the web UI applies them (`web/js/metrics.js`). Without an entry a tag is grouped by its prefix.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::manifest::Better;

/// One entry; of several that fit, the first one counts
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Chart {
    /// The name of a chart (a tag without `/train`, `/val`, `_step`, `_epoch`); with a `kind` the tags it draws. `*`
    /// stands for one or more characters but `/`
    #[serde(rename = "match")]
    pub pattern: String,
    /// What the chart shows (its (i)); for a table a few words beside its title
    #[serde(default)]
    pub help: Option<String>,
    /// How the tags that fit are drawn together; none: the entry only gives a help text
    #[serde(default)]
    pub kind: Option<Kind>,
    /// The name of the chart or table of a `kind`; a chart's prefix before `/` is its group
    #[serde(default)]
    pub title: Option<String>,
    /// The name of a curve, `*` as in `match` (default: `*`)
    #[serde(default)]
    pub label: Option<String>,
    /// The columns of a table, in their order
    #[serde(default)]
    pub columns: Vec<String>,
    /// The column of a table without which a row's other columns say nothing: they do not count where it is 0
    #[serde(default)]
    pub requires: Option<String>,
    /// Per column of a table the tag of its value over all rows: the row above them where runs are compared
    #[serde(default)]
    pub means: Vec<String>,
    /// Per column of a table the direction that is better, for runs that did not log it (`MetricsStore.define_metrics`)
    #[serde(default)]
    pub better: Vec<Better>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// The last value of each tag, and a chart per column: the first `*` is the column (one of `columns`), the second
    /// the row
    Table,
    /// Shares that add up to 1, stacked
    Stack,
    /// Cumulative counters: the share of each in what was counted since the point before
    Counters,
}

/// Metrics logged twice, measured in two ways under two prefixes: `<of>/x` and `<group>/x` are one chart with a switch
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MetricVariant {
    /// The prefix of the first set, shown at first
    pub of: String,
    /// The prefix of the second set
    pub group: String,
    /// What the switch calls the two sets
    pub labels: [String; 2],
    /// How the two differ (the (i) of the switch)
    #[serde(default)]
    pub help: Option<String>,
}

impl MetricVariant {
    pub fn validate(&self) -> Result<()> {
        for name in [&self.of, &self.group] {
            ensure!(!name.is_empty() && !name.contains(['/', '*']), "metric_variant: {name:?} is no prefix (the part of a tag before its first /)");
        }
        ensure!(self.of != self.group, "metric_variant: of and group are both {:?}, they name two sets of metrics", self.of);
        ensure!(self.labels.iter().all(|l| !l.is_empty()), "metric_variant: labels has an empty name, the switch shows both");
        Ok(())
    }
}

impl Chart {
    fn has_table_keys(&self) -> bool {
        !self.columns.is_empty() || self.requires.is_some() || !self.means.is_empty() || !self.better.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        let p = &self.pattern;
        ensure!(!p.is_empty(), "charts: an entry has an empty match (the name of a chart, * for one part of it)");
        let stars = |text: &str| text.matches('*').count();
        let Some(kind) = self.kind else {
            ensure!(self.help.is_some(), "charts {p:?}: neither help nor kind, so the entry does nothing");
            ensure!(
                self.title.is_none() && self.label.is_none() && !self.has_table_keys(),
                "charts {p:?}: title, label, columns, requires, means and better need a kind (table, stack or counters)"
            );
            return Ok(());
        };
        ensure!(self.title.as_ref().is_some_and(|t| !t.is_empty()), "charts {p:?}: a kind needs a title");
        if kind == Kind::Table {
            ensure!(stars(p) == 2, "charts {p:?}: a table's match has two *, the column and the row");
            ensure!(!self.columns.is_empty(), "charts {p:?}: a table names its columns");
            ensure!(self.label.is_none(), "charts {p:?}: a table has no label, its rows are named by the second *");
            let known = self.requires.as_ref().is_none_or(|r| self.columns.contains(r));
            ensure!(known, "charts {p:?}: requires names one of the table's columns");
            for (key, n) in [("means", self.means.len()), ("better", self.better.len())] {
                ensure!(n == 0 || n == self.columns.len(), "charts {p:?}: {key} has one entry per column, or none");
            }
        } else {
            ensure!(stars(p) == 1, "charts {p:?}: the match of this kind has one *, which names the curve");
            ensure!(!self.has_table_keys(), "charts {p:?}: only a table has columns, requires, means and better");
            ensure!(self.label.as_ref().is_none_or(|l| stars(l) == 1), "charts {p:?}: label has one *, the curve's part of match");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::manifest::Manifest;

    #[test]
    fn a_variant_is_refused_with_what_is_wrong() {
        let parse = |of: &str, group: &str, labels: &str| {
            let head = "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n[metric_variant]";
            Manifest::parse(&format!("{head}\nof = {of:?}\ngroup = {group:?}\nlabels = {labels}\n"))
        };
        assert_eq!(parse("A", "B", "[\"x\", \"y\"]").unwrap().metric_variant.unwrap().group, "B");
        for (of, group, labels, reason) in [
            ("A/b", "B", "[\"x\", \"y\"]", "\"A/b\" is no prefix"),
            ("A", "A", "[\"x\", \"y\"]", "they name two sets"),
            ("A", "B", "[\"x\", \"\"]", "labels has an empty name"),
            ("A", "B", "[\"x\"]", "labels"),
        ] {
            let error = format!("{:#}", parse(of, group, labels).unwrap_err());
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn an_entry_is_refused_by_name_with_what_is_wrong() {
        let parse = |text: &str| Manifest::parse(&format!("[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n[[charts]]\nmatch = \"a/*\"\n{text}"));
        assert!(parse("help = \"h\"\n").is_ok() && parse("kind = \"stack\"\ntitle = \"T\"\nlabel = \"level *\"\n").is_ok());
        for (text, reason) in [
            ("", "charts \"a/*\": neither help nor kind"),
            ("help = \"h\"\ntitle = \"T\"\n", "charts \"a/*\": title, label, columns, requires, means and better need a kind"),
            ("kind = \"stack\"\n", "charts \"a/*\": a kind needs a title"),
            ("kind = \"stack\"\ntitle = \"T\"\ncolumns = [\"x\"]\n", "charts \"a/*\": only a table has columns"),
            ("kind = \"counters\"\ntitle = \"T\"\nlabel = \"level\"\n", "charts \"a/*\": label has one *"),
            ("kind = \"table\"\ntitle = \"T\"\ncolumns = [\"x\"]\n", "charts \"a/*\": a table's match has two *"),
            ("kind = \"pie\"\ntitle = \"T\"\n", "unknown variant `pie`"),
            ("halp = \"h\"\n", "unknown field `halp`"),
            ("[[charts]]\nhelp = \"h\"\n", "missing field `match`"),
        ] {
            let error = format!("{:#}", parse(text).unwrap_err());
            assert!(error.contains(reason), "{text:?}: {error}");
        }
        let table = |columns: &str| parse(&format!("help = \"h\"\n[[charts]]\nmatch = \"*/*\"\nkind = \"table\"\ntitle = \"T\"\n{columns}"));
        assert!(table("columns = [\"x\"]\n").is_ok() && table("columns = [\"x\", \"y\"]\nrequires = \"y\"\n").is_ok());
        let unknown = table("columns = [\"x\"]\nrequires = \"y\"\n").unwrap_err();
        assert!(format!("{unknown:#}").contains("charts \"*/*\": requires names one of the table's columns"));
        assert!(table("columns = [\"x\", \"y\"]\nmeans = [\"m/x\", \"m/y\"]\nbetter = [\"max\", \"min\"]\n").is_ok());
        for key in ["means = [\"m/x\"]", "better = [\"min\"]"] {
            let error = format!("{:#}", table(&format!("columns = [\"x\", \"y\"]\n{key}\n")).unwrap_err());
            assert!(error.contains("has one entry per column"), "{error}");
        }
        assert!(format!("{:#}", table("").unwrap_err()).contains("charts \"*/*\": a table names its columns"));
    }
}
