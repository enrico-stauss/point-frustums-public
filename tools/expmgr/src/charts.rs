//! What the charts of the project's metrics show (`[[charts]]` of the manifest): a help text per chart, and the tags that
//! are drawn together in another way than as a line chart each. The server only checks and passes them on (`GET
//! /system`); the web UI applies them (`web/js/metrics.js`). Without an entry a tag is grouped by its prefix.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// The last value of each tag: the first `*` is the column (one of `columns`), the second the row
    Table,
    /// Shares that add up to 1, stacked
    Stack,
    /// Cumulative counters: the share of each in what was counted since the point before
    Counters,
}

impl Chart {
    pub fn validate(&self) -> Result<()> {
        let p = &self.pattern;
        ensure!(!p.is_empty(), "charts: an entry has an empty match (the name of a chart, * for one part of it)");
        let stars = |text: &str| text.matches('*').count();
        let Some(kind) = self.kind else {
            ensure!(self.help.is_some(), "charts {p:?}: neither help nor kind, so the entry does nothing");
            ensure!(
                self.title.is_none() && self.label.is_none() && self.columns.is_empty(),
                "charts {p:?}: title, label and columns need a kind (table, stack or counters)"
            );
            return Ok(());
        };
        ensure!(self.title.as_ref().is_some_and(|t| !t.is_empty()), "charts {p:?}: a kind needs a title");
        if kind == Kind::Table {
            ensure!(stars(p) == 2, "charts {p:?}: a table's match has two *, the column and the row");
            ensure!(!self.columns.is_empty(), "charts {p:?}: a table names its columns");
            ensure!(self.label.is_none(), "charts {p:?}: a table has no label, its rows are named by the second *");
        } else {
            ensure!(stars(p) == 1, "charts {p:?}: the match of this kind has one *, which names the curve");
            ensure!(self.columns.is_empty(), "charts {p:?}: only a table has columns");
            ensure!(self.label.as_ref().is_none_or(|l| stars(l) == 1), "charts {p:?}: label has one *, the curve's part of match");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::manifest::Manifest;

    #[test]
    fn an_entry_is_refused_by_name_with_what_is_wrong() {
        let parse = |text: &str| Manifest::parse(&format!("[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n[[charts]]\nmatch = \"a/*\"\n{text}"));
        assert!(parse("help = \"h\"\n").is_ok() && parse("kind = \"stack\"\ntitle = \"T\"\nlabel = \"level *\"\n").is_ok());
        for (text, reason) in [
            ("", "charts \"a/*\": neither help nor kind"),
            ("help = \"h\"\ntitle = \"T\"\n", "charts \"a/*\": title, label and columns need a kind"),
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
        assert!(table("columns = [\"x\"]\n").is_ok());
        assert!(format!("{:#}", table("").unwrap_err()).contains("charts \"*/*\": a table names its columns"));
    }
}
