//! Which text is the config of an experiment, in which format it is, and what is shown and compared: the file, or what
//! the run logged as its effective config

use serde_yaml::Value as Yaml;

use super::*;
use crate::configformat::Format;

impl App {
    /// The format of a new experiment's config, and of the resolved defaults
    pub(super) fn base_format(&self) -> Format {
        let m = self.manifest();
        m.adapter.config_format(&m.train.base_config)
    }

    /// The format of what `read_config` returns: a file's by its extension; an imported run has the YAML that its
    /// training saved
    pub fn config_format(&self, e: &Experiment) -> Format {
        if e.kind == "imported" { Format::Yaml } else { Format::of(&e.config_rel) }
    }

    /// The config in the experiment's file (an imported run's: in its record)
    pub fn config_file(&self, name: &str) -> Result<Yaml> {
        let text = self.read_config(name)?;
        ensure!(!text.trim().is_empty(), "no config is recorded for this run");
        self.config_format(&self.get(name)?).parse(&text)
    }

    /// The configs of these experiments as they are shown and compared, and whether they are the effective ones that the
    /// runs logged (`run.log_config`). Like is compared with like: a draft has only its file, so with it the others count
    /// by theirs too
    pub fn shown_configs<'a>(&self, names: &[&'a str]) -> (Vec<(&'a str, Result<Yaml>)>, bool) {
        let logged = |name: &str| {
            let record = run_record(&self.get(name).ok()?);
            record.get("config_logged")?.as_bool().filter(|logged| *logged)?;
            Format::Json.parse(record.get("config")?.as_str()?).ok()
        };
        let effective: Option<Vec<Yaml>> = names.iter().map(|name| logged(name)).collect();
        match effective.filter(|configs| !configs.is_empty()) {
            Some(configs) => (names.iter().copied().zip(configs.into_iter().map(Ok)).collect(), true),
            None => (names.iter().map(|name| (*name, self.config_file(name))).collect(), false),
        }
    }
}
