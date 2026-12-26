//! The jobs that the Data page starts (`[datasets.jobs]` of the manifest): which of the project's `[[jobs]]` builds,
//! syncs and removes the chunks of a dataset. The page passes a fixed set of parameters per role (PARAMS) and leaves
//! the others at their defaults, so a job that cannot take them is refused when the manifest is read, not on a click.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::manifest::{JobDef, Param, ParamType, Scope};

/// The kinds of the jobs by role; the page offers no action for a role without one
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct DataJobs {
    /// Opens as a form: builds parts of a dataset version
    pub build: Option<String>,
    /// Copies chunks from one copy of a stream to another
    pub sync: Option<String>,
    /// Deletes chunks from a copy of a stream
    pub remove: Option<String>,
}

type Params = &'static [(&'static str, ParamType)];
/// The dataset's version (the job is offered for those among its choices) and the preselected part ids
const BUILD: Params = &[("version", ParamType::Enum), ("parts", ParamType::Multi)];
/// The copies' URIs; the chunk names of one split, separated by spaces
const SYNC: Params = &[("src", ParamType::String), ("dst", ParamType::String), ("splits", ParamType::String), ("chunks", ParamType::String)];
const REMOVE: Params =
    &[("location", ParamType::String), ("splits", ParamType::String), ("chunks", ParamType::String), ("allow_last_copy", ParamType::Bool)];

impl DataJobs {
    pub fn validate(&self, jobs: &[JobDef]) -> Result<()> {
        for (role, kind, params) in [("build", &self.build, BUILD), ("sync", &self.sync, SYNC), ("remove", &self.remove, REMOVE)] {
            let Some(kind) = kind else { continue };
            let job = jobs.iter().find(|j| j.kind == *kind);
            let job = job.with_context(|| format!("datasets.jobs.{role}: no [[jobs]] entry has the kind {kind:?}"))?;
            ensure!(job.scope == Scope::Global, "datasets.jobs.{role}: the job {kind:?} needs scope = \"global\"");
            for (name, ty) in params {
                ensure!(
                    job.params.iter().any(|p| p.name == *name && p.kind == *ty),
                    "datasets.jobs.{role}: the job {kind:?} needs a param {name:?} of type {}, which the Data page passes",
                    serde_json::json!(ty)
                );
            }
            // The build form asks for the rest; a sync or remove starts without one
            let open = |p: &&Param| p.default.is_none() && !params.iter().any(|(name, _)| p.name == *name);
            if role != "build"
                && let Some(p) = job.params.iter().find(open)
            {
                anyhow::bail!("datasets.jobs.{role}: the param {:?} of the job {kind:?} needs a default: the Data page does not pass it", p.name);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::manifest::Manifest;

    const JOBS: &str = r#"
[[jobs]]
kind = "copy"
argv = ["true"]
params = [{ name = "src", type = "string" }, { name = "dst", type = "string" }, { name = "splits", type = "string" },
    { name = "chunks", type = "string" }, { name = "profile", type = "string", default = "" }]
[[jobs]]
kind = "make"
argv = ["true"]
params = [{ name = "version", type = "enum", choices = ["v1"] }, { name = "parts", type = "multi" }, { name = "into", type = "string" }]
"#;

    fn parse(roles: &str, jobs: &str) -> anyhow::Result<Manifest> {
        Manifest::parse(&format!("[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n{roles}{jobs}"))
    }

    fn refused(roles: &str, jobs: &str) -> String {
        format!("{:#}", parse(&format!("[datasets.jobs]\n{roles}\n"), jobs).unwrap_err())
    }

    #[test]
    fn roles_name_jobs_of_any_kind_and_are_optional() {
        let m = parse("[datasets.jobs]\nsync = \"copy\"\nbuild = \"make\"\n", JOBS).unwrap();
        let roles = &m.datasets.jobs;
        assert_eq!((roles.build.as_deref(), roles.sync.as_deref(), roles.remove.as_deref()), (Some("make"), Some("copy"), None));
        // A manifest from before the roles
        assert_eq!(parse("[datasets]\ndescriptors = []\n", JOBS).unwrap().datasets.jobs, super::DataJobs::default());
    }

    #[test]
    fn a_role_whose_job_cannot_do_it_is_refused() {
        let e = refused("sync = \"cpy\"", JOBS);
        assert!(e.contains("datasets.jobs.sync") && e.contains("\"cpy\""), "{e}");
        let e = refused("remove = \"copy\"", JOBS);
        assert!(e.contains("datasets.jobs.remove") && e.contains("\"location\" of type \"string\""), "{e}");
        // Without `chunks` the page could not say which chunks, and the job would take all
        let e = refused("sync = \"copy\"", &JOBS.replace("\"chunks\"", "\"names\""));
        assert!(e.contains("\"chunks\""), "{e}");
        let e = refused("build = \"make\"", &JOBS.replace("type = \"multi\"", "type = \"string\""));
        assert!(e.contains("\"parts\" of type \"multi\""), "{e}");
        let e = refused("sync = \"copy\"", &JOBS.replace(", default = \"\"", ""));
        assert!(e.contains("\"profile\"") && e.contains("default"), "{e}");
        let e = refused("sync = \"copy\"", &JOBS.replace("kind = \"copy\"", "kind = \"copy\"\nscope = \"experiment\""));
        assert!(e.contains("global"), "{e}");
        assert!(refused("synk = \"copy\"", JOBS).contains("unknown field"));
    }
}
