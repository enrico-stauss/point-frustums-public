//! `expmgr group-delete`: an empty group at once, one with experiments after its listing was confirmed (routes
//! `/api/groups/{group}`, `/api/groups/{group}/deletion`)

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use super::{Client, Force, enc, print};

fn gb(plan: &Value, key: &str) -> String {
    format!("{:.1} GB", plan[key].as_f64().unwrap_or(0.0) / 1e9)
}

/// The listing's refusals, or how to go on with it
fn next_step(name: &str, plan: &Value, with_run: bool) -> String {
    let refusals: Vec<&str> = plan["refusals"].as_array().into_iter().flatten().filter_map(|r| r["reason"].as_str()).collect();
    if !refusals.is_empty() {
        return format!("group {name} cannot be deleted now:\n{}", refusals.join("\n"));
    }
    let experiments = plan["experiments"].as_array().map_or(&[][..], Vec::as_slice);
    let archived = experiments.iter().filter(|e| e["archived"] == true).count();
    let run = if with_run { " --with-run" } else { "" };
    let kept = if with_run { String::new() } else { format!("; with --with-run also the run directories, {} in all", gb(plan, "frees_with_run")) };
    format!(
        "nothing deleted yet. This deletes the {} experiments above ({archived} archived), their worktrees and uncommitted changes \
         ({}{kept}). To delete exactly these: expmgr group-delete {name}{run} --yes {}",
        experiments.len(),
        gb(plan, if with_run { "frees_with_run" } else { "frees" }),
        plan["confirm"].as_str().unwrap_or(""),
    )
}

pub fn run(c: &Client, name: &str, with_run: bool, yes: Option<&str>, wait: bool, force: &Force) -> Result<()> {
    let route = format!("/api/groups/{}", enc(name));
    if let Some(confirm) = yes {
        let r = c.send("POST", &force.on(&format!("{route}/deletion")), Some(json!({"confirm": confirm, "with_run": with_run})))?;
        if !wait {
            print(&r);
            return Ok(());
        }
        let job = c.wait_job(r["job"].as_i64().context("no job")?)?;
        print(&job);
        if job["status"] != "done" {
            bail!("group {name} is not deleted (completely): see the log above");
        }
        return Ok(());
    }
    let plan = c.get(&format!("{route}/deletion"))?;
    if plan["experiments"].as_array().is_some_and(Vec::is_empty) {
        print(&c.send("DELETE", &route, None)?);
        return Ok(());
    }
    print(&plan);
    bail!(next_step(name, &plan, with_run))
}
