//! Hosts as places to run: each row of the hosts table is an executor of the registry under its alias, made again
//! whenever the row changes. An experiment asks for a place in `options.placement` (`local`, a host's alias or
//! `any-remote`); the scheduler writes where it runs into `experiments.executor` when it starts it

use super::*;
use crate::hosts::Host;
use crate::plugins::State;

/// The placement that takes the first free host that is enabled and answers
pub const ANY_REMOTE: &str = "any-remote";

/// Where an experiment's next training may run: its `options.placement`, else (set before placements, or never) the
/// executor it ran on. A pending resume stays where its run and checkpoint are
pub fn placement_of(e: &Experiment) -> &str {
    let asked = e.options.get("placement").and_then(Value::as_str);
    match asked {
        Some(p) if e.options.get("resume_from").is_none() => p,
        _ => &e.executor,
    }
}

impl App {
    /// The host's executor made again from its row (it was added or changed, or a check succeeded: `answered`, which
    /// also ends the wait of an unreachable host). What the previous executor knew of the host goes on
    pub fn refresh_host(&self, alias: &str, answered: bool) -> Result<()> {
        if let Some(h) = self.db().host(alias)? {
            let state = self.host_states.lock().unwrap_or_else(|e| e.into_inner()).entry(alias.to_string()).or_default().clone();
            if answered {
                state.answered();
            }
            self.executors.set(crate::executor::ssh_host::for_host(&h, &self.settings, state));
        }
        Ok(())
    }

    /// Remove a host; refused while an experiment is queued for it or runs there. A colab host's runtime is stopped
    /// first (nothing here would end its billing afterwards), unless `leave_runtime`. None if there is no such host, else
    /// whether a runtime was stopped
    pub async fn host_remove(&self, alias: &str, leave_runtime: bool) -> Result<Option<bool>> {
        let host = {
            let db = self.db();
            let Some(h) = db.host(alias)? else { return Ok(None) };
            self.ensure_unused(&db, alias)?;
            h
        };
        let mut stopped = false;
        if let Some(m) = crate::executor::ssh_host::machine::Machine::of(&host, &self.settings).filter(|_| !leave_runtime) {
            let fix = || format!("whether the runtime of {alias} still runs is not known, so it stays; `expmgr host rm {alias} --leave-runtime` removes only the host");
            if m.state().await.with_context(fix)? != State::Stopped {
                stopped = self.host_stop(alias).await?["stopped"] == true;
            }
        }
        let db = self.db();
        // Queued for it while its runtime was stopped?
        self.ensure_unused(&db, alias)?;
        db.delete_host(alias)?;
        self.forget_machine(alias);
        self.executors.remove(alias);
        self.host_states.lock().unwrap_or_else(|e| e.into_inner()).remove(alias);
        Ok(Some(stopped))
    }

    /// An error if an experiment is queued for the host or runs there (its runs would have no executor)
    fn ensure_unused(&self, db: &crate::db::Db, alias: &str) -> Result<()> {
        let uses = |e: &Experiment| match e.status {
            Status::Queued => placement_of(e) == alias,
            _ => e.status.active() && e.executor == alias,
        };
        let using: Vec<String> = db.list(true)?.into_iter().filter(uses).map(|e| e.name).collect();
        if let Some(first) = using.first() {
            bail!(
                "host {alias} has queued or running trainings ({}); stop or unqueue them first (`expmgr stop {first}`), \
                 then remove the host",
                using.join(", ")
            );
        }
        Ok(())
    }

    /// Since when a host does not answer: its runs' polls fail, or its last check failed and nothing answered since. A
    /// host whose machine does not run is off, not unreachable (it is never connected to then); while that is not
    /// known, its last check says nothing (it may be from before the machine stopped)
    pub fn host_unreachable_since(&self, h: &Host) -> Option<f64> {
        let machine = self.machine_runs(h);
        if machine == Some(Some(false)) {
            return None;
        }
        let state = self.host_states.lock().unwrap_or_else(|e| e.into_inner()).get(&h.alias).cloned();
        if let Some(since) = state.as_ref().and_then(|s| s.unreachable_since()) {
            return Some(since);
        }
        if machine == Some(None) {
            return None;
        }
        let failed_at = h.last_status.as_ref().filter(|s| s.get("error").is_some()).map(|s| s["at"].as_f64().unwrap_or(0.0))?;
        let answered_at = state.and_then(|s| s.last_answer()).map(|(at, _)| at);
        answered_at.is_none_or(|at| at < failed_at).then_some(failed_at)
    }

    /// The host's last answer to a poll of its runs (GPUs with their utilization), and when
    pub fn host_last_answer(&self, alias: &str) -> Option<(f64, Value)> {
        let state = self.host_states.lock().unwrap_or_else(|e| e.into_inner()).get(alias).cloned();
        state?.last_answer()
    }

    /// The hosts with what the server knows of them now: since when one does not answer, its trainings (running,
    /// queued for it), since when it is idle (the end of its last training), and the GPUs of its last answer
    pub fn hosts_view(&self) -> Result<Vec<Value>> {
        let (hosts, experiments) = {
            let db = self.db();
            (db.hosts()?, db.list(true)?)
        };
        let mut out = vec![];
        for h in hosts {
            let on_it: Vec<&Experiment> = experiments.iter().filter(|e| e.executor == h.alias).collect();
            let running: Vec<&str> = on_it.iter().filter(|e| e.status.active()).map(|e| e.name.as_str()).collect();
            let queued = experiments.iter().filter(|e| e.status == Status::Queued && placement_of(e) == h.alias).count();
            let last_ended = on_it.iter().filter_map(|e| e.ended).fold(None, |m: Option<f64>, t| Some(m.map_or(t, |m| m.max(t))));
            let answer = self.host_last_answer(&h.alias);
            let mut v = serde_json::to_value(&h)?;
            v["unreachable_since"] = json!(self.host_unreachable_since(&h));
            v["running"] = json!(running);
            v["queued"] = json!(queued);
            v["idle_since"] = json!(if running.is_empty() { last_ended } else { None });
            v["answered_at"] = json!(answer.as_ref().map(|(at, _)| at));
            v["gpus_now"] = answer.map_or(Value::Null, |(_, a)| a["gpus"].clone());
            if h.kind == crate::hosts::Kind::Colab {
                v["colab"] = self.colab_view(&h);
            }
            v["machine"] = self.machine_view(&h);
            out.push(v);
        }
        Ok(out)
    }

    /// Where an experiment's next training runs: `local`, a host's alias or `any-remote` (the first free host that is
    /// enabled and answers). Before it starts (also while queued), and not for a pending resume, whose checkpoint is on
    /// the host it ran on. The placement it had before, to put back
    pub fn place(&self, name: &str, on: &str) -> Result<Option<Value>> {
        if on != "local" && on != ANY_REMOTE && !self.executors.contains(on) {
            bail!(
                "no host named {on}; add it with `expmgr host add {on} --workdir <path>`, or place it with `--on local` \
                 or `--on {ANY_REMOTE}`"
            );
        }
        // Refused where it would run (for any-remote: on any enabled host, which it might pick); the executor knows why
        let refused = match on {
            "local" => None,
            ANY_REMOTE => {
                let enabled: Vec<String> = self.db().hosts()?.into_iter().filter(|h| h.enabled).map(|h| h.alias).collect();
                let each: Vec<_> = enabled.iter().filter_map(|a| self.executors.get(a).ok()).map(|x| x.refuses_trainings()).collect();
                any_remote_refused(&each, cfg!(windows))
            }
            _ => self.executors.get(on)?.refuses_trainings(),
        };
        if let Some(why) = refused {
            bail!(why);
        }
        let db = self.db();
        let e = db.must_get(name)?;
        if e.kind != "managed" || !e.status.editable() {
            bail!("{name} cannot be placed in status {}: only before it starts", e.status.as_str());
        }
        if e.options.get("resume_from").is_some() && on != e.executor {
            bail!(
                "{name} resumes its run on {}, where its checkpoint is; unqueue it (`expmgr stop {name}`) and restart it \
                 to run on {on} from the beginning",
                e.executor
            );
        }
        let before = e.options.get("placement").cloned();
        db.update(name, &[("options", with_placement(&e.options, Some(json!(on))).to_string().into())])?;
        // A queued one may start at once in its new place
        self.wake.notify_one();
        Ok(before)
    }

    /// Put back the placement `place` returned (a start that was refused after it placed)
    pub fn unplace(&self, name: &str, before: Option<Value>) -> Result<()> {
        let db = self.db();
        let e = db.must_get(name)?;
        db.update(name, &[("options", with_placement(&e.options, before).to_string().into())])
    }
}

/// Why any-remote is refused, from what each enabled host says (`Executor::refuses_trainings`): when one it might pick
/// refuses, and on a Windows server also when there is none, since no host could ever take it there
fn any_remote_refused(each: &[Option<&'static str>], windows: bool) -> Option<&'static str> {
    each.iter().flatten().next().copied().or((windows && each.is_empty()).then_some(crate::executor::ssh_host::WINDOWS_SERVER))
}

/// The options with `placement` set (or removed); the others stay
fn with_placement(options: &Value, placement: Option<Value>) -> Value {
    let mut o = options.as_object().cloned().unwrap_or_default();
    match placement {
        Some(p) => o.insert("placement".into(), p),
        None => o.remove("placement"),
    };
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// any-remote is refused when a host it might pick refuses trainings, and on a Windows server also with no enabled
    /// host at all (it would wait for ever); elsewhere it waits for a host to be added or enabled
    #[test]
    fn any_remote_is_refused_where_no_host_could_take_it() {
        use crate::executor::ssh_host::WINDOWS_SERVER;
        assert_eq!(any_remote_refused(&[], true), Some(WINDOWS_SERVER));
        assert_eq!(any_remote_refused(&[Some(WINDOWS_SERVER), None], true), Some(WINDOWS_SERVER));
        assert_eq!(any_remote_refused(&[None], true), None, "a host that takes trainings (a fake in the tests)");
        assert_eq!(any_remote_refused(&[], false), None);
        assert_eq!(any_remote_refused(&[None, None], false), None);
    }

    /// A host that does not answer keeps waiting, and since when, across a new executor of its row (a failed check
    /// makes none; `host set` does); a check that succeeds ends the wait
    #[tokio::test]
    async fn the_wait_of_an_unreachable_host_survives_a_refresh() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("expmgr.toml"), "[train]\nmodule = \"m\"\nbase_config = \"c.yaml\"\n").unwrap();
        let mut s = Settings::new(dir.path()).unwrap();
        s.caffeinate = false;
        s.hosts_local_root = Some(dir.path().join("no-such-host"));
        let app = App::new(s).unwrap();
        app.db().add_host("gpu1", "/w", None, &Default::default()).unwrap();
        let handle = Handle::new("gpu1", 0.0, json!({"alias": "gpu1", "pid": 1, "boot_id": "b", "run_dir": "/w/r"})).unwrap();
        let since = async || match app.executors.get("gpu1").unwrap().poll(&handle).await.state {
            RunState::Unreachable { since } => since,
            other => panic!("{other:?}"),
        };
        app.refresh_host("gpu1", false).unwrap();
        let first = since().await;
        app.refresh_host("gpu1", false).unwrap();
        assert_eq!(since().await, first, "still waiting, since the first failure");
        app.refresh_host("gpu1", true).unwrap();
        assert!(since().await > first, "asked again at once, a new failure");
    }
}
