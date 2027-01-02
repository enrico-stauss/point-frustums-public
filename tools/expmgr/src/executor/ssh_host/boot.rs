//! After a start of a host's machine: waiting until its ssh answers

use super::machine::Machine;
use super::{AGENT_TIMEOUT, SshHost, Waiting};

/// How long a machine may run without an answer of its ssh after a start (seconds)
const BOOTS_IN: f64 = 300.0;

impl SshHost {
    /// A machine runs before its ssh answers and its disks are mounted: after each start the workdir (or where it will be
    /// made) is looked for, at most `BOOTS_IN`. An empty mount point passes for the disk (README: no `nofail`)
    pub(super) async fn waiting_for_ssh(&self, machine: &Machine) -> Option<Waiting> {
        let start = machine.start_id().await?;
        if self.watch().answered_start.as_ref() == Some(&start) {
            return None;
        }
        let look = ["sh", "-c", r#"test -d "$1" || test -d "$(dirname "$1")""#, "sh", &self.workdir].map(String::from);
        let said = async {
            machine.guard().await?;
            self.transport.run(&look, AGENT_TIMEOUT).await?.check("looking for the workdir")
        };
        let error = said.await.err();
        let t = self.now();
        let mut w = self.watch();
        let Some(error) = error else {
            w.silent = None;
            w.answered_start = Some(start);
            // It was off or starting: what failed before says nothing any more
            w.backoff.succeeded();
            return None;
        };
        let since = w.silent.as_ref().filter(|(s, _)| *s == start).map_or(t, |(_, since)| *since);
        let failed = t - since > BOOTS_IN;
        w.silent = (!failed).then_some((start, since));
        let reason = match failed {
            true => format!("{} runs but does not answer after {:.0} min: {error:#}", self.alias, BOOTS_IN / 60.0),
            false => format!("waiting until {} answers (it runs since a moment)", self.alias),
        };
        Some(Waiting { reason, startable: false, failed })
    }
}
