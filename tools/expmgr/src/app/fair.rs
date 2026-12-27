//! Whose experiment starts next when several users wait for the same slots: by turns or first in, first out
//! (`QueuePolicy`). With one user, or none, both are the queue order.
//!
//! By turns it is the user with the fewest active trainings, then the one whose last start is longest ago; the queue order
//! decides between a user's own experiments, and between users who are level in both. The experiments without an owner are
//! one user's.
//!
//! Both numbers are read from the database at every tick, so there is no count that a restart loses or that drifts.
//!
//! No user starves. Trainings end, so a user who waits has none active at some point, and nobody with an active one goes
//! before them then. Among those without one the turn goes to the longest wait since a start, and each start puts its
//! user at the end of that order: every other user starts at most once before the one who waits, however many experiments
//! they queue. A start that fails in its preparation counts as one, or a user whose starts all fail would always be next.

use super::*;

/// `serve --queue-policy`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QueuePolicy {
    /// Users take turns: the one with the fewest active trainings, then the one whose last start is longest ago
    #[default]
    Turns,
    /// First in, first out, whoever they belong to
    Fifo,
}

/// Active trainings and the time of the last start, by owner; none (all are level) for first in, first out
pub(super) struct Turns(Option<HashMap<Option<String>, (usize, f64)>>);

impl Turns {
    pub(super) fn of(policy: QueuePolicy, db: &Db, active: &[Experiment], queued: &[Experiment]) -> Result<Self> {
        if policy == QueuePolicy::Fifo {
            return Ok(Self(None));
        }
        let several = queued.iter().any(|e| e.owner != queued[0].owner);
        let starts = if several { db.last_starts()? } else { HashMap::new() };
        let mut users: HashMap<_, _> = starts.into_iter().map(|(owner, at)| (owner, (0, at))).collect();
        for e in active {
            users.entry(e.owner.clone()).or_insert((0, f64::NEG_INFINITY)).0 += 1;
        }
        Ok(Self(Some(users)))
    }

    /// Take the experiment whose turn it is out of `queued` (in queue order)
    pub(super) fn next(&self, queued: &mut Vec<Experiment>) -> Option<Experiment> {
        let of = |e: &Experiment| self.0.as_ref().and_then(|users| users.get(&e.owner)).copied().unwrap_or((0, f64::NEG_INFINITY));
        let before = |a: &Experiment, b: &Experiment| {
            let ((n, last), (m, other)) = (of(a), of(b));
            n.cmp(&m).then(last.total_cmp(&other))
        };
        // The first of equals: the queue order
        let (next, _) = queued.iter().enumerate().min_by(|(_, a), (_, b)| before(a, b))?;
        Some(queued.remove(next))
    }

    pub(super) fn started(&mut self, e: &Experiment) {
        if let Some(users) = &mut self.0 {
            let user = users.entry(e.owner.clone()).or_default();
            *user = (user.0 + 1, now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::queue::{Slots, walk};
    use super::*;
    use rand::Rng;

    /// An experiment as the database gives it, to make others from
    fn sample() -> Experiment {
        let db = Db::open(&tempfile::tempdir().unwrap().path().join("x.db")).unwrap();
        db.insert_managed("g/a", "c", "", None, "main", "b", "/w", "/r", &json!({})).unwrap();
        db.must_get("g/a").unwrap()
    }

    /// The rule of before there were users
    fn in_queue_order(
        queued: &[Experiment],
        mut slots: Slots,
        blocked: impl Fn(&str) -> bool,
        gate: impl Fn(&Experiment) -> Option<String>,
        mut launch: impl FnMut(&Experiment, &str) -> bool,
    ) -> Option<(String, String)> {
        let (mut waits, mut waiting) = (HashSet::new(), None);
        for e in queued {
            let placement = placement_of(e).to_string();
            if waits.contains(&placement) {
                continue;
            }
            let candidates = if placement == ANY_REMOTE { slots.remote.clone() } else { vec![placement.clone()] };
            let free: Vec<String> = candidates.into_iter().filter(|id| slots.free.get(id).is_some_and(|n| *n > 0)).collect();
            if free.is_empty() {
                waits.insert(placement);
                continue;
            }
            let ignores = e.options.get("ignore_external").and_then(Value::as_bool) == Some(true);
            let Some(target) = free.into_iter().find(|id| ignores || !blocked(id)) else { continue };
            if let Some(reason) = gate(e) {
                waiting.get_or_insert((e.name.clone(), reason));
                waits.insert(placement);
                continue;
            }
            if launch(e, &target) {
                *slots.free.entry(target).or_default() -= 1;
            }
        }
        waiting
    }

    /// Random queues, slots, trainings outside, gates and launches that fail: with one user by turns, and with several
    /// first in, first out, the launches and the experiment that waits are those of before, whatever the others have running
    #[test]
    fn one_user_or_fifo_is_the_queue_order() {
        let (sample, mut rng) = (sample(), rand::rng());
        let db = Db::open(Path::new(":memory:")).unwrap();
        let mut launches = 0;
        for round in 0..3000 {
            let policy = [QueuePolicy::Turns, QueuePolicy::Fifo][round / 2 % 2];
            let mut one = |i: usize, places: &[&str]| {
                let user = if policy == QueuePolicy::Fifo { rng.random_range(0..3) } else { round % 2 };
                let owner = [None, Some("alice".to_string()), Some("bob".to_string())][user].clone();
                let placement = places[rng.random_range(0..places.len())];
                let options = json!({"placement": placement, "ignore_external": rng.random_bool(0.2)});
                Experiment { name: format!("g/{i}"), owner, options, ..sample.clone() }
            };
            let queued: Vec<_> = (0..round % 9).map(|i| one(i, &["local", "a", "b", ANY_REMOTE])).collect();
            let active: Vec<_> = (0..round % 5).map(|i| Experiment { owner: Some(format!("user{}", i % 3)), ..one(i, &["a"]) }).collect();
            let free: HashMap<_, _> = ["local", "a", "b"].map(|id| (id.to_string(), rng.random_range(0..4))).into();
            let slots = || Slots { free: free.clone(), remote: vec!["b".into(), "a".into()] };
            let mut some = |p: f64| -> HashSet<String> { queued.iter().map(|e| e.name.clone()).filter(|_| rng.random_bool(p)).collect() };
            let (gated, fails) = (some(0.2), some(0.2));
            let outside = ["", "local", "a", "b"][round % 4];
            let gate = |e: &Experiment| gated.contains(&e.name).then(|| "a job".to_string());
            let (mut now, mut before) = (vec![], vec![]);
            let launch = |to: &mut Vec<(String, String)>, e: &Experiment, id: &str| {
                to.push((e.name.clone(), id.to_string()));
                !fails.contains(&e.name)
            };
            let waited = in_queue_order(&queued, slots(), |id| id == outside, gate, |e, id| launch(&mut before, e, id));
            let turns = Turns::of(policy, &db, &active, &queued).unwrap();
            let waits = walk(queued.clone(), turns, slots(), |id| id == outside, gate, |e, id| Ok(launch(&mut now, e, id))).unwrap();
            assert_eq!((&now, &waits), (&before, &waited), "round {round}, {policy:?}: {queued:?}");
            launches += now.len();
        }
        assert!(launches > 3000, "{launches}: the queues were too empty to tell");
    }

    /// One slot, and trainings that end at once: `starts(n)` of a queue that alice refills whenever she started one
    fn starts(n: usize, others: &[&str]) -> Vec<String> {
        let sample = sample();
        let of = |owner: &str, i: usize| Experiment { name: format!("{owner}/{i}"), owner: Some(owner.into()), ..sample.clone() };
        let mut queued: Vec<_> = (0..5).map(|i| of("alice", i)).collect();
        queued.extend(others.iter().enumerate().map(|(i, o)| of(o, i)));
        let mut turns = Turns(Some(HashMap::new()));
        let mut out = vec![];
        for i in 0..n {
            let e = turns.next(&mut queued).unwrap();
            turns.started(&e);
            turns.0.as_mut().unwrap().get_mut(&e.owner).unwrap().0 -= 1; // it ended
            if e.owner.as_deref() == Some("alice") {
                queued.push(of("alice", 5 + i));
            }
            out.push(e.name);
        }
        out
    }

    #[test]
    fn nobody_starves_beside_one_who_keeps_submitting() {
        assert_eq!(starts(6, &["bob", "carol", "bob"]), ["alice/0", "bob/0", "carol/1", "alice/1", "bob/2", "alice/2"]);
    }

    /// The numbers come from the database: active trainings first, then the last start, a failed one included
    #[test]
    fn the_turn_follows_active_trainings_then_the_last_start() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("x.db")).unwrap();
        let add = |name: &str, owner: Option<&str>, statuses: &[&str]| {
            db.insert_managed(name, "c", "", None, "main", "b", "/w", "/r", &json!({})).unwrap();
            db.update(name, &[("owner", owner.map(String::from).into())]).unwrap();
            for status in statuses {
                db.update(name, &[("status", s(*status))]).unwrap();
            }
        };
        let order = || {
            db.conn.execute("UPDATE events SET at = id", []).unwrap(); // a clock that ticks with each event
            let active: Vec<_> = db.list(true).unwrap().into_iter().filter(|e| e.status.active()).collect();
            let mut queued = db.with_status(Status::Queued).unwrap();
            let turns = Turns::of(QueuePolicy::Turns, &db, &active, &queued).unwrap();
            std::iter::from_fn(|| turns.next(&mut queued)).map(|e| e.name).collect::<Vec<_>>()
        };
        for (name, owner) in [("g/a", Some("alice")), ("g/b", Some("bob")), ("g/n", None), ("g/c", Some("carol"))] {
            add(name, owner, &[]);
            db.enqueue(name).unwrap();
        }
        assert_eq!(order(), ["g/a", "g/b", "g/n", "g/c"], "all level: the queue order");
        add("g/a0", Some("alice"), &["preparing", "failed"]);
        assert_eq!(order(), ["g/b", "g/n", "g/c", "g/a"], "alice had a start, although it failed");
        add("g/b0", Some("bob"), &["preparing", "running"]);
        add("g/n0", None, &["preparing", "running", "finished"]);
        assert_eq!(order(), ["g/c", "g/a", "g/n", "g/b"], "bob has one running");
        // A restart clears `started` and `ended` of the experiment, not that it was a start
        db.update("g/n0", &[("status", s("draft")), ("started", null()), ("ended", null())]).unwrap();
        assert_eq!(order(), ["g/c", "g/a", "g/n", "g/b"]);
    }
}
