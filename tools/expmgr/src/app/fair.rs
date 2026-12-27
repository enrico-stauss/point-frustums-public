//! Whose experiment starts next when several users wait for the same slots: the one who trained least lately, by turns, or
//! first in, first out (`QueuePolicy`). With one user, or none, all three are the queue order.
//!
//! By time it is the user with the least training time, measured from the start of each training's preparation to its end
//! (it holds its slot that long), those that still run included. Used time halves every `HALF_LIFE`. By turns it is the
//! user with the fewest active trainings, then the one whose last start is longest ago. The queue order decides between a
//! user's own experiments, and between users who are level. The experiments without an owner are one user's.
//!
//! All of it is read from the database at every tick, so there is no count that a restart loses or that drifts.
//!
//! No user starves. Trainings end, so a user who waits has none active at some point. By time, their used time only
//! shrinks from then on, while whoever goes before them has used less and adds all they train: each other user is past
//! them after holding a slot for at most as long as they did, in however many trainings. By turns, nobody with an active
//! training goes before them then. Among those without one the turn goes to the longest wait since a start, and each start
//! puts its user at the end of that order: every other user starts at most once before the one who waits, however many
//! experiments they queue. A start that fails in its preparation counts as one, or a user whose starts all fail would
//! always be next.

use super::*;

/// Seconds in which used training time halves: yesterday's counts, last week's hardly does
const HALF_LIFE: f64 = 24.0 * 3600.0;
/// Seconds that a training counts at least while it is active. One that just started has used nothing yet: without this
/// a user who is one second behind would take every slot that is free at that moment. Once it ended, its real time counts
const ADVANCE: f64 = 3600.0;

/// `serve --queue-policy`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QueuePolicy {
    /// The user who used the least training time lately: measured, and halved every 24 hours
    #[default]
    Time,
    /// Users take turns: the one with the fewest active trainings, then the one whose last start is longest ago
    Turns,
    /// First in, first out, whoever they belong to
    Fifo,
}

/// What decides between the users, the smallest first: by time 0 and the used seconds, by turns the active trainings and
/// the time of the last start; nobody has anything (all are level) for first in, first out
pub(super) struct Turns {
    policy: QueuePolicy,
    users: HashMap<Option<String>, (usize, f64)>,
}

impl Turns {
    pub(super) fn of(policy: QueuePolicy, db: &Db, active: &[Experiment], queued: &[Experiment]) -> Result<Self> {
        let several = queued.iter().any(|e| e.owner != queued[0].owner);
        let users = match policy {
            QueuePolicy::Time if several => used(db.training_times()?, now()),
            QueuePolicy::Turns if several => {
                let mut users: HashMap<_, _> = db.last_starts()?.into_iter().map(|(owner, at)| (owner, (0, at))).collect();
                for e in active {
                    users.entry(e.owner.clone()).or_default().0 += 1;
                }
                users
            }
            _ => HashMap::new(),
        };
        Ok(Self { policy, users })
    }

    /// Take the experiment whose turn it is out of `queued` (in queue order)
    pub(super) fn next(&self, queued: &mut Vec<Experiment>) -> Option<Experiment> {
        let of = |e: &Experiment| self.users.get(&e.owner).copied().unwrap_or_default();
        let before = |a: &Experiment, b: &Experiment| {
            let ((n, last), (m, other)) = (of(a), of(b));
            n.cmp(&m).then(last.total_cmp(&other))
        };
        // The first of equals: the queue order
        let (next, _) = queued.iter().enumerate().min_by(|(_, a), (_, b)| before(a, b))?;
        Some(queued.remove(next))
    }

    pub(super) fn started(&mut self, e: &Experiment) {
        let user = self.users.entry(e.owner.clone()).or_default();
        match self.policy {
            QueuePolicy::Time => user.1 += ADVANCE,
            QueuePolicy::Turns => *user = (user.0 + 1, now()),
            QueuePolicy::Fifo => {}
        }
    }
}

/// The training time each user used until `now`, of all trainings (`Db::training_times`)
fn used(trainings: Vec<(Option<String>, f64, Option<f64>)>, now: f64) -> HashMap<Option<String>, (usize, f64)> {
    let mut users: HashMap<_, (usize, f64)> = HashMap::new();
    for (owner, since, until) in trainings {
        users.entry(owner).or_default().1 += match until {
            Some(until) => decayed(since, until, now),
            None => decayed(since, now, now).max(ADVANCE),
        };
    }
    users
}

/// The seconds from `since` to `until`, each halved for every `HALF_LIFE` since it passed: the integral of
/// 2^((t - now) / HALF_LIFE), so nothing jumps when a training ends. After a clock was set back a time may be ahead of
/// `now`, or an end before its start: it stays between 0 and the time that passed
fn decayed(since: f64, until: f64, now: f64) -> f64 {
    let up_to = |t: f64| HALF_LIFE / std::f64::consts::LN_2 * ((t - now).min(0.0) / HALF_LIFE).exp2();
    (up_to(until) - up_to(since)).max(0.0)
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

    /// Random queues, slots, trainings outside, gates and launches that fail: with one user by time or turns, and with several
    /// first in, first out, the launches and the experiment that waits are those of before, whatever the others have running
    #[test]
    fn one_user_or_fifo_is_the_queue_order() {
        let (sample, mut rng) = (sample(), rand::rng());
        let db = Db::open(Path::new(":memory:")).unwrap();
        let mut launches = 0;
        for round in 0..3000 {
            let policy = [QueuePolicy::Time, QueuePolicy::Turns, QueuePolicy::Fifo][round / 2 % 3];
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
        let mut turns = Turns { policy: QueuePolicy::Turns, users: HashMap::new() };
        let mut out = vec![];
        for i in 0..n {
            let e = turns.next(&mut queued).unwrap();
            turns.started(&e);
            turns.users.get_mut(&e.owner).unwrap().0 -= 1; // it ended
            if e.owner.as_deref() == Some("alice") {
                queued.push(of("alice", 5 + i));
            }
            out.push(e.name);
        }
        out
    }

    #[test]
    fn by_turns_nobody_starves_beside_one_who_keeps_submitting() {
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

    type Trainings = Vec<(Option<String>, f64, Option<f64>)>;

    const HOUR: f64 = 3600.0;

    fn by_time(trainings: &Trainings, now: f64) -> Turns {
        Turns { policy: QueuePolicy::Time, users: used(trainings.clone(), now) }
    }

    /// One slot for `hours` after `past`, and users who always have one more queued, each of theirs of the same length
    /// (hours): who started when
    fn one_slot(users: &[(&str, f64)], mut past: Trainings, hours: f64) -> Vec<(String, f64)> {
        let (sample, mut now, mut starts) = (sample(), 0.0, vec![]);
        while now < hours * HOUR {
            let mut queued = users.iter().map(|(user, _)| Experiment { owner: Some(user.to_string()), ..sample.clone() }).collect();
            let user = by_time(&past, now).next(&mut queued).unwrap().owner.unwrap();
            let length = users.iter().find(|(name, _)| *name == user).unwrap().1 * HOUR;
            past.push((Some(user.clone()), now, Some(now + length)));
            starts.push((user, now / HOUR));
            now += length;
        }
        starts
    }

    /// Ablations of 20 minutes beside trainings of 10 hours: 23 or 24 to one, 7.75 hours of them. Less than 10, since bob's
    /// time has decayed when it is compared: alice is level at T with 1 - 2^(-T/24) = 2^(-T/24) (1 - 2^(-10/24))
    #[test]
    fn short_trainings_get_their_share_beside_long_ones() {
        let starts = one_slot(&[("bob", 10.0), ("alice", 1.0 / 3.0)], vec![], 30.0 * 24.0);
        let ablations: Vec<usize> = starts.split(|(user, _)| user == "bob").skip(1).map(<[_]>::len).collect();
        assert!(ablations.len() > 30 && ablations[..ablations.len() - 1].iter().all(|n| (23..=24).contains(n)), "{ablations:?}");
    }

    /// Carol trained for 10 hours, alice never did and queues one short training after the other: carol's turn comes
    /// before alice used 10 hours, and comes again
    #[test]
    fn by_time_nobody_starves_beside_one_who_keeps_submitting() {
        let past = vec![(Some("carol".to_string()), -10.0 * HOUR, Some(0.0))];
        let carols: Vec<f64> = one_slot(&[("alice", 0.02), ("carol", 1.0)], past, 48.0).into_iter().filter(|s| s.0 == "carol").map(|s| s.1).collect();
        assert!(carols[0] > 7.0 && carols[0] < 10.0 && carols.len() > 15, "{carols:?}");
        assert!(carols.windows(2).all(|w| w[1] - w[0] < 2.1), "{carols:?}");
    }

    /// Four slots free at once and level users, one of them a second ahead: two each. Those who are far apart are not
    /// level: the four go to the one who used less
    #[test]
    fn level_users_share_the_slots_that_are_free_at_once() {
        let sample = sample();
        let four = |alice: f64, bob: f64| {
            let past = vec![(Some("alice".to_string()), -alice, Some(0.0)), (Some("bob".to_string()), -bob, Some(0.0))];
            let of = |owner: &str| Experiment { owner: Some(owner.into()), ..sample.clone() };
            let queued: Vec<_> = (0..8).map(|i| of(if i < 4 { "alice" } else { "bob" })).collect();
            // All in one tick; then each in a tick of its own, which reads the trainings that run by then
            let mut one = by_time(&past, 0.0);
            let mut waiting = queued.clone();
            let at_once: Vec<_> = (0..4).map(|_| one.next(&mut waiting).inspect(|e| one.started(e)).unwrap().owner.unwrap()).collect();
            let (mut waiting, mut log) = (queued, past);
            for i in 0..4 {
                let e = by_time(&log, i as f64).next(&mut waiting).unwrap();
                log.push((e.owner, i as f64, None));
            }
            assert_eq!(at_once, log[2..].iter().map(|t| t.0.clone().unwrap()).collect::<Vec<_>>());
            at_once
        };
        assert_eq!(four(HOUR, HOUR), ["alice", "bob", "alice", "bob"]);
        assert_eq!(four(HOUR + 1.0, HOUR), ["bob", "alice", "bob", "alice"]);
        assert_eq!(four(9.0 * HOUR, HOUR), ["bob"; 4]);
    }

    /// The time of a training: whole at first, half of it a day later, no jump at its end, at least `ADVANCE` while it
    /// runs and its real length after that
    #[test]
    fn used_time_is_measured_and_halves_in_a_day() {
        let time = |since: f64, until: Option<f64>, now: f64| used(vec![(None, since, until)], now)[&None].1;
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3 * b.abs().max(1e-6), "{a} is not {b}");
        near(time(0.0, Some(60.0), 60.0), 60.0);
        near(time(0.0, None, 60.0), ADVANCE);
        near(time(0.0, None, 10.0 * HOUR), time(0.0, Some(10.0 * HOUR), 10.0 * HOUR));
        near(time(0.0, Some(10.0 * HOUR), 34.0 * HOUR), time(0.0, None, 10.0 * HOUR) / 2.0);
        // In two halves it is the same as in one
        let halves = |now| used(vec![(None, 0.0, Some(5.0 * HOUR)), (None, 5.0 * HOUR, Some(10.0 * HOUR))], now)[&None].1;
        near(halves(20.0 * HOUR), time(0.0, Some(10.0 * HOUR), 20.0 * HOUR));
        // The clock was set back while it ran, or since
        assert_eq!((time(100.0, Some(50.0), 200.0), time(100.0, Some(200.0), 50.0)), (0.0, 0.0));
    }
}
