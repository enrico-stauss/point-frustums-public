//! The time axis of the charts: how long a run had trained when it logged a point. It is to show how fast a run
//! trains, so it counts from the start of the first launch, and a resume goes on at the time of its checkpoint: neither
//! the pause, nor the start-up of the new launch, nor the work after the checkpoint that was thrown away counts.

use anyhow::Result;
use rusqlite::{Connection, params};

use crate::metrics::Series;

/// What a store records of training itself: heartbeats and the bounds of epochs and validations
const TRAINING: &str = "SELECT wall_time, step FROM progress UNION ALL SELECT wall_time, step FROM events \
    WHERE kind IN ('train_epoch_start', 'train_epoch_end', 'val_start', 'val_end')";

/// Training without a pause: at the wall time `wall` the run had trained for `elapsed` seconds
struct Stretch {
    wall: f64,
    elapsed: f64,
}

/// The default one knows no times
#[derive(Default)]
pub struct Clock {
    stretches: Vec<Stretch>,
    /// What it counts from: "launch", or "first_point" if the store records no launch (an import from TensorBoard: a
    /// pause cannot be told from slow training then and stays in). None: no point has a usable wall time
    pub from: Option<&'static str>,
}

impl Clock {
    pub fn of(conn: &Connection) -> Result<Clock> {
        let (start, resumes) = launches(conn)?;
        let (start, from) = match start {
            Some(t) => (Some(t), "launch"),
            None => (conn.query_row("SELECT MIN(wall_time) FROM scalars WHERE wall_time > 0", [], |r| r.get(0))?, "first_point"),
        };
        let stretches = Vec::from_iter(start.map(|wall| Stretch { wall, elapsed: 0.0 }));
        let mut clock = Clock { stretches, from: start.map(|_| from) };
        for (i, &(launched, step)) in resumes.iter().enumerate() {
            let next = resumes.get(i + 1).map_or(f64::MAX, |r| r.0);
            let first = format!("SELECT MIN(wall_time) FROM ({TRAINING}) WHERE wall_time >= ? AND wall_time < ?");
            let Some(wall) = conn.query_row(&first, params![launched, next], |r| r.get::<_, Option<f64>>(0))? else {
                continue; // it ended before it trained
            };
            // The checkpoint's time: the last record before the launch of a step the checkpoint has
            let kept = format!("SELECT MAX(wall_time) FROM ({TRAINING}) WHERE wall_time < ? AND step <= ?");
            let kept: Option<f64> = conn.query_row(&kept, params![launched, step], |r| r.get(0))?;
            let elapsed = kept.and_then(|t| clock.at(t)).unwrap_or(0.0);
            clock.stretches.push(Stretch { wall, elapsed });
        }
        Ok(clock)
    }

    /// The seconds trained at a wall time; None without a usable one
    fn at(&self, wall: f64) -> Option<f64> {
        if !wall.is_finite() || wall <= 0.0 {
            return None;
        }
        let Some(i) = self.stretches.iter().rposition(|s| s.wall <= wall) else {
            return self.stretches.first().map(|s| s.elapsed); // logged while the first launch was starting up
        };
        let elapsed = self.stretches[i].elapsed + wall - self.stretches[i].wall;
        // In the pause the clock stands
        Some(self.stretches.get(i + 1).map_or(elapsed, |next| elapsed.min(next.elapsed)))
    }

    /// The points of a series with the seconds trained: [step, wall_time, value, elapsed]. The time never goes back over
    /// the steps, whatever the system clock did
    pub fn stamp(&self, series: Series) -> Vec<(i64, f64, Option<f64>, Option<f64>)> {
        let mut latest = 0.0;
        let mut forward = |t: f64| {
            latest = t.max(latest);
            latest
        };
        series.into_iter().map(|(step, wall, value)| (step, wall, value, self.at(wall).map(&mut forward))).collect()
    }
}

/// The start of the first launch, and every later one with the step of the checkpoint it goes on from. A launch that
/// was not told to resume (a config that names its checkpoint itself) goes on from everything before it. One without a
/// usable wall time is as if it was not recorded
fn launches(conn: &Connection) -> Result<(Option<f64>, Vec<(f64, i64)>)> {
    let mut stmt = conn.prepare("SELECT kind, wall_time, step FROM events WHERE kind IN ('resume', 'fit_start') AND wall_time > 0 AND wall_time < 9e999 ORDER BY rowid")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, Option<i64>>(2)?)))?;
    let (mut start, mut later) = (None, vec![]);
    let mut resuming = false;
    for row in rows {
        let (kind, wall, step) = row?;
        if kind == "resume" {
            resuming = start.is_some();
            later.extend(start.map(|_| (wall, step.unwrap_or(i64::MAX))));
            continue;
        }
        if start.is_none() {
            start = Some(wall);
        } else if !resuming {
            later.push((wall, i64::MAX));
        }
        resuming = false;
    }
    Ok((start, later))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{downsample, scalars, tests::store};

    const DAY: f64 = 86_400.0;

    fn event(conn: &Connection, wall: f64, kind: &str, step: i64) {
        conn.execute("INSERT INTO events VALUES (?, ?, ?, NULL, NULL)", params![wall, kind, step]).unwrap();
    }

    /// Steps `from..=to`, one per 10 s, each logged and with a heartbeat; returns the wall time of the last one
    fn train(conn: &Connection, mut wall: f64, from: i64, to: i64) -> f64 {
        conn.execute("INSERT OR IGNORE INTO tags VALUES (1, 'loss')", []).unwrap();
        event(conn, wall, "train_epoch_start", from - 1);
        for step in from..=to {
            wall += 10.0;
            conn.execute("INSERT INTO scalars VALUES (1, ?, ?, 0.5)", params![step, wall]).unwrap();
            conn.execute("INSERT INTO progress VALUES (?, ?, 0, 'train', NULL, NULL)", params![wall, step]).unwrap();
        }
        wall
    }

    /// What `MetricsStore.truncate_after` and the launcher do at a resume, then the start of the fit 60 s later
    fn resume(conn: &Connection, wall: f64, step: i64) {
        resume_at(conn, wall, step);
        event(conn, wall + 60.0, "fit_start", 0);
    }

    fn resume_at(conn: &Connection, wall: f64, step: i64) {
        for table in ["scalars", "progress"] {
            conn.execute(&format!("DELETE FROM {table} WHERE step > ?"), [step]).unwrap();
        }
        event(conn, wall, "resume", step);
    }

    /// step -> seconds trained
    fn elapsed(conn: &Connection) -> Vec<(i64, Option<f64>)> {
        let points = Clock::of(conn).unwrap().stamp(scalars(conn, "loss").unwrap());
        points.into_iter().map(|(step, _, _, t)| (step, t)).collect()
    }

    /// A run of 10 s per step that began 30 s after its launch
    fn steady(steps: std::ops::RangeInclusive<i64>) -> Vec<(i64, Option<f64>)> {
        steps.map(|s| (s, Some(30.0 + 10.0 * s as f64))).collect()
    }

    #[test]
    fn time_counts_from_the_launch_not_from_the_first_point() {
        for day in [1.0, 9.0] {
            let conn = store();
            event(&conn, day * DAY, "fit_start", 0);
            train(&conn, day * DAY + 30.0, 1, 4);
            assert_eq!(elapsed(&conn), steady(1..=4));
            assert_eq!(Clock::of(&conn).unwrap().from, Some("launch"));
        }
    }

    #[test]
    fn a_launch_without_a_usable_time_does_not_count() {
        let conn = store();
        for wall in [0.0, -1.0, f64::INFINITY] {
            event(&conn, wall, "fit_start", 0);
        }
        train(&conn, DAY, 1, 4);
        assert_eq!(elapsed(&conn), (1..=4).map(|s| (s, Some(10.0 * (s - 1) as f64))).collect::<Vec<_>>());
        assert_eq!(Clock::of(&conn).unwrap().from, Some("first_point"));
    }

    #[test]
    fn a_resumed_run_reads_like_one_that_never_stopped() {
        let conn = store();
        event(&conn, DAY, "fit_start", 0);
        // Stopped at step 7, the checkpoint is of step 4: 5 to 7 run again, a day later
        let end = train(&conn, DAY + 30.0, 1, 7);
        event(&conn, end + 1.0, "exception", 7);
        resume(&conn, 2.0 * DAY, 4);
        train(&conn, 2.0 * DAY + 200.0, 5, 8);
        assert_eq!(elapsed(&conn), steady(1..=8));
        // Again, and before it a launch that failed while starting up
        resume(&conn, 3.0 * DAY, 6);
        event(&conn, 3.0 * DAY + 900.0, "exception", 0);
        resume(&conn, 4.0 * DAY, 6);
        train(&conn, 4.0 * DAY + 100.0, 7, 9);
        assert_eq!(elapsed(&conn), steady(1..=9));
        // From an older checkpoint than the last resume (the newest ones did not load)
        resume(&conn, 5.0 * DAY, 2);
        train(&conn, 5.0 * DAY + 100.0, 3, 9);
        assert_eq!(elapsed(&conn), steady(1..=9));
    }

    #[test]
    fn a_resume_within_an_epoch_counts_from_its_first_heartbeat() {
        let conn = store();
        event(&conn, DAY, "fit_start", 0);
        train(&conn, DAY + 30.0, 1, 3);
        resume(&conn, 2.0 * DAY, 3);
        // Lightning starts no epoch then, so the first step has no known duration
        train(&conn, 2.0 * DAY + 200.0, 4, 6);
        conn.execute("DELETE FROM events WHERE kind = 'train_epoch_start' AND step = 3", []).unwrap();
        assert_eq!(elapsed(&conn)[3..], [(4, Some(60.0)), (5, Some(70.0)), (6, Some(80.0))]);
    }

    /// A plain loop loads its checkpoint, and so knows its step, after its launch was recorded
    #[test]
    fn a_resume_recorded_after_its_launch_counts_once() {
        let conn = store();
        event(&conn, DAY, "fit_start", 0);
        let end = train(&conn, DAY + 30.0, 1, 7);
        event(&conn, end, "fit_end", 7);
        for (day, step) in [(2.0, 4), (3.0, 6)] {
            event(&conn, day * DAY - 5.0, "fit_start", 0);
            resume_at(&conn, day * DAY, step);
            train(&conn, day * DAY + 200.0, step + 1, 8);
        }
        assert_eq!(elapsed(&conn), steady(1..=8));
    }

    #[test]
    fn a_second_launch_without_a_resume_goes_on_too() {
        let conn = store();
        event(&conn, DAY, "fit_start", 0);
        train(&conn, DAY + 30.0, 1, 3);
        event(&conn, 2.0 * DAY, "fit_start", 0);
        train(&conn, 2.0 * DAY + 30.0, 4, 6);
        assert_eq!(elapsed(&conn), steady(1..=6));
        // It ran steps again that the store still has: the time waits, it does not go back
        event(&conn, 3.0 * DAY, "fit_start", 0);
        train(&conn, 3.0 * DAY, 1, 2);
        let times: Vec<f64> = elapsed(&conn).into_iter().map(|p| p.1.unwrap()).collect();
        assert_eq!(times, [100.0, 110.0, 110.0, 110.0, 110.0, 110.0]);
    }

    #[test]
    fn without_a_launch_time_counts_from_the_first_point_with_its_pauses() {
        let conn = store();
        let end = train(&conn, DAY, 1, 2);
        train(&conn, end + 3600.0, 3, 3);
        conn.execute("DELETE FROM events", []).unwrap();
        assert_eq!(elapsed(&conn), [(1, Some(0.0)), (2, Some(10.0)), (3, Some(3620.0))]);
        assert_eq!(Clock::of(&conn).unwrap().from, Some("first_point"));
    }

    #[test]
    fn unusable_wall_times_and_a_clock_set_back() {
        let conn = store();
        assert_eq!(elapsed(&conn), [], "nothing logged");
        event(&conn, DAY, "fit_start", 0);
        conn.execute("INSERT INTO tags VALUES (1, 'loss')", []).unwrap();
        for (step, wall) in [(0, DAY - 5.0), (1, DAY + 10.0), (2, 0.0), (3, f64::INFINITY), (4, DAY + 5.0), (5, DAY + 20.0)] {
            conn.execute("INSERT INTO scalars VALUES (1, ?, ?, 0.5)", params![step, wall]).unwrap();
        }
        assert_eq!(elapsed(&conn), [(0, Some(0.0)), (1, Some(10.0)), (2, None), (3, None), (4, Some(10.0)), (5, Some(20.0))]);
        // No point has a wall time, and no launch either: no time at all
        conn.execute_batch("DELETE FROM events; UPDATE scalars SET wall_time = 0").unwrap();
        assert!(elapsed(&conn).iter().all(|p| p.1.is_none()));
        assert_eq!(Clock::of(&conn).unwrap().from, None);
    }

    #[test]
    fn a_downsampled_series_keeps_the_time_of_its_steps() {
        let conn = store();
        event(&conn, DAY, "fit_start", 0);
        train(&conn, DAY + 30.0, 1, 100);
        resume(&conn, 2.0 * DAY, 50);
        train(&conn, 2.0 * DAY + 100.0, 51, 100);
        let points = Clock::of(&conn).unwrap().stamp(downsample(&scalars(&conn, "loss").unwrap(), 10));
        assert_eq!(points.len(), 10);
        assert!(points.iter().all(|&(step, _, _, t)| t == Some(30.0 + 10.0 * step as f64)), "{points:?}");
    }
}
