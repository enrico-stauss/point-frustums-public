//! The key metrics of a run (the manifest's `[[summary]]`) and their comparison with the group's baseline. Two runs
//! are compared at the last epoch both have a value for: their last values may be epochs apart, and steps are not
//! comparable between runs with another batch size or dataset fraction. Where one of them has no epochs, all they share
//! are steps: the last one both have a value for.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::Result;
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::manifest::{Better, Summary};
use crate::metrics;

/// The finite values of one key metric; a run without any has no entry
struct KeyMetric {
    last: f64,
    best: f64,
    n: usize,
    /// Epoch (0-based) -> the last value logged in it; empty for a run that logs no epochs
    by_epoch: BTreeMap<i64, f64>,
    by_step: BTreeMap<i64, f64>,
}

/// The last key both have, with its two values
fn last_common(a: &BTreeMap<i64, f64>, b: &BTreeMap<i64, f64>) -> Option<(i64, f64, f64)> {
    a.iter().rev().find_map(|(at, value)| Some((*at, *value, *b.get(at)?)))
}

impl KeyMetric {
    fn read(conn: &Connection, def: &Summary) -> Result<Option<Self>> {
        let points: Vec<(i64, f64)> =
            metrics::scalars(conn, &def.tag)?.into_iter().filter_map(|(step, _, value)| Some((step, value?))).collect();
        let Some(&(_, last)) = points.last() else { return Ok(None) };
        let values = points.iter().map(|p| p.1);
        let best = match def.better {
            Better::Min => values.fold(f64::INFINITY, f64::min),
            Better::Max => values.fold(f64::NEG_INFINITY, f64::max),
        };
        let epochs = metrics::epochs_of(conn, &def.tag)?;
        let by_epoch = points.iter().filter_map(|&(step, value)| Some((*epochs.get(&step)?, value))).collect();
        Ok(Some(Self { last, best, n: points.len(), by_epoch, by_step: points.into_iter().collect() }))
    }

    /// `{epoch, value, baseline}` at the last common epoch (`{step, ...}` if a run has no epochs), or `{reason}` without
    /// one
    fn versus(&self, baseline: Option<&Self>) -> Value {
        let Some(baseline) = baseline else { return json!({"reason": "the baseline has no readable value of it"}) };
        let unit = if self.by_epoch.is_empty() || baseline.by_epoch.is_empty() { "step" } else { "epoch" };
        let common = if unit == "step" {
            last_common(&self.by_step, &baseline.by_step)
        } else {
            last_common(&self.by_epoch, &baseline.by_epoch)
        };
        match common {
            Some((at, value, base)) => json!({unit: at, "value": value, "baseline": base}),
            None => json!({"reason": format!("there is no {unit} in which both runs have a value")}),
        }
    }
}

/// The key metrics of one run, by the manifest's key
#[derive(Default)]
pub struct KeyMetrics(HashMap<String, KeyMetric>);

impl KeyMetrics {
    /// None without a store (a run that has not started); an error if the store cannot be read (see `open_known`)
    pub fn read(defs: &[Summary], store: &Path) -> Result<Option<Self>> {
        if !store.exists() {
            return Ok(None);
        }
        Ok(Some(Self::from_store(defs, &metrics::open_known(store)?)))
    }

    fn from_store(defs: &[Summary], conn: &Connection) -> Self {
        let read = |def: &Summary| Some((def.key.clone(), KeyMetric::read(conn, def).ok()??));
        Self(defs.iter().filter_map(read).collect())
    }

    /// `{key: {last, best, n, vs_baseline?}}`; `vs_baseline` only where there is a baseline to compare with
    pub fn json(&self, baseline: Option<&Self>) -> Value {
        let entry = |(key, m): (&String, &KeyMetric)| {
            let mut v = json!({"last": m.last, "best": m.best, "n": m.n});
            if let Some(b) = baseline {
                v["vs_baseline"] = m.versus(b.0.get(key));
            }
            (key.clone(), v)
        };
        Value::Object(self.0.iter().map(entry).collect())
    }
}

#[cfg(test)]
mod tests {
    use rusqlite::params;

    use super::*;

    const STEPS_PER_EPOCH: i64 = 10;

    /// The metrics of a run that logged these (step, epoch, value) in this order
    fn run(points: &[(i64, Option<i64>, f64)]) -> KeyMetrics {
        let conn = metrics::tests::store();
        conn.execute_batch("INSERT INTO tags VALUES (1, 'epoch'), (2, 'val/acc')").unwrap();
        for (step, epoch, value) in points {
            let log = |tag: i64, v: Option<f64>| {
                conn.execute("INSERT INTO scalars VALUES (?, ?, 0, ?)", params![tag, step, v]).unwrap();
            };
            if let Some(epoch) = epoch {
                log(1, Some(*epoch as f64));
            }
            log(2, value.is_finite().then_some(*value)); // as the store writes NaN
        }
        let def = Summary { key: "acc".into(), tag: "val/acc".into(), label: None, better: Better::Max, digits: 4 };
        KeyMetrics::from_store(&[def], &conn)
    }

    /// One value at the end of each of these epochs
    fn epochs(values: &[(i64, f64)]) -> KeyMetrics {
        run(&values.iter().map(|&(e, v)| ((e + 1) * STEPS_PER_EPOCH - 1, Some(e), v)).collect::<Vec<_>>())
    }

    fn versus(run: &KeyMetrics, baseline: &KeyMetrics) -> Value {
        run.json(Some(baseline))["acc"]["vs_baseline"].clone()
    }

    #[test]
    fn runs_of_different_length_are_compared_at_the_shorter_ones_last_epoch() {
        let short = epochs(&[(0, 0.1), (1, 0.3)]);
        let long = epochs(&[(0, 0.2), (1, 0.25), (2, 0.6)]);
        assert_eq!(versus(&short, &long), json!({"epoch": 1, "value": 0.3, "baseline": 0.25}));
        assert_eq!(versus(&long, &short), json!({"epoch": 1, "value": 0.25, "baseline": 0.3}));
        assert_eq!(long.json(Some(&short))["acc"]["last"], 0.6, "the run's own last value stays");
        assert_eq!(long.json(None)["acc"], json!({"last": 0.6, "best": 0.6, "n": 3}));
    }

    #[test]
    fn epochs_are_matched_not_steps() {
        // Half the steps per epoch, and validated every second epoch only
        let small = run(&[(9, Some(1), 0.4), (19, Some(3), 0.5)]);
        let baseline = epochs(&[(0, 0.1), (1, 0.2), (2, 0.3)]);
        assert_eq!(versus(&small, &baseline), json!({"epoch": 1, "value": 0.4, "baseline": 0.2}));
    }

    #[test]
    fn the_last_value_of_an_epoch_counts() {
        // Two validations per epoch; step 19 was logged again after a resume
        let run = run(&[(4, Some(0), 0.1), (9, Some(0), 0.2), (14, Some(1), 0.3), (19, Some(1), 0.4), (19, Some(1), 0.5)]);
        assert_eq!(versus(&run, &epochs(&[(1, 0.1)])), json!({"epoch": 1, "value": 0.5, "baseline": 0.1}));
    }

    #[test]
    fn an_epoch_of_nan_has_no_value() {
        let diverged = epochs(&[(0, 0.1), (1, 0.2), (2, f64::NAN)]);
        let baseline = epochs(&[(0, 0.3), (1, 0.4), (2, 0.5)]);
        assert_eq!(versus(&diverged, &baseline), json!({"epoch": 1, "value": 0.2, "baseline": 0.4}));
        assert_eq!(versus(&baseline, &diverged), json!({"epoch": 1, "value": 0.4, "baseline": 0.2}));
    }

    #[test]
    fn a_run_without_epochs_is_compared_at_the_last_common_step() {
        let plain = run(&[(9, None, 0.1), (19, None, 0.2), (25, None, f64::NAN), (30, None, 0.3)]);
        assert_eq!(versus(&plain, &run(&[(19, None, 0.4), (25, None, 0.5)])), json!({"step": 19, "value": 0.2, "baseline": 0.4}));
        // The other one has epochs, of 10 steps
        let baseline = epochs(&[(0, 0.5), (1, 0.6), (3, 0.8)]);
        assert_eq!(versus(&plain, &baseline), json!({"step": 19, "value": 0.2, "baseline": 0.6}));
        assert_eq!(versus(&baseline, &plain), json!({"step": 19, "value": 0.6, "baseline": 0.2}));
    }

    #[test]
    fn without_a_common_epoch_the_reason_is_given() {
        let baseline = epochs(&[(4, 0.4)]);
        let no_epochs = run(&[(48, None, 0.4)]);
        for (run, baseline, reason) in [
            (&epochs(&[(0, 0.1), (1, 0.2)]), &baseline, "there is no epoch in which both runs have a value"),
            (&no_epochs, &baseline, "there is no step in which both runs have a value"),
            (&baseline, &epochs(&[]), "the baseline has no readable value of it"),
        ] {
            assert_eq!(versus(run, baseline), json!({"reason": reason}));
        }
        assert_eq!(epochs(&[]).json(Some(&baseline)), json!({}), "no value, nothing to compare");
    }
}
