//! The event feed: what happened (status changes of experiments and jobs, the queue's hold), for listeners such as
//! `expmgr watch` and agents

use std::time::Duration;

use super::*;

/// The longest a request waits for a matching event
const MAX_WAIT_S: f64 = 120.0;

#[derive(Deserialize)]
pub(super) struct EventsQuery {
    /// The events after this id (default: the newest, so only what happens from now on)
    after: Option<i64>,
    /// Comma separated kinds or patterns (`experiment.failed`, `experiment.*`, `*.failed`); default: all
    kinds: Option<String>,
    experiment: Option<String>,
    /// Seconds to wait for a matching event when there is none yet (long polling; at most 120)
    wait: Option<f64>,
    limit: Option<usize>,
}

/// `{events, last}`: the matching events oldest first, and the id to pass as `after` next (it moves past the events
/// that did not match, so a filtered listener does not scan them again)
pub(super) async fn events_feed(State(app): S, Query(q): Query<EventsQuery>) -> ApiResult<Json<Value>> {
    let kinds: Vec<String> =
        q.kinds.as_deref().unwrap_or("").split(',').map(str::trim).filter(|k| !k.is_empty()).map(String::from).collect();
    let limit = q.limit.unwrap_or(200).clamp(1, 1000);
    let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(q.wait.unwrap_or(0.0).clamp(0.0, MAX_WAIT_S));
    let mut after = q.after;
    loop {
        // SQLite off the async threads (a request may poll for two minutes)
        let (app2, kinds2, experiment) = (app.clone(), kinds.clone(), q.experiment.clone());
        let (events, last) = blocking(move || {
            let db = app2.db();
            let last = db.last_event()?;
            let from = after.unwrap_or(last);
            Ok((db.events(from, last, &kinds2, experiment.as_deref(), limit)?, last))
        })
        .await?;
        if !events.is_empty() {
            // With the limit reached, the next request goes on after the last event returned
            let next = if events.len() >= limit { events.last().map_or(last, |e| e.id) } else { last };
            return Ok(Json(json!({"events": events, "last": next})));
        }
        after = Some(last);
        if tokio::time::Instant::now() >= deadline {
            return Ok(Json(json!({"events": [], "last": last})));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}
