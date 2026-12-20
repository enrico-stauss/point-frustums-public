//! The queue: order and hold

use super::*;

pub(super) async fn queue_hold(State(app): S) -> ApiResult<Json<Value>> {
    app.hold_queue()?;
    Ok(Json(json!({"held": true})))
}

#[derive(Deserialize)]
pub(super) struct ReleaseQuery {
    /// 1: resume the interrupted trainings of the hold first
    resume: Option<u8>,
}

pub(super) async fn queue_release(State(app): S, Query(q): Query<ReleaseQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(app.release_queue(q.resume == Some(1)).await?))
}

#[derive(Deserialize)]
pub(super) struct ReorderBody {
    order: Vec<String>,
}

pub(super) async fn reorder(State(app): S, Json(b): Json<ReorderBody>) -> ApiResult<Json<Value>> {
    app.db().reorder(&b.order)?;
    Ok(Json(json!({"ok": true})))
}
