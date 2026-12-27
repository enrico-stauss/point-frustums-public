//! Detached jobs and the job kinds of the manifest

use super::*;

#[derive(Deserialize)]
pub(super) struct JobsQuery {
    experiment: Option<String>,
    limit: Option<usize>,
}

/// Jobs as JSON, the running ones with their progress (App::job_progress)
pub(super) fn jobs_json(app: &App, jobs: Vec<crate::db::Job>) -> Value {
    Value::Array(
        jobs.into_iter()
            .map(|j| {
                let mut v = serde_json::to_value(&j).unwrap();
                if j.status == "running" {
                    if let Some(p) = app.job_progress(&j) {
                        v["progress"] = p;
                    }
                }
                // Detached jobs can be cancelled, and their log read while they run
                v["detached"] = json!(j.spec.is_some());
                v
            })
            .collect(),
    )
}

pub(super) async fn jobs(State(app): S, Query(q): Query<JobsQuery>) -> ApiResult<Json<Value>> {
    // The rows first: the DB lock is released before jobs_json (which may read the DB itself)
    let jobs = app.db().jobs(q.experiment.as_deref(), q.limit.unwrap_or(30).min(500))?;
    Ok(Json(jobs_json(&app, jobs)))
}

pub(super) async fn job(State(app): S, UrlPath(id): UrlPath<i64>) -> ApiResult<Json<Value>> {
    let job = app.db().job(id)?.ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such job".into()))?;
    let spec = job.spec.clone();
    let mut v = jobs_json(&app, vec![job])[0].take();
    v["spec"] = spec.unwrap_or(Value::Null);
    Ok(Json(v))
}

pub(super) async fn job_cancel(State(app): S, UrlPath(id): UrlPath<i64>, by: Actor) -> ApiResult<Json<Value>> {
    let refused = |e: anyhow::Error| if e.is::<Owned>() { e.into() } else { ApiError(StatusCode::CONFLICT, format!("{e:#}")) };
    let status = app.cancel_job(id, &by).await.map_err(refused)?;
    Ok(Json(json!({ "status": status })))
}

#[derive(Deserialize)]
pub(super) struct JobLogQuery {
    tail: Option<u64>,
}

pub(super) async fn job_log(State(app): S, UrlPath(id): UrlPath<i64>, Query(q): Query<JobLogQuery>) -> ApiResult<Json<Value>> {
    Ok(Json(app.job_log(id, q.tail.unwrap_or(60_000).min(2_000_000))?))
}

/// The jobs of the manifest (`[[jobs]]`), with their parameters, scope, slot and the data type they produce
pub(super) async fn job_kinds(State(app): S) -> Json<Value> {
    Json(json!(app.manifest().jobs))
}

pub(super) async fn job_check(State(app): S, UrlPath(kind): UrlPath<String>, Json(mut req): Json<crate::jobs::JobRequest>) -> ApiResult<Json<Value>> {
    req.kind = kind;
    Ok(Json(app.check_with_locks(app.check_job(&req).await?)?))
}

pub(super) async fn job_run(State(app): S, Json(req): Json<crate::jobs::JobRequest>) -> Result<Json<Value>, Response> {
    match app.run_job(&req).await {
        Ok(id) => Ok(Json(json!({"job": id}))),
        // Not enough disk space: 409 with the numbers
        Err(e) => Err(match e.downcast_ref::<crate::locks::Refused>() {
            Some(r) => (StatusCode::CONFLICT, Json(json!({"error": r.message, "disk_check": r.disk}))).into_response(),
            None => ApiError::from(e).into_response(),
        }),
    }
}
