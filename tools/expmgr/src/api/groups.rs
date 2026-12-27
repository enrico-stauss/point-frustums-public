//! Experiment groups: list, create, change, delete (empty, or with its experiments), rebase

use super::*;

pub(super) async fn groups(State(app): S) -> ApiResult<Json<Value>> {
    let db = app.db();
    let experiments = db.list(true)?;
    let mut out = vec![];
    for g in db.groups()? {
        let n = experiments.iter().filter(|e| e.group == g.name && !e.archived).count();
        let mut v = serde_json::to_value(&g).unwrap();
        v["count"] = json!(n);
        // The job that deletes it now
        v["deleting"] = json!(crate::app::group_deletion_job(&db, &g.name)?);
        out.push(v);
    }
    Ok(Json(Value::Array(out)))
}

#[derive(Deserialize)]
pub(super) struct GroupBody {
    name: String,
    #[serde(default)]
    description: String,
}

pub(super) async fn create_group(State(app): S, Json(b): Json<GroupBody>) -> ApiResult<Json<Value>> {
    let db = app.db();
    db.ensure_group(&b.name)?;
    if !b.description.is_empty() {
        db.set_group_description(&b.name, &b.description)?;
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
pub(super) struct GroupPatch {
    /// The id of the baseline experiment; "" clears it
    baseline: Option<String>,
    description: Option<String>,
}

pub(super) async fn patch_group(State(app): S, UrlPath(group): UrlPath<String>, Json(b): Json<GroupPatch>) -> ApiResult<Json<Value>> {
    let db = app.db();
    if let Some(baseline) = b.baseline {
        db.set_baseline(&group, if baseline.is_empty() { None } else { Some(&baseline) })?;
    }
    if let Some(d) = b.description {
        db.set_group_description(&group, &d)?;
    }
    Ok(Json(json!({"ok": true})))
}

pub(super) async fn delete_group(State(app): S, UrlPath(group): UrlPath<String>) -> ApiResult<Json<Value>> {
    app.db().delete_group(&group)?;
    Ok(Json(json!({"ok": true})))
}

/// What deleting the group with its experiments would take, and the code that confirms it
pub(super) async fn group_deletion(State(app): S, UrlPath(group): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(blocking(move || app.group_deletion(&group)).await?))
}

#[derive(Deserialize)]
pub(super) struct GroupDeletionBody {
    /// `confirm` of the GET: exactly the experiments listed there, in the state they had
    confirm: String,
    /// Also their run directories
    #[serde(default)]
    with_run: bool,
}

/// Delete the group with the experiments that were listed, in the background → {job}
pub(super) async fn group_deletion_start(State(app): S, UrlPath(group): UrlPath<String>, by: Actor, Json(b): Json<GroupDeletionBody>) -> ApiResult<Json<Value>> {
    let job = blocking(move || app.delete_group_job(&group, &b.confirm, b.with_run, &by)).await?;
    Ok(Json(json!({"job": job})))
}

pub(super) async fn rebase_group(State(app): S, UrlPath(group): UrlPath<String>, by: Actor, body: Option<Json<RebaseBody>>) -> ApiResult<Json<Value>> {
    let onto = body.map(|b| b.0).unwrap_or_default().onto;
    Ok(Json(json!({"job": app.rebase_group_job(&group, onto.as_deref(), &by)?})))
}
