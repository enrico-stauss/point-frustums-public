//! Hosts: list, add, change, remove, check; start and stop a colab host's runtime

use std::collections::BTreeMap;

use serde_json::Map;

use super::*;
use crate::hosts::{self, Host, HostChange};

fn no_host(alias: &str) -> ApiError {
    let fix = format!("add it with `expmgr host add {alias} --workdir <path>`");
    ApiError(StatusCode::NOT_FOUND, format!("no host named {alias}; {fix}"))
}

pub(super) async fn hosts_list(State(app): S) -> ApiResult<Json<Vec<Value>>> {
    Ok(Json(blocking(move || app.hosts_view()).await?))
}

#[derive(Deserialize)]
pub(super) struct HostBody {
    alias: String,
    workdir: String,
    gpus: Option<i64>,
    #[serde(default)]
    build_env: BTreeMap<String, String>,
    #[serde(flatten)]
    costs: Map<String, Value>,
    slots: Option<i64>,
    #[serde(default)]
    kind: hosts::Kind,
    colab_session: Option<String>,
    colab_gpu: Option<String>,
}

pub(super) async fn host_add(State(app): S, Json(b): Json<HostBody>) -> ApiResult<Json<Option<Host>>> {
    Ok(Json(blocking(move || {
        // One transaction: a refused slots value or cost key adds no host
        let db = app.db();
        let tx = db.conn.unchecked_transaction()?;
        db.add_host(&b.alias, &b.workdir, b.gpus, &b.build_env)?;
        db.update_host(&b.alias, &HostChange { slots: b.slots, ..Default::default() })?;
        db.set_kind(&b.alias, b.kind, b.colab_session.as_deref(), b.colab_gpu.as_deref())?;
        db.patch_host_costs(&b.alias, &b.costs)?;
        tx.commit()?;
        drop(db);
        app.refresh_host(&b.alias, false)?;
        app.db().host(&b.alias)
    })
    .await?))
}

/// Changes only the fields it names; the check's fields (cuda_arch, last_seen, last_status) are the server's
pub(super) async fn host_patch(
    State(app): S,
    UrlPath(alias): UrlPath<String>,
    Json(b): Json<HostChange>,
) -> ApiResult<Json<Host>> {
    let a = alias.clone();
    let host = blocking(move || {
        let db = app.db();
        let tx = db.conn.unchecked_transaction()?;
        if !db.update_host(&a, &b)? {
            return Ok(None);
        }
        db.patch_host_costs(&a, &b.costs)?;
        tx.commit()?;
        drop(db);
        app.refresh_host(&a, false)?;
        app.db().host(&a)
    })
    .await?;
    host.map(Json).ok_or_else(|| no_host(&alias))
}

pub(super) async fn host_delete(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Value>> {
    let a = alias.clone();
    match blocking(move || app.remove_host(&a)).await? {
        true => Ok(Json(json!({"ok": true}))),
        false => Err(no_host(&alias)),
    }
}

/// Start a colab host's runtime (billed) and give it access to its Drive folder
pub(super) async fn host_start(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.host_start(&alias).await?))
}

/// Stop a colab host's runtime, its Drive token and credentials deleted first
pub(super) async fn host_stop(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.host_stop(&alias).await?))
}

/// Probe the host over ssh and record what it offers; an unreachable host keeps the error as its status
pub(super) async fn host_check(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Host>> {
    let (app2, a) = (app.clone(), alias.clone());
    let host = blocking(move || app2.db().host(&a)).await?.ok_or_else(|| no_host(&alias))?;
    let transport = crate::executor::ssh_host::transport_for(&alias, &app.settings);
    // A colab host is probed only while its session runs: a new connection to a missing one would create a runtime
    let session = crate::executor::ssh_host::colab_of(&host, &app.settings);
    let result = match session {
        Some(c) if !transport.connected().await => match c.guard().await {
            Ok(()) => hosts::probe(&transport, &host.workdir).await,
            Err(e) => Err(e),
        },
        _ => hosts::probe(&transport, &host.workdir).await,
    };
    let (app2, a) = (app.clone(), alias.clone());
    let error = result.as_ref().err().map(|e| format!("{e:#}"));
    let host = blocking(move || {
        app2.db().host_checked(&a, &result)?;
        // The executor takes what a successful check found (GPU architecture and names, driver), and the host is asked
        // at once again; a failed check leaves the executor and its wait as they are
        if result.is_ok() {
            app2.refresh_host(&a, true)?;
        }
        app2.db().host(&a)
    })
    .await?
    .ok_or_else(|| no_host(&alias))?;
    match error {
        Some(e) => Err(ApiError(StatusCode::BAD_GATEWAY, e)),
        None => Ok(Json(host)),
    }
}
