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

/// The entries of the user's ssh configuration, by name, and the keys a new Colab entry can name (`ssh_config.rs`)
pub(super) async fn ssh_entries(State(app): S) -> ApiResult<Json<Value>> {
    let answer = blocking(move || {
        let path = &app.settings.ssh_config;
        Ok(json!({"entries": crate::ssh_config::entries(path), "colab_keys": crate::ssh_config::colab_keys(path)}))
    });
    Ok(Json(answer.await?))
}

/// The plugins installed on the server, for the choice of a host's provider. They are installed with the CLI on the
/// server's machine only
pub(super) async fn plugins_list(State(app): S) -> ApiResult<Json<Vec<Value>>> {
    Ok(Json(blocking(move || Ok(app.plugins_view())).await?))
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
    /// The plugin of its machine, and the values for its fields
    provider: Option<String>,
    #[serde(default)]
    provider_fields: crate::plugins::Fields,
}

pub(super) async fn host_add(State(app): S, Json(mut b): Json<HostBody>) -> ApiResult<Json<Option<Host>>> {
    Ok(Json(blocking(move || {
        if let Some(session) = &b.colab_session {
            crate::ssh_config::check_session(&app.settings.ssh_config, &b.alias, session)?;
        }
        // As a change does: an empty value is one that is not given
        b.provider_fields.retain(|_, v| !v.is_empty());
        if let Some(p) = &b.provider {
            app.check_provider(p, &b.provider_fields)?;
        }
        let plugin = b.provider.is_some();
        anyhow::ensure!(!plugin || b.kind != hosts::Kind::Colab, "a colab host has no other provider");
        anyhow::ensure!(plugin || (b.provider_fields.is_empty() && b.kind != hosts::Kind::Plugin), "name the plugin: `--provider NAME`");
        // One transaction: a refused slots value or cost key adds no host
        let db = app.db();
        let tx = db.conn.unchecked_transaction()?;
        db.add_host(&b.alias, &b.workdir, b.gpus, &b.build_env)?;
        db.update_host(&b.alias, &HostChange { slots: b.slots, ..Default::default() })?;
        db.set_kind(&b.alias, b.kind, b.colab_session.as_deref(), b.colab_gpu.as_deref())?;
        if let Some(p) = &b.provider {
            db.set_provider(&b.alias, p, &b.provider_fields)?;
        }
        db.patch_host_costs(&b.alias, &b.costs)?;
        tx.commit()?;
        drop(db);
        app.refresh_host(&b.alias, false)?;
        app.forget_machine(&b.alias);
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
    if let Some(session) = &b.colab_session {
        app.check_entry(&alias, session).await?;
        app.session_may_change(&alias, session).await?;
    }
    let provider = app.provider_change(&alias, &b).await?;
    let a = alias.clone();
    let host = blocking(move || {
        let db = app.db();
        let tx = db.conn.unchecked_transaction()?;
        if !db.update_host(&a, &b)? {
            return Ok(None);
        }
        if let Some((name, fields)) = &provider {
            db.set_provider(&a, name, fields)?;
        }
        db.patch_host_costs(&a, &b.costs)?;
        tx.commit()?;
        drop(db);
        app.refresh_host(&a, false)?;
        if b.colab_session.is_some() || provider.is_some() {
            app.forget_machine(&a);
        }
        app.ask_machines_soon();
        app.db().host(&a)
    })
    .await?;
    host.map(Json).ok_or_else(|| no_host(&alias))
}

#[derive(Deserialize)]
pub(super) struct DeleteQuery {
    /// Remove a colab host without stopping its runtime
    #[serde(default)]
    leave_runtime: bool,
}

/// Remove a host; a colab host's runtime is stopped first
pub(super) async fn host_delete(State(app): S, UrlPath(alias): UrlPath<String>, Query(q): Query<DeleteQuery>) -> ApiResult<Json<Value>> {
    match app.host_remove(&alias, q.leave_runtime).await? {
        Some(stopped) => Ok(Json(json!({"ok": true, "runtime_stopped": stopped}))),
        None => Err(no_host(&alias)),
    }
}

/// Start a colab host's runtime (billed)
pub(super) async fn host_start(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.host_start(&alias).await?))
}

/// Stop a colab host's runtime, its R2 credentials deleted there first
pub(super) async fn host_stop(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.host_stop(&alias).await?))
}

/// Probe the host over ssh and record what it offers; an unreachable host keeps the error as its status
pub(super) async fn host_check(State(app): S, UrlPath(alias): UrlPath<String>) -> ApiResult<Json<Host>> {
    let (app2, a) = (app.clone(), alias.clone());
    let host = blocking(move || app2.db().host(&a)).await?.ok_or_else(|| no_host(&alias))?;
    let transport = crate::executor::ssh_host::transport_for(&alias, &app.settings);
    // A host is probed only while its machine runs: a new connection to a missing colab session would create a runtime
    let machine = crate::executor::ssh_host::machine::Machine::of(&host, &app.settings);
    let result = match machine {
        Some(m) if !transport.connected().await => match m.guard().await {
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
