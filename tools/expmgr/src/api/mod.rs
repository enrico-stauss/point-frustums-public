//! The HTTP API (JSON, used by the web UI, the CLI and agents) and the embedded web UI.

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{ConnectInfo, Path as UrlPath, Query, Request, State};
use axum::Extension;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::app::{App, CreateRequest};
use crate::db::{Experiment, Status};
use crate::users::{Actor, Owned};
use crate::{environment, git, metrics, procs};

mod assets;
mod access;
mod artifacts;
mod experiments;
mod queue;
mod rundata;
mod analysis;
mod jobs;
mod groups;
mod system;
mod events;
mod hosts;
mod submit;

use assets::*;
use access::*;
use artifacts::*;
use experiments::*;
use queue::*;
use rundata::*;
use analysis::*;
use jobs::*;
use groups::*;
use system::*;
use events::*;
use hosts::*;
use submit::*;

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        let msg = format!("{e:#}");
        let code = match e.downcast_ref::<Owned>() {
            // The guard, and nothing else: the web UI asks whether to force it, then sends the request again
            Some(owned) if owned.forcible => StatusCode::LOCKED,
            Some(_) => StatusCode::FORBIDDEN,
            None if msg.starts_with("no experiment named") => StatusCode::NOT_FOUND,
            None => StatusCode::BAD_REQUEST,
        };
        ApiError(code, msg)
    }
}

type ApiResult<T> = Result<T, ApiError>;

type S = State<Arc<App>>;

pub fn router(app: Arc<App>) -> Router {
    let api = Router::new()
        .route("/experiments", get(list).post(create))
        .route("/experiments/{group}/{name}", get(show).patch(patch).delete(delete))
        .route("/experiments/{group}/{name}/config", get(get_config).put(put_config))
        .route("/experiments/{group}/{name}/view", get(get_view).put(put_view))
        .route("/experiments/{group}/{name}/validate", post(validate))
        .route("/experiments/{group}/{name}/start", post(start))
        .route("/experiments/{group}/{name}/stop", post(stop))
        .route("/experiments/{group}/{name}/place", post(place))
        .route("/experiments/{group}/{name}/rebase", post(rebase))
        .route("/experiments/{group}/{name}/diff", get(diff))
        .route("/experiments/{group}/{name}/log", get(log))
        .route("/experiments/{group}/{name}/tags", get(tags))
        .route("/experiments/{group}/{name}/scalars", get(scalars))
        .route("/experiments/{group}/{name}/events", get(events))
        .route("/experiments/{group}/{name}/pointclouds", get(pointclouds).delete(pointclouds_delete))
        .route("/experiments/{group}/{name}/pointclouds/{id}/points", get(pointcloud_points))
        .route("/experiments/{group}/{name}/pointclouds/{id}", axum::routing::delete(pointcloud_delete))
        .route("/experiments/{group}/{name}/pointclouds/{id}/boxes", get(pointcloud_boxes))
        .route("/experiments/{group}/{name}/images", get(images))
        .route("/experiments/{group}/{name}/images/{id}", get(image))
        .route("/experiments/{group}/{name}/artifacts", get(artifacts_list).delete(artifacts_delete))
        .route("/experiments/{group}/{name}/artifacts/{id}", get(artifact).delete(artifact_delete))
        .route("/views", get(views_list))
        .route("/views/{id}/document", get(view_document))
        .route("/experiments/{group}/{name}/checkpoints", get(checkpoints))
        .route("/experiments/{group}/{name}/pull", post(pull))
        .route("/experiments/{group}/{name}/render", post(render))
        .route("/experiments/{group}/{name}/render-info", get(render_info))
        .route("/experiments/{group}/{name}/ledgers", get(ledgers_of).post(ledger_create))
        .route("/experiments/{group}/{name}/ledgers/{file}", get(ledger_load).delete(ledger_delete))
        .route("/experiments/{group}/{name}/ledgers/{file}/frames/{idx}", get(ledger_frame))
        .route("/experiments/{group}/{name}/ledgers/{file}/frames/{idx}/points", get(ledger_points))
        .route("/submissions", post(submit))
        .route("/submissions/known", post(submission_known))
        .route("/ledgers", get(ledgers_all))
        .route("/camera-file", get(camera_file))
        .route("/experiments/{group}/{name}/config-from", get(config_from))
        .route("/experiments/{group}/{name}/config-docs", get(config_docs))
        .route("/config-tree", post(config_tree))
        .route("/config-table", get(config_table))
        .route("/groups", get(groups).post(create_group))
        .route("/groups/{group}", axum::routing::patch(patch_group).delete(delete_group))
        .route("/groups/{group}/deletion", get(group_deletion).post(group_deletion_start))
        .route("/groups/{group}/rebase", post(rebase_group))
        .route("/storage", get(storage))
        .route("/datasets", get(datasets))
        .route("/datasets/refresh", post(datasets_refresh))
        .route("/datasets/{family}/{version}", get(dataset))
        .route("/ignored-runs/{run}", axum::routing::delete(restore_run))
        .route("/queue", put(reorder))
        .route("/queue/hold", post(queue_hold).delete(queue_release))
        .route("/experiments/{group}/{name}/resume", post(resume))
        .route("/experiments/{group}/{name}/restart", post(restart))
        .route("/jobs", get(jobs).post(job_run))
        .route("/jobs/{id}", get(job))
        .route("/jobs/{id}/cancel", post(job_cancel))
        .route("/jobs/{id}/log", get(job_log))
        .route("/job-kinds", get(job_kinds))
        .route("/job-kinds/{kind}/check", post(job_check))
        .route("/hosts", get(hosts_list).post(host_add))
        .route("/plugins", get(plugins_list))
        .route("/ssh-entries", get(ssh_entries))
        .route("/hosts/{alias}", axum::routing::patch(host_patch).delete(host_delete))
        .route("/hosts/{alias}/check", post(host_check))
        .route("/hosts/{alias}/start", post(host_start))
        .route("/hosts/{alias}/stop", post(host_stop))
        .route("/import", post(import))
        .route("/system", get(system))
        .route("/events", get(events_feed))
        .route("/reload", post(reload))
        .route("/refs", get(refs))
        .route("/config-files", get(config_files))
        .route("/compare", get(compare))
        .route("/environments", get(environments))
        .route("/pair", post(pair))
        .route("/sessions", get(sessions))
        .route("/sessions/{id}", axum::routing::delete(revoke))
        .layer(middleware::from_fn_with_state(app.clone(), auth));
    Router::new()
        .route("/", get(index))
        .route("/login", get(login_page).post(login_form))
        .route("/logout", get(logout))
        .route("/js/{file}", get(js_module))
        .route("/charts.js", get(|| async { asset("charts.js", CHARTS_JS, "text/javascript") }))
        .route("/viewer.js", get(|| async { asset("viewer.js", VIEWER_JS, "text/javascript") }))
        .route("/duel.js", get(|| async { asset("duel.js", DUEL_JS, "text/javascript") }))
        .route("/levels.js", get(|| async { asset("levels.js", LEVELS_JS, "text/javascript") }))
        .route("/cameras.js", get(|| async { asset("cameras.js", CAMERAS_JS, "text/javascript") }))
        .route("/vendor/codemirror.js", get(|| async { asset("vendor/codemirror.js", CODEMIRROR_JS, "text/javascript") }))
        .route("/vendor/codemirror.css", get(|| async { asset("vendor/codemirror.css", CODEMIRROR_CSS, "text/css") }))
        .route("/style.css", get(|| async { asset("style.css", STYLE, "text/css") }))
        .route("/icon.svg", get(|| async { asset("icon.svg", ICON, "image/svg+xml") }))
        .nest("/api", api)
        .layer(tower_http::compression::CompressionLayer::new())
        .layer(middleware::from_fn_with_state(app.clone(), read_only))
        .layer(middleware::from_fn(whole_if_small))
        .layer(middleware::from_fn_with_state(app.clone(), network))
        .with_state(app)
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> ApiResult<T> {
    Ok(tokio::task::spawn_blocking(f).await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??)
}
