//! `expmgr new --here`: what the server has of a client's history, then the code it lacks (see app/submit.rs)

use axum::body::HttpBody;
use tokio::io::AsyncWriteExt;

use super::*;
use crate::app::BUNDLE;

#[derive(Deserialize)]
pub(super) struct KnownBody {
    commits: Vec<String>,
}

pub(super) async fn submission_known(State(app): S, Json(b): Json<KnownBody>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({"known": app.known_commits(&b.commits).await?, "max_bytes": app.settings.submit_max})))
}

#[derive(Deserialize)]
pub(super) struct SubmitQuery {
    /// What `POST /experiments` takes, as JSON; `base_ref` and `fetch` do not count
    request: String,
    /// The commit to start from: the only head of the bundle
    commit: String,
}

/// The body: a git bundle, or nothing if the server has the commit
pub(super) async fn submit(State(app): S, by: Actor, Query(q): Query<SubmitQuery>, body: Body) -> ApiResult<Json<Value>> {
    let mut req: CreateRequest = serde_json::from_str(&q.request).map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("request: {e}")))?;
    let dir = app.upload_dir()?;
    let received: ApiResult<()> = async {
        store(body, &dir.join(BUNDLE), app.settings.submit_max).await?;
        Ok(app.receive(&mut req, &dir, &q.commit).await?)
    }
    .await;
    // Not on an async thread: it can be 100 MB and what git unpacked of them. Only a client that leaves meanwhile has it
    // deleted where the request ends
    blocking(move || {
        drop(dir);
        Ok(())
    })
    .await?;
    received?;
    start_creation(&app, req, by)
}

/// Stream a request's body into a file, `max` bytes at most
async fn store(mut body: Body, path: &Path, max: u64) -> ApiResult<()> {
    let failed = |e: std::io::Error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("storing the submission: {e}"));
    let mut file = tokio::fs::File::create(path).await.map_err(failed)?;
    let mut size = 0;
    while let Some(frame) = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await {
        let frame = frame.map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("the submission was cut off: {e}")))?;
        let Ok(data) = frame.into_data() else { continue };
        size += data.len() as u64;
        if size > max {
            return Err(ApiError(StatusCode::PAYLOAD_TOO_LARGE, format!("the submission is larger than the {} MB this server takes", max >> 20)));
        }
        file.write_all(&data).await.map_err(failed)?;
    }
    file.flush().await.map_err(failed)
}
