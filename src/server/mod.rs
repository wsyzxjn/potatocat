use std::sync::Arc;
use std::time::Duration;

mod compression;
use crate::metrics;
use axum::extract::{DefaultBodyLimit, FromRequest, Path, State, WebSocketUpgrade};
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::info;

use crate::backend::BackendRegistry;
use crate::config::Config;
use crate::error::GatewayError;
use crate::protocol::{
    Protocol, anthropic, chat, decode_json_body, extract_session_header, responses, responses_ws,
};
use crate::store::{DiskResponseStore, unix_now};

#[derive(Clone)]
pub struct AppState {
    pub parsing: Arc<Semaphore>,
    pub api_keys: Arc<Vec<String>>,
    pub max_body_bytes: usize,
    pub backends: Arc<BackendRegistry>,
    pub store: Arc<DiskResponseStore>,
}

pub fn build_router(state: AppState) -> Router {
    let limit = state.max_body_bytes.saturating_add(1024 * 1024);
    Router::new()
        .route("/health", get(health))
        .route("/readyz", get(ready))
        .route("/metrics", get(metrics_json))
        .route(
            "/v1/responses/{id}",
            get(get_response).delete(delete_response),
        )
        .route("/responses/{id}", get(get_response).delete(delete_response))
        .route("/v1/models", get(list_models))
        .route("/v1/usage", get(get_usage))
        .route("/v1/messages", post(handle_anthropic))
        .route("/v1/chat/completions", post(handle_chat))
        .route(
            "/v1/responses",
            post(handle_responses).get(handle_responses_ws),
        )
        .route(
            "/responses",
            post(handle_responses).get(handle_responses_ws),
        )
        .layer(axum::middleware::from_fn(compression::encode))
        .layer(DefaultBodyLimit::max(limit))
        .with_state(state)
}

pub async fn serve(cfg: Config, backends: BackendRegistry) -> Result<(), String> {
    let store = Arc::new(
        DiskResponseStore::new(&cfg.store).map_err(|err| format!("init response store: {err}"))?,
    );
    {
        let prune_store = store.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(600)).await;
                let store_ref = prune_store.clone();
                let _ = tokio::task::spawn_blocking(move || store_ref.prune()).await;
            }
        });
    }

    let max_body_bytes = cfg.server.max_body_mb.saturating_mul(1024 * 1024);
    let state = AppState {
        parsing: Arc::new(Semaphore::new(cfg.server.max_parsing)),
        api_keys: Arc::new(cfg.server.api_keys.clone()),
        max_body_bytes,
        backends: Arc::new(backends),
        store: store.clone(),
    };
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind(&cfg.server.listen)
        .await
        .map_err(|err| format!("failed to bind {}: {err}", cfg.server.listen))?;
    info!(
        listen = %cfg.server.listen,
        store_dir = %store.root_dir().display(),
        "potatocat gateway listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|err| format!("server error: {err}"))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received");
}

fn authenticate(headers: &HeaderMap, configured_keys: &[String]) -> Result<String, GatewayError> {
    if configured_keys.is_empty() {
        return Ok("open".to_string());
    }
    let bearer = headers
        .get("authorization")
        .and_then(|val| val.to_str().ok())
        .and_then(|raw| {
            raw.strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
        })
        .map(str::trim);
    let api_key = headers
        .get("x-api-key")
        .and_then(|val| val.to_str().ok())
        .map(str::trim);

    let provided = bearer
        .or(api_key)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| GatewayError::Unauthorized("missing API key".to_string()))?;

    if !configured_keys.iter().any(|allowed| allowed == provided) {
        return Err(GatewayError::Unauthorized("invalid API key".to_string()));
    }
    let mut hasher = Sha256::new();
    hasher.update(provided.as_bytes());
    let digest = hex::encode(hasher.finalize());
    Ok(format!("key:{}", &digest[..12]))
}

async fn health() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "potatocat",
        "version": env!("CARGO_PKG_VERSION")
    }))
}

async fn ready(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(e) = authenticate(&headers, &state.api_keys) {
        return e.into_response();
    }
    let providers = state.backends.status().await;
    let dir = state.store.root_dir().to_owned();
    let writable = tokio::task::spawn_blocking(move || tempfile::tempfile_in(dir).is_ok())
        .await
        .unwrap_or(false);
    let ready = writable && providers.iter().any(|s| s["ready"] == true);
    let code = if ready {
        http::StatusCode::OK
    } else {
        http::StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({"ready":ready,"store_writable":writable,"providers":providers})),
    )
        .into_response()
}

async fn metrics_json(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(e) = authenticate(&headers, &state.api_keys) {
        return e.into_response();
    }
    Json(json!({"counters":metrics::snapshot(),"providers":state.backends.status().await,
        "gateway_rss_bytes":metrics::rss_bytes(std::process::id()),"claude_rss_bytes":metrics::claude_rss_bytes(),"available_mb":metrics::available_mb(),
        "free_parsers":state.parsing.available_permits()})).into_response()
}

async fn get_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, GatewayError> {
    let scope = authenticate(&headers, &state.api_keys)?;
    let _permit = admit(&state.parsing)?;
    let record = tokio::task::spawn_blocking(move || state.store.get(&scope, &id))
        .await
        .map_err(|err| GatewayError::Internal(err.to_string()))??
        .ok_or_else(|| GatewayError::NotFound("response not found".into()))?;
    Ok(Json(record.response).into_response())
}

async fn delete_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, GatewayError> {
    let scope = authenticate(&headers, &state.api_keys)?;
    let found =
        tokio::task::spawn_blocking(move || state.store.delete(&scope, &id).map(|ok| (id, ok)))
            .await
            .map_err(|err| GatewayError::Internal(err.to_string()))??;
    if !found.1 {
        return Err(GatewayError::NotFound("response not found".into()));
    }
    Ok(Json(json!({"id":found.0,"object":"response.deleted","deleted":true})).into_response())
}

pub(crate) fn admit(parsing: &Arc<Semaphore>) -> Result<OwnedSemaphorePermit, GatewayError> {
    parsing.clone().try_acquire_owned().map_err(|_| {
        metrics::PARSE_BUSY.inc();
        GatewayError::Busy("request parsing capacity exhausted".into())
    })
}
struct Input(String, HeaderMap, Bytes, OwnedSemaphorePermit);
impl FromRequest<AppState> for Input {
    type Rejection = Response;
    async fn from_request(req: axum::extract::Request, state: &AppState) -> Result<Self, Response> {
        let protocol = match req.uri().path() {
            "/v1/messages" => Protocol::Anthropic,
            "/v1/chat/completions" => Protocol::Chat,
            _ => Protocol::Responses,
        };
        let headers = req.headers().clone();
        let scope = authenticate(&headers, &state.api_keys)
            .map_err(|e| e.into_protocol_response(protocol))?;
        let permit = admit(&state.parsing).map_err(|e| e.into_protocol_response(protocol))?;
        let raw = Bytes::from_request(req, state)
            .await
            .map_err(|e| e.into_response())?;
        Ok(Self(scope, headers, raw, permit))
    }
}

async fn list_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(err) = authenticate(&headers, &state.api_keys) {
        return err.into_protocol_response(Protocol::Chat);
    }
    let now = unix_now();
    let data: Vec<_> = state
        .backends
        .list_models()
        .into_iter()
        .map(|(model, owner)| {
            let mut obj = json!({
                "id": model.id,
                "object": "model",
                "created": now,
                "owned_by": owner,
                "reasoning": model.reasoning
            });
            if let Some(map) = obj.as_object_mut() {
                if let Some(name) = model.name {
                    map.insert("name".to_string(), json!(name));
                }
                if let Some(ctx) = model.context_length {
                    map.insert("context_length".to_string(), json!(ctx));
                }
                if let Some(out) = model.max_output_tokens {
                    map.insert("max_output_tokens".to_string(), json!(out));
                }
                if !model.reasoning_efforts.is_empty() {
                    map.insert(
                        "reasoning_efforts".to_string(),
                        json!(model.reasoning_efforts),
                    );
                }
                if !model.input_modalities.is_empty() {
                    map.insert(
                        "input_modalities".to_string(),
                        json!(model.input_modalities),
                    );
                }
                if !model.output_modalities.is_empty() {
                    map.insert(
                        "output_modalities".to_string(),
                        json!(model.output_modalities),
                    );
                }
                if let Some(date) = model.release_date {
                    map.insert("release_date".to_string(), json!(date));
                }
            }
            obj
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn get_usage(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(err) = authenticate(&headers, &state.api_keys) {
        return err.into_protocol_response(Protocol::Chat);
    }
    let snapshots = state.backends.usage_snapshots();
    let primary = snapshots.first();
    let updated_at = primary.and_then(|s| s.updated_at);
    let windows = primary.map(|s| s.windows.clone()).unwrap_or_default();
    Json(json!({
        "object": "usage",
        "updated_at": updated_at,
        "windows": windows,
        "providers": snapshots
    }))
    .into_response()
}

async fn decode_json_async(
    headers: &HeaderMap,
    raw: Bytes,
    max_body_bytes: usize,
) -> Result<serde_json::Value, GatewayError> {
    let is_compressed = headers
        .get("content-encoding")
        .and_then(|val| val.to_str().ok())
        .map(|val| {
            let enc = val.trim();
            !enc.is_empty() && !enc.eq_ignore_ascii_case("identity")
        })
        .unwrap_or(false);
    if !is_compressed && raw.len() <= 64 * 1024 {
        return decode_json_body(headers, raw, max_body_bytes);
    }
    let headers_owned = headers.clone();
    tokio::task::spawn_blocking(move || decode_json_body(&headers_owned, raw, max_body_bytes))
        .await
        .map_err(|err| GatewayError::Internal(format!("body decode task failed: {err}")))?
}

async fn handle_anthropic(
    State(state): State<AppState>,
    Input(scope, headers, raw, permit): Input,
) -> Response {
    let session_hint = extract_session_header(&headers);
    let root = match decode_json_async(&headers, raw, state.max_body_bytes).await {
        Ok(val) => val,
        Err(err) => return err.into_protocol_response(Protocol::Anthropic),
    };
    let req = match anthropic::parse_request_value(root, scope, session_hint) {
        Ok(parsed) => parsed,
        Err(err) => return err.into_protocol_response(Protocol::Anthropic),
    };
    drop(permit);
    let stream_flag = req.stream;
    let model = req.model.clone();
    let backend = match state.backends.resolve(&model) {
        Ok(found) => found,
        Err(err) => return err.into_protocol_response(Protocol::Anthropic),
    };
    let events = match backend.invoke(req).await {
        Ok(stream) => stream,
        Err(err) => return err.into_protocol_response(Protocol::Anthropic),
    };
    let mut resp = if stream_flag {
        anthropic::render_stream(model, events)
    } else {
        match anthropic::render_json(model, events).await {
            Ok(resp) => resp,
            Err(err) => err.into_protocol_response(Protocol::Anthropic),
        }
    };
    if let Some(usage) = backend.usage() {
        for (name, val) in usage.ratelimit_headers() {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(&val),
            ) {
                resp.headers_mut().insert(hn, hv);
            }
        }
    }
    resp
}

async fn handle_chat(
    State(state): State<AppState>,
    Input(scope, headers, raw, permit): Input,
) -> Response {
    let session_hint = extract_session_header(&headers);
    let root = match decode_json_async(&headers, raw, state.max_body_bytes).await {
        Ok(val) => val,
        Err(err) => return err.into_protocol_response(Protocol::Chat),
    };
    let req = match chat::parse_request_value(root, scope, session_hint) {
        Ok(parsed) => parsed,
        Err(err) => return err.into_protocol_response(Protocol::Chat),
    };
    drop(permit);
    let stream_flag = req.stream;
    let include_usage = req.options.include_usage;
    let model = req.model.clone();
    let backend = match state.backends.resolve(&model) {
        Ok(found) => found,
        Err(err) => return err.into_protocol_response(Protocol::Chat),
    };
    let events = match backend.invoke(req).await {
        Ok(stream) => stream,
        Err(err) => return err.into_protocol_response(Protocol::Chat),
    };
    if stream_flag {
        chat::render_stream(model, events, include_usage)
    } else {
        match chat::render_json(model, events).await {
            Ok(resp) => resp,
            Err(err) => err.into_protocol_response(Protocol::Chat),
        }
    }
}

async fn handle_responses(
    State(state): State<AppState>,
    Input(scope, headers, raw, permit): Input,
) -> Response {
    let session_hint = extract_session_header(&headers);
    let root = match decode_json_async(&headers, raw, state.max_body_bytes).await {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let (events, ctx, stream_flag) = match responses::prepare(
        root,
        scope,
        session_hint,
        state.store.clone(),
        &state.backends,
        permit,
    )
    .await
    {
        Ok(parsed) => parsed,
        Err(e) => return e.into_response(),
    };
    if stream_flag {
        responses::render_stream(ctx, state.store.clone(), events)
    } else {
        match responses::render_json(ctx, state.store.clone(), events).await {
            Ok(resp) => resp,
            Err(err) => err.into_protocol_response(Protocol::Responses),
        }
    }
}

async fn handle_responses_ws(
    State(state): State<AppState>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let scope = match authenticate(&headers, &state.api_keys) {
        Ok(sc) => sc,
        Err(err) => return err.into_protocol_response(Protocol::Responses),
    };
    let session_hint = extract_session_header(&headers);
    let compressed = headers
        .get("x-potatocat-accept-encoding")
        .is_some_and(|h| h == "zstd");
    let limit = state.max_body_bytes.saturating_add(1024 * 1024);
    ws.max_frame_size(limit)
        .max_message_size(limit)
        .on_upgrade(move |socket| {
            responses_ws::handle_socket(socket, scope, session_hint, state, compressed)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use futures_util::{SinkExt, StreamExt, stream};
    use tokio::sync::mpsc;
    use tokio::time::timeout;
    use tokio_stream::wrappers::ReceiverStream;
    use tokio_tungstenite::tungstenite::{
        Message as Frame,
        client::IntoClientRequest,
        protocol::{CloseFrame, frame::coding::CloseCode},
    };
    use tower::ServiceExt;

    use crate::backend::{Backend, EventStream, ModelInfo};
    use crate::config::StoreConfig;
    use crate::ir::{CanonicalEvent, CanonicalRequest, StopReason, Usage};

    #[derive(Default)]
    struct MockBackend {
        active: Option<mpsc::Sender<mpsc::Sender<CanonicalEvent>>>,
    }

    #[async_trait]
    impl Backend for MockBackend {
        fn name(&self) -> &'static str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo::minimal("claude-opus-4-6".to_string())]
        }
        fn supports_model(&self, model: &str) -> bool {
            model.contains("claude")
        }
        async fn invoke(&self, req: CanonicalRequest) -> Result<EventStream, GatewayError> {
            if let Some(active) = &self.active {
                let (tx, rx) = mpsc::channel(4);
                active.send(tx).await.unwrap();
                return Ok(Box::pin(ReceiverStream::new(rx)));
            }
            let reply = format!("msgs={}", req.messages.len());
            let events = vec![
                CanonicalEvent::MessageStart {
                    id: "msg_mock_1".to_string(),
                    model: req.model,
                    usage: Usage {
                        input_tokens: 10,
                        output_tokens: 0,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                    },
                },
                CanonicalEvent::TextDelta { text: reply },
                CanonicalEvent::MessageEnd {
                    stop_reason: StopReason::EndTurn,
                    usage: Usage {
                        input_tokens: 10,
                        output_tokens: 5,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                    },
                },
            ];
            Ok(Box::pin(stream::iter(events)))
        }
    }

    fn test_app(backend: MockBackend) -> (Router, tempfile::TempDir) {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(
            DiskResponseStore::new(&StoreConfig {
                state_dir: tmp.path().to_path_buf(),
                response_ttl_hours: 24,
                max_disk_mb: 64,
                store_when_false: true,
                ..Default::default()
            })
            .unwrap(),
        );
        let mut registry = BackendRegistry::new();
        registry.register(Arc::new(backend));
        let app = build_router(AppState {
            parsing: Arc::new(Semaphore::new(2)),
            api_keys: Arc::new(vec!["secret-key".to_string()]),
            max_body_bytes: 8 * 1024,
            backends: Arc::new(registry),
            store,
        });
        (app, tmp)
    }

    #[tokio::test]
    async fn dropping_sse_body_cancels_silent_backend() {
        let (active, mut turns) = mpsc::channel(1);
        let (app, _tmp) = test_app(MockBackend {
            active: Some(active),
        });
        for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses"] {
            let body = json!({
                "model": "claude-test", "stream": true,
                "messages": [{"role":"user","content":"hi"}], "input":"hi"
            });
            let response = app
                .clone()
                .oneshot(
                    Request::post(path)
                        .header("x-api-key", "secret-key")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let backend = turns.recv().await.unwrap();
            backend
                .send(CanonicalEvent::TextDelta {
                    text: "started".into(),
                })
                .await
                .unwrap();
            let mut stream = response.into_body().into_data_stream();
            timeout(Duration::from_secs(2), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            drop(stream);
            timeout(Duration::from_secs(2), backend.closed())
                .await
                .unwrap_or_else(|_| panic!("{path} did not cancel backend"));
        }
    }

    async fn websocket_server(app: Router) -> (Request<()>, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut req = format!("ws://{addr}/v1/responses")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("x-api-key", HeaderValue::from_static("secret-key"));
        (req, server)
    }

    #[tokio::test]
    async fn websocket_acknowledges_close_while_idle() {
        check_websocket_close(false).await;
    }

    #[tokio::test]
    async fn websocket_acknowledges_close_during_generation() {
        check_websocket_close(true).await;
    }

    async fn check_websocket_close(generating: bool) {
        let (active, mut turns) = mpsc::channel(1);
        let (app, _tmp) = test_app(MockBackend {
            active: Some(active),
        });
        let (req, server) = websocket_server(app).await;
        timeout(Duration::from_secs(5), async {
            let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();
            let backend = if generating {
                ws.send(Frame::text(
                    json!({
                        "type":"response.create", "model":"claude-test", "input":"hi"
                    })
                    .to_string(),
                ))
                .await
                .unwrap();
                let backend = turns.recv().await.unwrap();
                for expected in ["response.created", "response.in_progress"] {
                    let frame = ws.next().await.unwrap().unwrap();
                    let event: serde_json::Value =
                        serde_json::from_slice(&frame.into_data()).unwrap();
                    assert_eq!(event["type"], expected);
                }
                Some(backend)
            } else {
                None
            };
            let close = Frame::Close(Some(CloseFrame {
                code: CloseCode::Normal,
                reason: "finished".into(),
            }));
            ws.send(close.clone()).await.unwrap();
            assert_eq!(ws.next().await.unwrap().unwrap(), close);
            assert!(ws.next().await.is_none());
            if let Some(backend) = backend {
                backend.closed().await;
            }
        })
        .await
        .unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn websocket_rejects_overlapping_creates_and_accepts_both_interrupt_encodings() {
        let (active, mut turns) = mpsc::channel(1);
        let (app, _tmp) = test_app(MockBackend {
            active: Some(active),
        });
        let (req, server) = websocket_server(app).await;
        let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();
        let create = Frame::text(
            json!({"type":"response.create","model":"claude-test","input":"hi"}).to_string(),
        );
        let interrupt = json!({"type":"response.interrupt"}).to_string();
        let compressed =
            |s: &str| Frame::binary(zstd::stream::encode_all(s.as_bytes(), 1).unwrap());
        timeout(Duration::from_secs(5), async {
            for stop in [compressed(&interrupt), Frame::text(interrupt)] {
                ws.send(create.clone()).await.unwrap();
                let backend = turns.recv().await.unwrap();
                ws.send(create.clone()).await.unwrap();
                ws.send(compressed(&" ".repeat(8193))).await.unwrap();
                ws.send(stop).await.unwrap();
                for (expected, status) in [
                    ("response.created", None),
                    ("response.in_progress", None),
                    ("error", Some(409)),
                    ("error", Some(413)),
                    ("response.interrupted", None),
                ] {
                    let frame = ws.next().await.unwrap().unwrap();
                    let event: serde_json::Value =
                        serde_json::from_slice(&frame.into_data()).unwrap();
                    assert_eq!(event["type"], expected);
                    assert_eq!(event["status"].as_u64(), status);
                }
                backend.closed().await;
            }
        })
        .await
        .unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn e2e_zstd_and_disk_incremental_responses() {
        let (app, _tmp) = test_app(MockBackend::default());

        let body1 = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "input": "first turn",
            "store": false
        }))
        .unwrap();
        let compressed1 = zstd::stream::encode_all(body1.as_slice(), 3).unwrap();

        let resp1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("authorization", "Bearer secret-key")
                    .header("content-encoding", "zstd")
                    .body(Body::from(compressed1))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp1.status(), StatusCode::OK);
        let bytes1 = axum::body::to_bytes(resp1.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json1: serde_json::Value = serde_json::from_slice(&bytes1).unwrap();
        let resp1_id = json1["id"].as_str().unwrap().to_string();
        assert_eq!(json1["output"][0]["content"][0]["text"], "msgs=1");

        let body2 = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "previous_response_id": resp1_id,
            "input": "second turn"
        }))
        .unwrap();
        let resp2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("x-api-key", "secret-key")
                    .body(Body::from(body2))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        let bytes2 = axum::body::to_bytes(resp2.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json2: serde_json::Value = serde_json::from_slice(&bytes2).unwrap();
        assert_eq!(json2["output"][0]["content"][0]["text"], "msgs=3");
    }

    #[tokio::test]
    async fn e2e_anthropic_and_chat_protocols() {
        let (app, _tmp) = test_app(MockBackend::default());

        let anth_req = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let anth_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("x-api-key", "secret-key")
                    .body(Body::from(anth_req))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(anth_res.status(), StatusCode::OK);
        let anth_bytes = axum::body::to_bytes(anth_res.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let anth_json: serde_json::Value = serde_json::from_slice(&anth_bytes).unwrap();
        assert_eq!(anth_json["content"][0]["text"], "msgs=1");

        let chat_req = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let chat_res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret-key")
                    .body(Body::from(chat_req))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat_res.status(), StatusCode::OK);
        let chat_bytes = axum::body::to_bytes(chat_res.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let chat_json: serde_json::Value = serde_json::from_slice(&chat_bytes).unwrap();
        assert_eq!(chat_json["choices"][0]["message"]["content"], "msgs=1");
    }

    #[tokio::test]
    async fn usage_chunk_and_http_compression_negotiation() {
        let (app, _tmp) = test_app(MockBackend::default());
        for include in [true, false] {
            let body=serde_json::to_vec(&json!({"model":"claude-test","messages":[],"stream":true,"stream_options":{"include_usage":include}})).unwrap();
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("x-api-key", "secret-key")
                        .header("accept-encoding", "gzip;q=0, zstd")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.headers()["content-encoding"], "zstd");
            let bytes = axum::body::to_bytes(res.into_body(), 65536).await.unwrap();
            let text =
                String::from_utf8(zstd::stream::decode_all(bytes.as_ref()).unwrap()).unwrap();
            assert!(text.contains("[DONE]"));
            assert_eq!(text.contains(r#""choices":[]"#), include);
            assert_eq!(text.contains("total_tokens"), include);
        }
        for uri in ["/metrics", "/readyz", "/responses/resp_x"] {
            let res = app
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        }
    }

    #[test]
    fn parse_capacity_is_independent_of_pty_slots() {
        let slots = Arc::new(Semaphore::new(1));
        let first = admit(&slots).unwrap();
        assert!(matches!(admit(&slots), Err(GatewayError::Busy(_))));
        drop(first);
        assert!(admit(&slots).is_ok());
    }
}
