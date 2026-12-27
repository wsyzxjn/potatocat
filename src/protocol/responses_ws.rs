use std::sync::Arc;

use axum::extract::ws::{Message as WsMessage, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};

use crate::error::GatewayError;
use crate::ir::CanonicalEvent;
use crate::metrics;
use crate::protocol::decode_zstd_json;
use crate::protocol::responses::{ResponsesFrameEmitter, parse_request_value};
use crate::server::{AppState, admit};
use crate::store::DiskResponseStore;
use tokio::sync::OwnedSemaphorePermit;

pub async fn handle_socket(
    mut socket: WebSocket,
    caller_scope: String,
    session_hint: Option<String>,
    state: AppState,
    compressed: bool,
) {
    let max_body_bytes = state.max_body_bytes;
    while let Some(Ok(frame)) = socket.recv().await {
        if matches!(frame, WsMessage::Close(_)) {
            // Tungstenite queued the close reply. There is no next read to flush it.
            let _ = socket.flush().await;
            break;
        }
        let permit = match admit(&state.parsing) {
            Ok(p) => p,
            Err(e) => {
                let _ = send_error(&mut socket, 503, "server_busy", &e.to_string()).await;
                continue;
            }
        };
        let Some(root) = decode_command(&mut socket, frame, max_body_bytes).await else {
            continue;
        };
        let frame_type = root.get("type").and_then(Value::as_str).unwrap_or("");
        match frame_type {
            "response.create" => {
                if root.get("generate").and_then(Value::as_bool) == Some(false) {
                    handle_warmup(
                        &mut socket,
                        root,
                        caller_scope.clone(),
                        state.store.clone(),
                        compressed,
                    )
                    .await;
                    continue;
                }
                handle_create(
                    &mut socket,
                    root,
                    &caller_scope,
                    session_hint.clone(),
                    &state,
                    permit,
                    compressed,
                )
                .await;
            }
            "response.interrupt" => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "response.interrupt.failed"})
                            .to_string()
                            .into(),
                    ))
                    .await;
            }
            _ => {
                let _ = send_error(
                    &mut socket,
                    400,
                    "invalid_request_error",
                    "unsupported frame type",
                )
                .await;
            }
        }
    }
}

async fn decode_command(socket: &mut WebSocket, frame: WsMessage, limit: usize) -> Option<Value> {
    let decoded = match frame {
        WsMessage::Text(text) if text.len() > limit => Err(GatewayError::PayloadTooLarge(format!(
            "frame exceeds {limit} bytes"
        ))),
        WsMessage::Text(text) => {
            metrics::INPUT_WIRE_BYTES.add(text.len() as u64);
            metrics::INPUT_BYTES.add(text.len() as u64);
            tokio::task::spawn_blocking(move || {
                serde_json::from_str(&text)
                    .map_err(|err| GatewayError::BadRequest(format!("invalid JSON: {err}")))
            })
            .await
            .map_err(|e| GatewayError::Internal(e.to_string()))
            .and_then(|r| r)
        }
        WsMessage::Binary(bytes) => {
            metrics::INPUT_WIRE_BYTES.add(bytes.len() as u64);
            tokio::task::spawn_blocking(move || decode_zstd_json(&bytes, limit))
                .await
                .map_err(|err| GatewayError::Internal(format!("ws decode task failed: {err}")))
                .and_then(|res| res)
        }
        _ => return None,
    };
    match decoded {
        Ok(root) => Some(root),
        Err(err) => {
            let _ = send_error(
                socket,
                err.status_code().as_u16(),
                err.error_code().unwrap_or(err.error_type()),
                &err.to_string(),
            )
            .await;
            None
        }
    }
}

// Read control frames while the PTY starts as well as between backend events.
// Only race recv itself, so a backend event cannot cancel decoding a consumed frame.
async fn while_active<T>(
    socket: &mut WebSocket,
    limit: usize,
    work: impl Future<Output = T>,
) -> Option<T> {
    tokio::pin!(work);
    loop {
        let frame = tokio::select! {
            result = &mut work => return Some(result),
            frame = socket.recv() => frame,
        };
        let Some(Ok(frame)) = frame else { return None };
        if matches!(frame, WsMessage::Close(_)) {
            return None;
        }
        let Some(root) = decode_command(socket, frame, limit).await else {
            continue;
        };
        let result = match root.get("type").and_then(Value::as_str) {
            Some("response.interrupt") => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "response.interrupted"}).to_string().into(),
                    ))
                    .await;
                return None;
            }
            Some("response.create") => {
                send_error(
                    socket,
                    409,
                    "response_in_progress",
                    "wait for the current response to finish or interrupt it",
                )
                .await
            }
            _ => {
                send_error(
                    socket,
                    400,
                    "invalid_request_error",
                    "unsupported frame type",
                )
                .await
            }
        };
        if result.is_err() {
            return None;
        }
    }
}

async fn send_frame(
    socket: &mut WebSocket,
    payload: Value,
    compressed: bool,
) -> Result<(), axum::Error> {
    let text = payload.to_string();
    metrics::OUTPUT_BYTES.add(text.len() as u64);
    if compressed
        && text.len() >= 512
        && let Ok(data) = zstd::bulk::compress(text.as_bytes(), 1)
        && data.len() < text.len()
    {
        metrics::OUTPUT_WIRE_BYTES.add(data.len() as u64);
        return socket.send(WsMessage::Binary(data.into())).await;
    }
    metrics::OUTPUT_WIRE_BYTES.add(text.len() as u64);
    socket.send(WsMessage::Text(text.into())).await
}

async fn handle_warmup(
    socket: &mut WebSocket,
    root: Value,
    scope: String,
    store: Arc<DiskResponseStore>,
    compressed: bool,
) {
    let disk = store.clone();
    let result = tokio::task::spawn_blocking(move || parse_request_value(root, scope, None, &disk))
        .await
        .map_err(|e| GatewayError::Internal(e.to_string()))
        .and_then(|r| r);
    let mut ctx = match result {
        Ok((_, ctx)) => ctx,
        Err(e) => {
            let _ = send_error(
                socket,
                e.status_code().as_u16(),
                e.error_code().unwrap_or(e.error_type()),
                &e.to_string(),
            )
            .await;
            return;
        }
    };
    if !ctx.should_store {
        let _ = send_error(
            socket,
            400,
            "invalid_request_error",
            "generate:false requires response storage",
        )
        .await;
        return;
    }
    ctx.warmup = true;
    let mut emitter = ResponsesFrameEmitter::new(ctx, store);
    for (_, payload) in emitter.start_frames() {
        if send_frame(socket, payload, compressed).await.is_err() {
            return;
        }
    }
    for (_, payload) in emitter.finish_async().await {
        if send_frame(socket, payload, compressed).await.is_err() {
            return;
        }
    }
}

async fn handle_create(
    socket: &mut WebSocket,
    root: Value,
    caller_scope: &str,
    session_hint: Option<String>,
    state: &AppState,
    permit: OwnedSemaphorePermit,
    compressed: bool,
) {
    let max_body_bytes = state.max_body_bytes;
    let store = &state.store;
    let prepare = super::responses::prepare(
        root,
        caller_scope.into(),
        session_hint,
        store.clone(),
        &state.backends,
        permit,
    );
    let (mut events, ctx, _) = match while_active(socket, max_body_bytes, prepare).await {
        Some(Ok(pair)) => pair,
        Some(Err(err)) => {
            let _ = send_error(
                socket,
                err.status_code().as_u16(),
                err.error_code().unwrap_or(err.error_type()),
                &err.to_string(),
            )
            .await;
            return;
        }
        None => return,
    };

    let mut emitter = ResponsesFrameEmitter::new(ctx, store.clone());
    for (_, payload) in emitter.start_frames() {
        if send_frame(socket, payload, compressed).await.is_err() {
            return;
        }
    }

    loop {
        let ev = match while_active(socket, max_body_bytes, events.next()).await {
            Some(Some(ev)) => ev,
            Some(None) => break,
            None => return,
        };
        let failed = matches!(ev, CanonicalEvent::Error { .. });
        for (_, payload) in emitter.push_event(ev) {
            if send_frame(socket, payload, compressed).await.is_err() {
                return;
            }
        }
        if failed {
            return;
        }
    }

    let tail = emitter.finish_async().await;
    for (_, payload) in tail {
        let _ = send_frame(socket, payload, compressed).await;
    }
}

async fn send_error(
    socket: &mut WebSocket,
    status: u16,
    code: &str,
    message: &str,
) -> Result<(), axum::Error> {
    let payload = json!({
        "type": "error",
        "status": status,
        "error": {
            "type": "invalid_request_error",
            "code": code,
            "message": message
        }
    });
    send_frame(socket, payload, false).await
}
