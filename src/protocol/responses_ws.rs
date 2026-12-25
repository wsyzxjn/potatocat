use std::sync::Arc;

use axum::extract::ws::{Message as WsMessage, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};

use crate::backend::BackendRegistry;
use crate::error::GatewayError;
use crate::ir::CanonicalEvent;
use crate::protocol::decode_zstd_json;
use crate::protocol::responses::{ResponsesFrameEmitter, parse_request_value};
use crate::store::{DiskResponseStore, StoredResponse, unix_now};

pub async fn handle_socket(
    mut socket: WebSocket,
    caller_scope: String,
    session_hint: Option<String>,
    backends: Arc<BackendRegistry>,
    store: Arc<DiskResponseStore>,
    max_body_bytes: usize,
) {
    while let Some(Ok(frame)) = socket.recv().await {
        if matches!(frame, WsMessage::Close(_)) {
            // Tungstenite queued the close reply. There is no next read to flush it.
            let _ = socket.flush().await;
            break;
        }
        let Some(root) = decode_command(&mut socket, frame, max_body_bytes).await else {
            continue;
        };
        let frame_type = root.get("type").and_then(Value::as_str).unwrap_or("");
        match frame_type {
            "response.create" => {
                if root.get("generate").and_then(Value::as_bool) == Some(false) {
                    handle_warmup(&mut socket, &root, &caller_scope, &store).await;
                    continue;
                }
                handle_create(
                    &mut socket,
                    root,
                    &caller_scope,
                    session_hint.clone(),
                    &backends,
                    &store,
                    max_body_bytes,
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
        WsMessage::Text(text) => serde_json::from_str(&text)
            .map_err(|err| GatewayError::BadRequest(format!("invalid JSON: {err}"))),
        WsMessage::Binary(bytes) => {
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

async fn handle_warmup(
    socket: &mut WebSocket,
    root: &Value,
    caller_scope: &str,
    store: &DiskResponseStore,
) {
    let model = root
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("claude-opus-4-6")
        .to_string();
    let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    let created_at = unix_now();
    let instructions = root
        .get("instructions")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let record = StoredResponse {
        id: response_id.clone(),
        parent_id: None,
        model: model.clone(),
        created_at,
        instructions,
        system: Vec::new(),
        messages: Vec::new(),
    };
    let _ = store.put(caller_scope, &record);
    let resp = json!({
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": model,
        "output": []
    });
    let _ = socket
        .send(WsMessage::Text(
            json!({"type": "response.created", "sequence_number": 0, "response": resp})
                .to_string()
                .into(),
        ))
        .await;
    let _ = socket
        .send(WsMessage::Text(
            json!({"type": "response.completed", "sequence_number": 1, "response": resp})
                .to_string()
                .into(),
        ))
        .await;
}

async fn handle_create(
    socket: &mut WebSocket,
    root: Value,
    caller_scope: &str,
    session_hint: Option<String>,
    backends: &Arc<BackendRegistry>,
    store: &Arc<DiskResponseStore>,
    max_body_bytes: usize,
) {
    let scope_owned = caller_scope.to_string();
    let store_ref = store.clone();
    let prepare = async move {
        let (mut canonical, ctx) = tokio::task::spawn_blocking(move || {
            parse_request_value(root, scope_owned, session_hint, &store_ref)
        })
        .await
        .map_err(|err| GatewayError::Internal(format!("parse task failed: {err}")))??;
        canonical.stream = true;
        let backend = backends.resolve(&canonical.model)?;
        let events = backend.invoke(canonical).await?;
        Ok::<_, GatewayError>((events, ctx))
    };
    let (mut events, ctx) = match while_active(socket, max_body_bytes, prepare).await {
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
        if socket
            .send(WsMessage::Text(payload.to_string().into()))
            .await
            .is_err()
        {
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
            if socket
                .send(WsMessage::Text(payload.to_string().into()))
                .await
                .is_err()
            {
                return;
            }
        }
        if failed {
            return;
        }
    }

    let (tail, _) = emitter.finish_async().await;
    for (_, payload) in tail {
        let _ = socket
            .send(WsMessage::Text(payload.to_string().into()))
            .await;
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
    socket
        .send(WsMessage::Text(payload.to_string().into()))
        .await
}
