use std::collections::HashMap;

use axum::Json;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::backend::EventStream;
use crate::error::GatewayError;
use crate::ir::{
    CanonicalEvent, CanonicalRequest, ContentBlock, Message, Role, StopReason, ToolDef, Usage,
};

pub fn parse_request_value(
    root: Value,
    caller_scope: String,
    session_hint: Option<String>,
) -> Result<CanonicalRequest, GatewayError> {
    let obj = root
        .as_object()
        .ok_or_else(|| GatewayError::BadRequest("expected JSON object".to_string()))?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| GatewayError::BadRequest("missing model".to_string()))?
        .to_string();

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (options, max_tokens) = super::options::parse(obj, super::Protocol::Anthropic)?;

    let mut system = Vec::new();
    if let Some(sys_val) = obj.get("system") {
        match sys_val {
            Value::String(text) if !text.trim().is_empty() => system.push(text.clone()),
            Value::Array(blocks) => {
                for block in blocks {
                    if let Some(text) = block.get("text").and_then(Value::as_str)
                        && !text.trim().is_empty()
                    {
                        system.push(text.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    let mut messages = Vec::new();
    let raw_msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| GatewayError::BadRequest("missing messages array".to_string()))?;

    for item in raw_msgs {
        let role = match item.get("role").and_then(Value::as_str).unwrap_or("user") {
            "assistant" => Role::Assistant,
            "system" => Role::System,
            "developer" => Role::Developer,
            _ => Role::User,
        };
        let content = parse_content(item.get("content"));
        messages.push(Message { role, content });
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = obj.get("tools").and_then(Value::as_array) {
        for tool in raw_tools {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = tool
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let input_schema = tool
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            tools.push(ToolDef {
                name: name.to_string(),
                description,
                input_schema,
            });
        }
    }

    let effort = obj
        .get("output_config")
        .and_then(|cfg| cfg.get("effort"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| {
            obj.get("thinking")
                .and_then(|th| match th.get("type").and_then(Value::as_str) {
                    Some("disabled") => Some("low".to_string()),
                    Some("enabled") | Some("adaptive") => {
                        let budget = th.get("budget_tokens").and_then(Value::as_u64).unwrap_or(0);
                        if budget >= 24000 {
                            Some("max".to_string())
                        } else if budget >= 10000 {
                            Some("high".to_string())
                        } else if budget > 0 {
                            Some("medium".to_string())
                        } else {
                            Some("high".to_string())
                        }
                    }
                    _ => None,
                })
        });

    let session_key = session_hint.or_else(|| {
        obj.get("metadata")
            .and_then(|meta| meta.get("user_id"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
    });

    options.apply_tools(&mut tools)?;
    Ok(CanonicalRequest {
        options,
        response_id: None,
        reuse_tools: false,
        model,
        stream,
        system,
        messages,
        tools,
        effort,
        max_tokens,
        session_key,
        caller_scope,
    })
}

fn parse_content(value: Option<&Value>) -> Vec<ContentBlock> {
    let Some(val) = value else {
        return Vec::new();
    };
    match val {
        Value::String(text) => vec![ContentBlock::Text { text: text.clone() }],
        Value::Array(arr) => {
            let mut out = Vec::new();
            for block in arr {
                let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                match block_type {
                    "text" => {
                        if let Some(text) = block.get("text").and_then(Value::as_str) {
                            out.push(ContentBlock::Text {
                                text: text.to_string(),
                            });
                        }
                    }
                    "thinking" => {
                        if let Some(thinking) = block.get("thinking").and_then(Value::as_str) {
                            out.push(ContentBlock::Thinking {
                                thinking: thinking.to_string(),
                                signature: block
                                    .get("signature")
                                    .and_then(Value::as_str)
                                    .map(ToOwned::to_owned),
                            });
                        }
                    }
                    "image" => out.extend(parse_image(block)),
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        out.push(ContentBlock::ToolUse { id, name, input });
                    }
                    "tool_result" => {
                        let tool_use_id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let is_error = block
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let content = extract_tool_result_parts(block.get("content"));
                        out.push(ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        });
                    }
                    _ => {}
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn parse_image(block: &Value) -> Option<ContentBlock> {
    let src = block.get("source")?;
    if src.get("type")?.as_str()? != "base64" {
        return None;
    }
    let data = src.get("data")?.as_str().filter(|s| !s.is_empty())?;
    let media_type = src
        .get("media_type")
        .and_then(Value::as_str)
        .unwrap_or("image/png");
    Some(ContentBlock::Image {
        media_type: media_type.into(),
        data: data.to_owned().into(),
    })
}

fn extract_tool_result_parts(val: Option<&Value>) -> Vec<ContentBlock> {
    let parts = match val {
        None | Some(Value::Null) => return Vec::new(),
        Some(Value::Array(items)) => items.as_slice(),
        Some(other) => std::slice::from_ref(other),
    };
    parts
        .iter()
        .map(|item| {
            if item["type"] == "image"
                && let Some(image) = parse_image(item)
            {
                return image;
            }
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| item.to_string());
            ContentBlock::Text { text }
        })
        .collect()
}

pub fn render_stream(model: String, mut events: EventStream) -> Response {
    super::render_sse(move |tx| async move {
        let mut started = false;
        let mut next_index: usize = 0;
        let mut open_block: Option<usize> = None;
        let mut open_kind: Option<&'static str> = None;
        let mut tool_indices: HashMap<String, usize> = HashMap::new();
        let mut tool_sent_delta: HashMap<String, bool> = HashMap::new();
        let mut final_usage = Usage::default();
        let mut final_stop = StopReason::EndTurn;
        let mut stop_sequence = None;

        while let Some(ev) = events.next().await {
            match ev {
                CanonicalEvent::MessageStart {
                    id,
                    model: actual_model,
                    usage,
                } => {
                    if started {
                        continue;
                    }
                    started = true;
                    final_usage = usage.clone();
                    let msg_model = if actual_model.is_empty() {
                        model.clone()
                    } else {
                        actual_model
                    };
                    let payload = json!({
                        "type": "message_start",
                        "message": {
                            "id": id,
                            "type": "message",
                            "role": "assistant",
                            "model": msg_model,
                            "content": [],
                            "stop_reason": null,
                            "stop_sequence": null,
                            "usage": {
                                "input_tokens": usage.input_tokens,
                                "output_tokens": usage.output_tokens,
                                "cache_read_input_tokens": usage.cache_read_tokens,
                                "cache_creation_input_tokens": usage.cache_write_tokens
                            }
                        }
                    });
                    let _ = tx
                        .send(Ok(Event::default()
                            .event("message_start")
                            .data(payload.to_string())))
                        .await;
                }
                CanonicalEvent::ThinkingDelta { thinking } => {
                    if !started {
                        started = true;
                        let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                        let payload = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id, "type": "message", "role": "assistant",
                                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                                "usage": {"input_tokens": 0, "output_tokens": 0}
                            }
                        });
                        let _ = tx
                            .send(Ok(Event::default()
                                .event("message_start")
                                .data(payload.to_string())))
                            .await;
                    }
                    if open_kind != Some("thinking") {
                        if let Some(idx) = open_block.take() {
                            let _ = tx
                                .send(Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": idx}).to_string(),
                                )))
                                .await;
                        }
                        let idx = next_index;
                        next_index += 1;
                        open_block = Some(idx);
                        open_kind = Some("thinking");
                        let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                            json!({"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}).to_string(),
                        ))).await;
                    }
                    if let Some(idx) = open_block {
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                            json!({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": thinking}}).to_string(),
                        ))).await;
                    }
                }
                CanonicalEvent::ThinkingSignature { signature } => {
                    if open_kind == Some("thinking")
                        && let Some(idx) = open_block
                    {
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                                json!({"type": "content_block_delta", "index": idx, "delta": {"type": "signature_delta", "signature": signature}}).to_string(),
                            ))).await;
                    }
                }
                CanonicalEvent::TextDelta { text } => {
                    if !started {
                        started = true;
                        let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                        let payload = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id, "type": "message", "role": "assistant",
                                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                                "usage": {"input_tokens": 0, "output_tokens": 0}
                            }
                        });
                        let _ = tx
                            .send(Ok(Event::default()
                                .event("message_start")
                                .data(payload.to_string())))
                            .await;
                    }
                    if open_kind != Some("text") {
                        if let Some(idx) = open_block.take() {
                            let _ = tx
                                .send(Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": idx}).to_string(),
                                )))
                                .await;
                        }
                        let idx = next_index;
                        next_index += 1;
                        open_block = Some(idx);
                        open_kind = Some("text");
                        let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                            json!({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}).to_string(),
                        ))).await;
                    }
                    if let Some(idx) = open_block {
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                            json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": text}}).to_string(),
                        ))).await;
                    }
                }
                CanonicalEvent::ToolUseStart { id, name } => {
                    if !started {
                        started = true;
                        let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                        let payload = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id, "type": "message", "role": "assistant",
                                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                                "usage": {"input_tokens": 0, "output_tokens": 0}
                            }
                        });
                        let _ = tx
                            .send(Ok(Event::default()
                                .event("message_start")
                                .data(payload.to_string())))
                            .await;
                    }
                    if let Some(idx) = open_block.take() {
                        let _ = tx
                            .send(Ok(Event::default().event("content_block_stop").data(
                                json!({"type": "content_block_stop", "index": idx}).to_string(),
                            )))
                            .await;
                    }
                    let idx = next_index;
                    next_index += 1;
                    open_block = Some(idx);
                    open_kind = Some("tool_use");
                    tool_indices.insert(id.clone(), idx);
                    tool_sent_delta.insert(id.clone(), false);
                    let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                        json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
                        })
                        .to_string(),
                    ))).await;
                }
                CanonicalEvent::ToolUseInputDelta { id, partial_json } => {
                    if let Some(&idx) = tool_indices.get(&id) {
                        tool_sent_delta.insert(id, true);
                        let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "input_json_delta", "partial_json": partial_json}
                            })
                            .to_string(),
                        ))).await;
                    }
                }
                CanonicalEvent::ToolUseComplete { id, name, input } => {
                    if !started {
                        started = true;
                        let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                        let payload = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id, "type": "message", "role": "assistant",
                                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                                "usage": {"input_tokens": 0, "output_tokens": 0}
                            }
                        });
                        let _ = tx
                            .send(Ok(Event::default()
                                .event("message_start")
                                .data(payload.to_string())))
                            .await;
                    }
                    let idx = if let Some(&existing) = tool_indices.get(&id) {
                        existing
                    } else {
                        if let Some(prev) = open_block.take() {
                            let _ = tx
                                .send(Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": prev})
                                        .to_string(),
                                )))
                                .await;
                        }
                        let new_idx = next_index;
                        next_index += 1;
                        open_block = Some(new_idx);
                        open_kind = Some("tool_use");
                        tool_indices.insert(id.clone(), new_idx);
                        let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                            json!({
                                "type": "content_block_start",
                                "index": new_idx,
                                "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
                            })
                            .to_string(),
                        ))).await;
                        new_idx
                    };
                    if !tool_sent_delta.get(&id).copied().unwrap_or(false) {
                        let args_str =
                            serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                        let _ = tx
                            .send(Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "input_json_delta", "partial_json": args_str}
                                })
                                .to_string(),
                            )))
                            .await;
                    }
                    if open_block == Some(idx) {
                        open_block = None;
                        open_kind = None;
                    }
                    let _ = tx
                        .send(Ok(Event::default().event("content_block_stop").data(
                            json!({"type": "content_block_stop", "index": idx}).to_string(),
                        )))
                        .await;
                }
                CanonicalEvent::StopSequence(value) => stop_sequence = Some(value),
                CanonicalEvent::UsageUpdate(usage) => {
                    final_usage = usage;
                }
                CanonicalEvent::MessageEnd { stop_reason, usage } => {
                    final_stop = stop_reason;
                    if usage.output_tokens > 0 || usage.input_tokens > 0 {
                        final_usage = usage;
                    }
                }
                CanonicalEvent::Error { message, .. } => {
                    let payload = json!({"type": "error", "error": {"type": "api_error", "message": message}});
                    let _ = tx
                        .send(Ok(Event::default()
                            .event("error")
                            .data(payload.to_string())))
                        .await;
                    return;
                }
            }
        }

        if !started {
            let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
            let payload = json!({
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant",
                    "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            });
            let _ = tx
                .send(Ok(Event::default()
                    .event("message_start")
                    .data(payload.to_string())))
                .await;
        }
        if let Some(idx) = open_block.take() {
            let _ = tx
                .send(Ok(Event::default().event("content_block_stop").data(
                    json!({"type": "content_block_stop", "index": idx}).to_string(),
                )))
                .await;
        }
        let _ = tx
            .send(Ok(Event::default().event("message_delta").data(
                json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": if stop_sequence.is_some() {"stop_sequence"} else {final_stop.as_anthropic()}, "stop_sequence": stop_sequence},
                    "usage": {
                        "output_tokens": final_usage.output_tokens,
                        "input_tokens": final_usage.input_tokens,
                        "cache_read_input_tokens": final_usage.cache_read_tokens,
                        "cache_creation_input_tokens": final_usage.cache_write_tokens
                    }
                })
                .to_string(),
            )))
            .await;
        let _ = tx
            .send(Ok(Event::default()
                .event("message_stop")
                .data(json!({"type": "message_stop"}).to_string())))
            .await;
    })
}

pub async fn render_json(model: String, mut events: EventStream) -> Result<Response, GatewayError> {
    let mut id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    let mut actual_model = model;
    let mut thinking_buf = String::new();
    let mut thinking_sig: Option<String> = None;
    let mut text_buf = String::new();
    let mut tools: Vec<Value> = Vec::new();
    let mut usage = Usage::default();
    let mut stop_reason = StopReason::EndTurn;
    let mut stop_sequence = None;

    while let Some(ev) = events.next().await {
        match ev {
            CanonicalEvent::MessageStart {
                id: msg_id,
                model: ev_model,
                usage: ev_usage,
            } => {
                if !msg_id.is_empty() {
                    id = msg_id;
                }
                if !ev_model.is_empty() {
                    actual_model = ev_model;
                }
                usage = ev_usage;
            }
            CanonicalEvent::ThinkingDelta { thinking } => thinking_buf.push_str(&thinking),
            CanonicalEvent::ThinkingSignature { signature } => thinking_sig = Some(signature),
            CanonicalEvent::TextDelta { text } => text_buf.push_str(&text),
            CanonicalEvent::ToolUseComplete {
                id: tool_id,
                name,
                input,
            } => {
                tools
                    .push(json!({"type": "tool_use", "id": tool_id, "name": name, "input": input}));
            }
            CanonicalEvent::StopSequence(value) => stop_sequence = Some(value),
            CanonicalEvent::UsageUpdate(ev_usage) => usage = ev_usage,
            CanonicalEvent::MessageEnd {
                stop_reason: reason,
                usage: ev_usage,
            } => {
                stop_reason = reason;
                if ev_usage.output_tokens > 0 || ev_usage.input_tokens > 0 {
                    usage = ev_usage;
                }
            }
            CanonicalEvent::Error { status, message } => {
                return Err(GatewayError::Upstream { status, message });
            }
            _ => {}
        }
    }

    let mut content = Vec::new();
    if !thinking_buf.is_empty() {
        let mut block = json!({"type": "thinking", "thinking": thinking_buf});
        if let Some(sig) = thinking_sig {
            block["signature"] = json!(sig);
        }
        content.push(block);
    }
    if !text_buf.is_empty() {
        content.push(json!({"type": "text", "text": text_buf}));
    }
    content.extend(tools);

    Ok(Json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": actual_model,
        "content": content,
        "stop_reason": if stop_sequence.is_some() {"stop_sequence"}else{stop_reason.as_anthropic()},
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_input_tokens": usage.cache_read_tokens,
            "cache_creation_input_tokens": usage.cache_write_tokens
        }
    }))
    .into_response())
}
