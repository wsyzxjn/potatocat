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
use crate::store::unix_now;

pub fn parse_request_value(
    mut root: Value,
    caller_scope: String,
    session_hint: Option<String>,
) -> Result<CanonicalRequest, GatewayError> {
    let obj = root
        .as_object_mut()
        .ok_or_else(|| GatewayError::BadRequest("expected JSON object".to_string()))?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| GatewayError::BadRequest("missing model".to_string()))?
        .to_string();

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (options, max_tokens) = super::options::parse(obj, super::Protocol::Chat)?;

    let effort = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let raw_msgs = obj
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| GatewayError::BadRequest("missing messages array".to_string()))?;

    let mut system = Vec::new();
    let mut messages = Vec::new();

    let mut replied = false;
    for item in raw_msgs {
        let content = item.get_mut("content").map(Value::take);
        let role_str = item.get("role").and_then(Value::as_str).unwrap_or("user");
        replied |= matches!(role_str, "assistant" | "tool");
        match role_str {
            "system" | "developer" => {
                let blocks = super::openai_content(content);
                super::push_instruction(&mut system, &mut messages, role_str, blocks, replied);
            }
            "tool" => {
                let call_id = item
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let content = super::openai_tool_output(content);
                messages.push(Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: call_id,
                        content,
                        is_error: false,
                    }],
                });
            }
            "assistant" => {
                let mut blocks = super::openai_content(content);
                if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        let id = call
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let func = call.get("function");
                        let name = func
                            .and_then(|fn_val| fn_val.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let args_str = func
                            .and_then(|fn_val| fn_val.get("arguments"))
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let input =
                            serde_json::from_str::<Value>(args_str).unwrap_or_else(|_| json!({}));
                        blocks.push(ContentBlock::ToolUse { id, name, input });
                    }
                }
                messages.push(Message {
                    role: Role::Assistant,
                    content: blocks,
                });
            }
            _ => {
                messages.push(Message {
                    role: Role::User,
                    content: super::openai_content(content),
                });
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = obj.get("tools").and_then(Value::as_array) {
        for item in raw_tools {
            let func = item.get("function").unwrap_or(item);
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let input_schema = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            tools.push(ToolDef {
                name: name.to_string(),
                description,
                input_schema,
            });
        }
    }

    let session_key = session_hint.or_else(|| {
        obj.get("user")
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

pub fn render_stream(model: String, mut events: EventStream, include_usage: bool) -> Response {
    super::render_sse(move |tx| async move {
        let mut chat_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
        let mut actual_model = model;
        let created = unix_now();
        let mut role_sent = false;
        let mut next_tool_index: usize = 0;
        let mut tool_indices: HashMap<String, usize> = HashMap::new();
        let mut tool_sent_delta: HashMap<String, bool> = HashMap::new();
        let mut final_usage = Usage::default();
        let mut final_stop = StopReason::EndTurn;

        while let Some(ev) = events.next().await {
            match ev {
                CanonicalEvent::MessageStart {
                    id,
                    model: ev_model,
                    usage,
                } => {
                    if !id.is_empty() {
                        chat_id = id;
                    }
                    if !ev_model.is_empty() {
                        actual_model = ev_model;
                    }
                    final_usage = usage;
                    if !role_sent {
                        role_sent = true;
                        let chunk = json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": actual_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                    }
                }
                CanonicalEvent::ThinkingDelta { thinking } => {
                    let chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": actual_model,
                        "choices": [{"index": 0, "delta": {"reasoning_content": thinking}, "finish_reason": null}]
                    });
                    let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                }
                CanonicalEvent::TextDelta { text } => {
                    let chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": actual_model,
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
                    });
                    let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                }
                CanonicalEvent::ToolUseStart { id, name } => {
                    let idx = next_tool_index;
                    next_tool_index += 1;
                    tool_indices.insert(id.clone(), idx);
                    tool_sent_delta.insert(id.clone(), false);
                    let chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": actual_model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "id": id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": ""}
                                }]
                            },
                            "finish_reason": null
                        }]
                    });
                    let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                }
                CanonicalEvent::ToolUseInputDelta { id, partial_json } => {
                    if let Some(&idx) = tool_indices.get(&id) {
                        tool_sent_delta.insert(id, true);
                        let chunk = json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": actual_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "function": {"arguments": partial_json}
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                    }
                }
                CanonicalEvent::ToolUseComplete { id, name, input } => {
                    let args_str =
                        serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                    if let Some(&idx) = tool_indices.get(&id) {
                        if !tool_sent_delta.get(&id).copied().unwrap_or(false) {
                            let chunk = json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": actual_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": idx,
                                            "function": {"arguments": args_str}
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            });
                            let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                        }
                    } else {
                        let idx = next_tool_index;
                        next_tool_index += 1;
                        tool_indices.insert(id.clone(), idx);
                        let chunk = json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": actual_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": args_str}
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                    }
                }
                CanonicalEvent::UsageUpdate(usage) => final_usage = usage,
                CanonicalEvent::MessageEnd { stop_reason, usage } => {
                    final_stop = stop_reason;
                    if usage.output_tokens > 0 || usage.input_tokens > 0 {
                        final_usage = usage;
                    }
                }
                CanonicalEvent::Error { message, .. } => {
                    let err_chunk = json!({"error": {"message": message, "type": "api_error"}});
                    let _ = tx
                        .send(Ok(Event::default().data(err_chunk.to_string())))
                        .await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
                CanonicalEvent::ThinkingSignature { .. } | CanonicalEvent::StopSequence(_) => {}
            }
        }

        let final_chunk = json!({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": actual_model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": final_stop.as_chat()}]
        });
        let _ = tx
            .send(Ok(Event::default().data(final_chunk.to_string())))
            .await;
        if include_usage {
            let usage_chunk = json!({
                "id":chat_id,"object":"chat.completion.chunk","created":created,"model":actual_model,
                "choices":[],
                "usage": {
                    "prompt_tokens": final_usage.input_tokens + final_usage.cache_read_tokens + final_usage.cache_write_tokens,
                    "completion_tokens": final_usage.output_tokens,
                    "total_tokens": final_usage.input_tokens + final_usage.cache_read_tokens + final_usage.cache_write_tokens + final_usage.output_tokens
                }
            });
            let _ = tx
                .send(Ok(Event::default().data(usage_chunk.to_string())))
                .await;
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    })
}

pub async fn render_json(model: String, mut events: EventStream) -> Result<Response, GatewayError> {
    let mut chat_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let mut actual_model = model;
    let created = unix_now();
    let mut text_buf = String::new();
    let mut reasoning_buf = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut usage = Usage::default();
    let mut stop_reason = StopReason::EndTurn;

    while let Some(ev) = events.next().await {
        match ev {
            CanonicalEvent::MessageStart {
                id,
                model: ev_model,
                usage: ev_usage,
            } => {
                if !id.is_empty() {
                    chat_id = id;
                }
                if !ev_model.is_empty() {
                    actual_model = ev_model;
                }
                usage = ev_usage;
            }
            CanonicalEvent::TextDelta { text } => text_buf.push_str(&text),
            CanonicalEvent::ThinkingDelta { thinking } => reasoning_buf.push_str(&thinking),
            CanonicalEvent::ToolUseComplete { id, name, input } => {
                let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args}
                }));
            }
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

    let mut message = json!({
        "role": "assistant",
        "content": if text_buf.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(text_buf) }
    });
    if !reasoning_buf.is_empty() {
        message["reasoning_content"] = json!(reasoning_buf);
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = json!(tool_calls);
    }

    let prompt_tokens = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens;
    Ok(Json(json!({
        "id": chat_id,
        "object": "chat.completion",
        "created": created,
        "model": actual_model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": stop_reason.as_chat()
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": prompt_tokens + usage.output_tokens
        }
    }))
    .into_response())
}
