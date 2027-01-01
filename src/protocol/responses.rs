use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::Json;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tracing::warn;

use crate::backend::{BackendRegistry, EventStream};
use crate::error::GatewayError;
use crate::ir::StopReason;
use crate::ir::{CanonicalEvent, CanonicalRequest, ContentBlock, Message, Role, ToolDef, Usage};
use crate::metrics;
use crate::store::Head;
use crate::store::{DiskResponseStore, StoredResponse, unix_now};

const MAX_CHAIN_DEPTH: usize = 4096;

#[derive(Debug, Clone)]
pub struct ResponsesContext {
    pub response_id: String,
    pub parent_id: Option<String>,
    pub model: String,
    pub instructions: Option<String>,
    pub delta_system: Vec<String>,
    pub delta_messages: Vec<Message>,
    pub should_store: bool,
    pub caller_scope: String,
    pub head: Head,
    pub tools: Option<Vec<ToolDef>>,
    pub warmup: bool,
    fast: bool,
}

pub fn parse_request_value(
    root: Value,
    caller_scope: String,
    session_hint: Option<String>,
    store: &DiskResponseStore,
) -> Result<(CanonicalRequest, ResponsesContext), GatewayError> {
    parse_inner(root, caller_scope, session_hint, store, false)
}

fn parse_inner(
    root: Value,
    caller_scope: String,
    session_hint: Option<String>,
    store: &DiskResponseStore,
    live: bool,
) -> Result<(CanonicalRequest, ResponsesContext), GatewayError> {
    let Value::Object(mut obj) = root else {
        return Err(GatewayError::BadRequest("expected JSON object".to_string()));
    };

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| GatewayError::BadRequest("missing model".to_string()))?
        .to_string();

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (options, max_tokens) = super::options::parse(&obj, super::Protocol::Responses)?;

    let effort = obj
        .get("reasoning")
        .and_then(|val| val.get("effort"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let store_flag = obj.get("store").and_then(Value::as_bool).unwrap_or(true);
    let should_store = store_flag || store.store_when_false;

    let mut instructions = obj
        .get("instructions")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(ToOwned::to_owned);

    let prev_id = obj
        .get("previous_response_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(ToOwned::to_owned);

    if prev_id.is_some()
        && let Some(n) = obj.get("potatocat_saved_bytes").and_then(Value::as_u64)
    {
        metrics::SAVED_INPUT_BYTES.add(n.min(store.max_history_bytes));
    }
    let supplied_tools = obj.contains_key("tools");
    let mut reuse_tools = !supplied_tools
        && prev_id.is_some()
        && obj.get("potatocat_reuse_tools") == Some(&Value::Bool(true));
    let mut tools = Vec::new();
    if let Some(Value::Array(raw_tools)) = obj.remove("tools") {
        for mut item in raw_tools {
            let tool_type = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("function");
            if tool_type != "function" {
                continue;
            }
            let Some(name) = item
                .get("name")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
            else {
                continue;
            };
            let description = item
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let input_schema = item
                .as_object_mut()
                .and_then(|map| map.remove("parameters"))
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            tools.push(ToolDef {
                name,
                description,
                input_schema,
            });
        }
    }

    let affinity = session_hint.or_else(|| {
        obj.get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
    });

    let mut fresh_items = normalize_input_items(obj.remove("input"));
    drop(obj);
    let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    // Without an affinity header or explicit cache key, follow the root of the chain.
    let hot = if live {
        prev_id
            .as_deref()
            .and_then(|id| store.head(&caller_scope, id))
    } else {
        None
    };
    let fast = hot.is_some();
    let mut head = hot.unwrap_or_else(|| Head {
        root_id: response_id.clone(),
        instructions: None,
        depth: 0,
        oldest: unix_now(),
    });
    if head.depth >= MAX_CHAIN_DEPTH {
        return Err(GatewayError::BadRequest("response chain too deep".into()));
    }
    let mut replied = fast;
    let mut chain_chunks = Vec::new();
    if fast {
        if instructions.is_none() {
            instructions = head.instructions.clone();
        }
    } else if let Some(parent) = prev_id.as_deref() {
        chain_chunks = load_history(store, &caller_scope, parent)?;
        head.depth = chain_chunks.len();
        if let Some(first) = chain_chunks.first() {
            head.root_id = first.id.clone();
            head.oldest = first.created_at;
        }
        if let Some(last) = chain_chunks.last() {
            if instructions.is_none() {
                instructions = last.instructions.clone();
            }
            reuse_tools |= last.warmup && !supplied_tools;
        }
        if reuse_tools {
            tools = inherited_tools(&mut chain_chunks);
        }
        replied = chain_chunks.iter().any(|r| {
            r.messages
                .iter()
                .any(|m| matches!(m.role, Role::Assistant | Role::Tool))
        });
    }
    let changed_instructions = fast && instructions != head.instructions;
    head.depth += 1;
    head.instructions = instructions.clone();
    let stored_tools = (!reuse_tools && should_store).then(|| tools.clone());
    if !fast || !reuse_tools {
        options.apply_tools(&mut tools)?;
    }
    let mut fresh_system = Vec::new();
    let mut fresh_messages = Vec::new();
    append_items_to_messages(
        &mut fresh_items,
        &mut fresh_system,
        &mut fresh_messages,
        replied,
    );
    drop(fresh_items);

    let delta_system = if should_store {
        fresh_system.clone()
    } else {
        Vec::new()
    };
    let delta_messages = if should_store {
        fresh_messages.clone()
    } else {
        Vec::new()
    };

    let mut system = Vec::new();
    if let Some(ref instr) = instructions {
        system.push(instr.clone());
    }
    let mut messages: Vec<Message> = Vec::new();
    for node in chain_chunks {
        system.extend(node.system);
        extend_messages(&mut messages, node.messages);
    }
    system.extend(fresh_system);
    extend_messages(&mut messages, fresh_messages);

    let ctx = ResponsesContext {
        response_id: response_id.clone(),
        head: head.clone(),
        tools: stored_tools,
        warmup: false,
        fast,
        parent_id: prev_id,
        model: model.clone(),
        instructions,
        delta_system,
        delta_messages,
        should_store,
        caller_scope: caller_scope.clone(),
    };

    let canonical = CanonicalRequest {
        model,
        stream,
        system,
        messages,
        tools,
        effort,
        max_tokens,
        session_key: affinity.or(Some(head.root_id)),
        options,
        response_id: should_store.then_some(response_id),
        reuse_tools,
        caller_scope,
    };

    if changed_instructions {
        return hydrate(canonical, ctx, store);
    }
    Ok((canonical, ctx))
}

fn inherited_tools(chain: &mut [StoredResponse]) -> Vec<ToolDef> {
    chain
        .iter_mut()
        .rev()
        .find_map(|r| r.tools.take())
        .unwrap_or_default()
}

fn load_history(
    store: &DiskResponseStore,
    scope: &str,
    parent: &str,
) -> Result<Vec<StoredResponse>, GatewayError> {
    let start = std::time::Instant::now();
    let mut remaining = store.max_history_bytes;
    let mut chain = Vec::new();
    let mut visited = HashSet::new();
    let mut cursor = Some(parent.to_owned());
    while let Some(id) = cursor {
        if chain.len() + 1 >= MAX_CHAIN_DEPTH || !visited.insert(id.clone()) {
            return Err(GatewayError::BadRequest(
                "previous_response_id chain exceeded depth or contains a cycle".into(),
            ));
        }
        let mut record = store
            .read_node(scope, &id, &mut remaining)?
            .ok_or_else(|| {
                GatewayError::PreviousResponseNotFound(format!(
                    "Previous response with id '{id}' not found."
                ))
            })?;
        if let Some(output) = record
            .response
            .get_mut("output")
            .and_then(Value::as_array_mut)
        {
            append_items_to_messages(output, &mut record.system, &mut record.messages, true);
        }
        record.response = Value::Null;
        cursor = record.parent_id.take();
        chain.push(record);
    }
    metrics::HISTORY_LOADS.inc();
    metrics::HISTORY_BYTES.add(store.max_history_bytes - remaining);
    metrics::HISTORY_US.elapsed(start);
    chain.reverse();
    Ok(chain)
}

fn hydrate(
    mut req: CanonicalRequest,
    mut ctx: ResponsesContext,
    store: &DiskResponseStore,
) -> Result<(CanonicalRequest, ResponsesContext), GatewayError> {
    let mut chain = load_history(store, &ctx.caller_scope, ctx.parent_id.as_deref().unwrap())?;
    if req.reuse_tools {
        req.tools = inherited_tools(&mut chain);
        req.options.apply_tools(&mut req.tools)?;
    }
    let mut history = Vec::new();
    for node in chain {
        req.system.extend(node.system);
        extend_messages(&mut history, node.messages);
    }
    extend_messages(&mut history, req.messages);
    req.messages = history;
    ctx.fast = false;
    Ok((req, ctx))
}

/// Parsing and cold rehydration share the same admission budget as body decoding.
pub async fn prepare(
    root: Value,
    scope: String,
    hint: Option<String>,
    store: Arc<DiskResponseStore>,
    backends: &BackendRegistry,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> Result<(EventStream, ResponsesContext, bool), GatewayError> {
    let disk = store.clone();
    let (mut req, mut ctx) =
        tokio::task::spawn_blocking(move || parse_inner(root, scope, hint, &disk, true))
            .await
            .map_err(|e| GatewayError::Internal(e.to_string()))??;
    let backend = backends.resolve(&req.model)?;
    let stream = req.stream;
    if ctx.fast {
        if let Some(events) = backend
            .try_delta(ctx.parent_id.as_deref().unwrap(), &mut req)
            .await?
        {
            metrics::DELTA_HITS.inc();
            return Ok((events, ctx, stream));
        }
        (req, ctx) = tokio::task::spawn_blocking(move || hydrate(req, ctx, &store))
            .await
            .map_err(|e| GatewayError::Internal(e.to_string()))??;
    }
    drop(permit);
    let events = backend.invoke(req).await?;
    Ok((events, ctx, stream))
}

fn extend_messages(target: &mut Vec<Message>, incoming: Vec<Message>) {
    for msg in incoming {
        if msg.role == Role::Tool
            && let Some(last) = target.last_mut().filter(|prev| prev.role == Role::Tool)
        {
            last.content.extend(msg.content);
            continue;
        }
        target.push(msg);
    }
}

fn normalize_input_items(raw: Option<Value>) -> Vec<Value> {
    match raw {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}]
        })],
        Some(Value::Array(arr)) => arr,
        Some(other) => vec![other],
    }
}

fn append_items_to_messages(
    items: &mut [Value],
    system: &mut Vec<String>,
    messages: &mut Vec<Message>,
    mut replied: bool,
) {
    for item in items {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        // Preserve the original position of instructions added during a conversation.
        // A tool result or an empty reasoning item also marks a prior model reply.
        replied |= item["role"] == "assistant"
            || matches!(
                item_type,
                "function_call"
                    | "function_call_output"
                    | "custom_tool_call"
                    | "custom_tool_call_output"
                    | "tool_search_call"
                    | "tool_search_output"
                    | "reasoning"
            );
        match item_type {
            "function_call" => {
                let id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args_str = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let input = serde_json::from_str::<Value>(args_str).unwrap_or_else(|_| json!({}));
                let block = ContentBlock::ToolUse { id, name, input };
                if let Some(last) = messages
                    .last_mut()
                    .filter(|msg| msg.role == Role::Assistant)
                {
                    last.content.push(block);
                } else {
                    messages.push(Message {
                        role: Role::Assistant,
                        content: vec![block],
                    });
                }
            }
            "function_call_output" => {
                let tool_use_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let content = super::openai_tool_output(item.get_mut("output").map(Value::take));
                let block = ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error: false,
                };
                if let Some(last) = messages.last_mut().filter(|msg| msg.role == Role::Tool) {
                    last.content.push(block);
                } else {
                    messages.push(Message {
                        role: Role::Tool,
                        content: vec![block],
                    });
                }
            }
            "reasoning" => {
                if let Some(summary) = item.get("summary").and_then(Value::as_array) {
                    let text = summary
                        .iter()
                        .filter_map(|part| part.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("\n");
                    if !text.is_empty() {
                        let block = ContentBlock::Thinking {
                            thinking: text,
                            signature: None,
                        };
                        if let Some(last) = messages
                            .last_mut()
                            .filter(|msg| msg.role == Role::Assistant)
                        {
                            last.content.push(block);
                        } else {
                            messages.push(Message {
                                role: Role::Assistant,
                                content: vec![block],
                            });
                        }
                    }
                }
            }
            _ => {
                let blocks = super::openai_content(item.get_mut("content").map(Value::take));
                let role_str = item.get("role").and_then(Value::as_str).unwrap_or("user");
                match role_str {
                    "system" | "developer" => {
                        super::push_instruction(system, messages, role_str, blocks, replied);
                    }
                    "assistant" => {
                        if !blocks.is_empty() {
                            messages.push(Message {
                                role: Role::Assistant,
                                content: blocks,
                            });
                        }
                    }
                    _ => {
                        if !blocks.is_empty() {
                            messages.push(Message {
                                role: Role::User,
                                content: blocks,
                            });
                        }
                    }
                }
            }
        }
    }
}

pub struct ResponsesFrameEmitter {
    ctx: ResponsesContext,
    store: Arc<DiskResponseStore>,
    created_at: u64,
    seq: u64,
    actual_model: String,
    next_output_index: usize,
    reasoning_item: Option<(usize, String, String)>,
    message_item: Option<(usize, String, String)>,
    tool_items: HashMap<String, (usize, String, String, String, bool)>,
    completed_output: Vec<Value>,
    usage: Usage,
    incomplete: bool,
}

impl ResponsesFrameEmitter {
    pub fn new(ctx: ResponsesContext, store: Arc<DiskResponseStore>) -> Self {
        let actual_model = ctx.model.clone();
        Self {
            ctx,
            store,
            created_at: unix_now(),
            seq: 0,
            actual_model,
            next_output_index: 0,
            reasoning_item: None,
            message_item: None,
            tool_items: HashMap::new(),
            completed_output: Vec::new(),
            usage: Usage::default(),
            incomplete: false,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let current = self.seq;
        self.seq += 1;
        current
    }

    fn base_response(&self, status: &str, output: &[Value]) -> Value {
        let input_total =
            self.usage.input_tokens + self.usage.cache_read_tokens + self.usage.cache_write_tokens;
        json!({
            "id": self.ctx.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.actual_model,
            "output": output,
            "usage": {
                "input_tokens": input_total,
                "input_tokens_details": {
                    "cached_tokens": self.usage.cache_read_tokens
                },
                "output_tokens": self.usage.output_tokens,
                "total_tokens": input_total + self.usage.output_tokens
            }
        })
    }

    pub fn start_frames(&mut self) -> Vec<(&'static str, Value)> {
        let resp = self.base_response("in_progress", &[]);
        let s0 = self.next_seq();
        let s1 = self.next_seq();
        vec![
            (
                "response.created",
                json!({"type": "response.created", "sequence_number": s0, "response": resp}),
            ),
            (
                "response.in_progress",
                json!({"type": "response.in_progress", "sequence_number": s1, "response": resp}),
            ),
        ]
    }

    fn close_reasoning(&mut self, out: &mut Vec<(&'static str, Value)>) {
        if let Some((output_index, item_id, buf)) = self.reasoning_item.take() {
            let item = json!({
                "id": item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": buf}]
            });
            self.completed_output.push(item.clone());
            let seq = self.next_seq();
            out.push((
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "sequence_number": seq,
                    "output_index": output_index,
                    "item": item
                }),
            ));
        }
    }

    fn close_message(&mut self, out: &mut Vec<(&'static str, Value)>) {
        if let Some((output_index, item_id, buf)) = self.message_item.take() {
            let s_done = self.next_seq();
            out.push((
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "sequence_number": s_done,
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "text": buf
                }),
            ));
            let item = json!({
                "id": item_id,
                "type": "message",
                "status": if self.incomplete {"incomplete"} else {"completed"},
                "role": "assistant",
                "content": [{"type": "output_text", "text": buf, "annotations": []}]
            });
            self.completed_output.push(item.clone());
            let s_item = self.next_seq();
            out.push((
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "sequence_number": s_item,
                    "output_index": output_index,
                    "item": item
                }),
            ));
        }
    }

    pub fn push_event(&mut self, ev: CanonicalEvent) -> Vec<(&'static str, Value)> {
        let mut out = Vec::new();
        match ev {
            CanonicalEvent::MessageStart { model, usage, .. } => {
                if !model.is_empty() {
                    self.actual_model = model;
                }
                self.usage = usage;
            }
            CanonicalEvent::ThinkingDelta { thinking } => {
                if self.reasoning_item.is_none() {
                    self.close_message(&mut out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("rs_{}", uuid::Uuid::new_v4().simple());
                    let seq = self.next_seq();
                    out.push((
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "sequence_number": seq,
                            "output_index": output_index,
                            "item": {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": []}
                        }),
                    ));
                    self.reasoning_item = Some((output_index, item_id, String::new()));
                }
                let seq = self.next_seq();
                if let Some((output_index, item_id, buf)) = self.reasoning_item.as_mut() {
                    buf.push_str(&thinking);
                    out.push((
                        "response.reasoning_summary_text.delta",
                        json!({
                            "type": "response.reasoning_summary_text.delta",
                            "sequence_number": seq,
                            "item_id": item_id,
                            "output_index": *output_index,
                            "summary_index": 0,
                            "delta": thinking
                        }),
                    ));
                }
            }
            CanonicalEvent::TextDelta { text } => {
                if self.message_item.is_none() {
                    self.close_reasoning(&mut out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                    let s0 = self.next_seq();
                    let s1 = self.next_seq();
                    out.push((
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "sequence_number": s0,
                            "output_index": output_index,
                            "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                        }),
                    ));
                    out.push((
                        "response.content_part.added",
                        json!({
                            "type": "response.content_part.added",
                            "sequence_number": s1,
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []}
                        }),
                    ));
                    self.message_item = Some((output_index, item_id, String::new()));
                }
                let seq = self.next_seq();
                if let Some((output_index, item_id, buf)) = self.message_item.as_mut() {
                    buf.push_str(&text);
                    out.push((
                        "response.output_text.delta",
                        json!({
                            "type": "response.output_text.delta",
                            "sequence_number": seq,
                            "item_id": item_id,
                            "output_index": *output_index,
                            "content_index": 0,
                            "delta": text
                        }),
                    ));
                }
            }
            CanonicalEvent::ToolUseStart { id, name } => {
                self.close_reasoning(&mut out);
                self.close_message(&mut out);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = format!("fc_{}", uuid::Uuid::new_v4().simple());
                let seq = self.next_seq();
                out.push((
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "sequence_number": seq,
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": id,
                            "name": name,
                            "arguments": ""
                        }
                    }),
                ));
                self.tool_items
                    .insert(id, (output_index, item_id, name, String::new(), false));
            }
            CanonicalEvent::ToolUseInputDelta { id, partial_json } => {
                let seq = self.next_seq();
                if let Some((output_index, item_id, _, args_buf, sent_delta)) =
                    self.tool_items.get_mut(&id)
                {
                    args_buf.push_str(&partial_json);
                    *sent_delta = true;
                    out.push((
                        "response.function_call_arguments.delta",
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "sequence_number": seq,
                            "item_id": item_id,
                            "output_index": *output_index,
                            "delta": partial_json
                        }),
                    ));
                }
            }
            CanonicalEvent::ToolUseComplete { id, name, input } => {
                self.close_reasoning(&mut out);
                self.close_message(&mut out);
                let args_str = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                let (output_index, item_id, final_args) =
                    if let Some((idx, item_id, _, mut buf, sent_delta)) =
                        self.tool_items.remove(&id)
                    {
                        if !sent_delta {
                            let seq = self.next_seq();
                            out.push((
                                "response.function_call_arguments.delta",
                                json!({
                                    "type": "response.function_call_arguments.delta",
                                    "sequence_number": seq,
                                    "item_id": item_id,
                                    "output_index": idx,
                                    "delta": args_str
                                }),
                            ));
                            buf = args_str;
                        } else if buf.is_empty() {
                            buf = args_str;
                        }
                        (idx, item_id, buf)
                    } else {
                        let idx = self.next_output_index;
                        self.next_output_index += 1;
                        let item_id = format!("fc_{}", uuid::Uuid::new_v4().simple());
                        let s0 = self.next_seq();
                        out.push((
                            "response.output_item.added",
                            json!({
                                "type": "response.output_item.added",
                                "sequence_number": s0,
                                "output_index": idx,
                                "item": {
                                    "id": item_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": id,
                                    "name": name,
                                    "arguments": ""
                                }
                            }),
                        ));
                        let s1 = self.next_seq();
                        out.push((
                            "response.function_call_arguments.delta",
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "sequence_number": s1,
                                "item_id": item_id,
                                "output_index": idx,
                                "delta": args_str
                            }),
                        ));
                        (idx, item_id, args_str)
                    };

                let s_done = self.next_seq();
                out.push((
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "sequence_number": s_done,
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": final_args
                    }),
                ));
                let item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": id,
                    "name": name,
                    "arguments": final_args
                });
                self.completed_output.push(item.clone());
                let s_item = self.next_seq();
                out.push((
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "sequence_number": s_item,
                        "output_index": output_index,
                        "item": item
                    }),
                ));
            }
            CanonicalEvent::UsageUpdate(usage) => self.usage = usage,
            CanonicalEvent::MessageEnd { usage, stop_reason } => {
                self.incomplete = stop_reason == StopReason::MaxTokens;
                if usage.output_tokens > 0 || usage.input_tokens > 0 {
                    self.usage = usage;
                }
            }
            CanonicalEvent::Error { message, .. } => {
                let seq = self.next_seq();
                let mut resp = self.base_response("failed", &self.completed_output);
                resp["error"] = json!({"code": "api_error", "message": message});
                out.push((
                    "response.failed",
                    json!({"type": "response.failed", "sequence_number": seq, "response": resp}),
                ));
            }
            CanonicalEvent::ThinkingSignature { .. } | CanonicalEvent::StopSequence(_) => {}
        }
        out
    }

    fn complete(&mut self) -> (Vec<(&'static str, Value)>, Value) {
        let mut out = Vec::new();
        self.close_reasoning(&mut out);
        self.close_message(&mut out);
        let status = if self.incomplete {
            "incomplete"
        } else {
            "completed"
        };
        let mut completed = self.base_response(status, &self.completed_output);
        if self.incomplete {
            completed["incomplete_details"] = json!({"reason":"max_output_tokens"});
            if let Some(item) = completed["output"]
                .as_array_mut()
                .and_then(|items| items.last_mut())
                && item["type"] == "message"
            {
                item["status"] = json!("incomplete");
            }
        }
        completed["previous_response_id"] = json!(self.ctx.parent_id);
        (out, completed)
    }

    fn persist(&mut self, response: Value) -> Result<Value, GatewayError> {
        if !self.ctx.should_store {
            return Ok(response);
        }
        let record = StoredResponse {
            id: self.ctx.response_id.clone(),
            parent_id: self.ctx.parent_id.take(),
            model: self.actual_model.clone(),
            created_at: self.created_at,
            instructions: self.ctx.instructions.take(),
            system: std::mem::take(&mut self.ctx.delta_system),
            messages: std::mem::take(&mut self.ctx.delta_messages),
            tools: self.ctx.tools.take(),
            response,
            warmup: self.ctx.warmup,
        };
        if let Err(err) = self.store.put(&self.ctx.caller_scope, &record) {
            metrics::STORE_FAILURES.inc();
            warn!("failed to persist {}: {err}", record.id);
            return Err(GatewayError::Internal("failed to persist response".into()));
        }
        if !record.warmup {
            self.store
                .remember(&self.ctx.caller_scope, &record.id, self.ctx.head.clone());
        }
        Ok(record.response)
    }

    #[cfg(test)]
    pub fn finish(&mut self) -> (Vec<(&'static str, Value)>, Value) {
        let (out, final_response) = self.complete();
        (out, self.persist(final_response).unwrap())
    }

    async fn finish_result(
        mut self,
    ) -> Result<(Vec<(&'static str, Value)>, Value, u64), GatewayError> {
        let (out, response) = self.complete();
        let seq = self.next_seq();
        let response = if self.ctx.should_store {
            tokio::task::spawn_blocking(move || self.persist(response))
                .await
                .map_err(|e| GatewayError::Internal(e.to_string()))??
        } else {
            response
        };
        Ok((out, response, seq))
    }

    pub async fn finish_async(self) -> Vec<(&'static str, Value)> {
        let failed = self.base_response("failed", &[]);
        let seq = self.seq;
        let result = self.finish_result().await;
        match result {
            Ok((mut out, resp, seq)) => {
                let name = if resp["status"] == "incomplete" {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                let mut payload = json!({"type":name,"sequence_number":seq});
                payload["response"] = resp;
                out.push((name, payload));
                out
            }
            Err(_) => {
                let mut failed = failed;
                failed["error"] =
                    json!({"code":"server_error","message":"failed to persist response"});
                vec![(
                    "response.failed",
                    json!({"type":"response.failed","sequence_number":seq,"response":failed}),
                )]
            }
        }
    }
}

pub fn render_stream(
    ctx: ResponsesContext,
    store: Arc<DiskResponseStore>,
    mut events: EventStream,
) -> Response {
    super::render_sse(move |tx| async move {
        let mut emitter = ResponsesFrameEmitter::new(ctx, store);
        for (name, payload) in emitter.start_frames() {
            if tx
                .send(Ok(Event::default().event(name).data(payload.to_string())))
                .await
                .is_err()
            {
                return;
            }
        }
        let mut failed = false;
        while let Some(ev) = events.next().await {
            if matches!(ev, CanonicalEvent::Error { .. }) {
                failed = true;
            }
            for (name, payload) in emitter.push_event(ev) {
                if tx
                    .send(Ok(Event::default().event(name).data(payload.to_string())))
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
        let tail = emitter.finish_async().await;
        for (name, payload) in tail {
            let _ = tx
                .send(Ok(Event::default().event(name).data(payload.to_string())))
                .await;
        }
    })
}

pub async fn render_json(
    ctx: ResponsesContext,
    store: Arc<DiskResponseStore>,
    mut events: EventStream,
) -> Result<Response, GatewayError> {
    let mut emitter = ResponsesFrameEmitter::new(ctx, store);
    let _ = emitter.start_frames();
    while let Some(ev) = events.next().await {
        if let CanonicalEvent::Error { status, message } = ev {
            return Err(GatewayError::Upstream { status, message });
        }
        let _ = emitter.push_event(ev);
    }
    let (_, completed, _) = emitter.finish_result().await?;
    Ok(Json(completed).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StoreConfig;

    #[test]
    fn stitches_previous_response_from_disk() {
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

        let turn1 = json!({
            "model": "claude-opus-4-6",
            "instructions": "You are helpful.",
            "input": "hello",
            "store": false
        });
        let (req1, ctx1) = parse_request_value(turn1, "key:1".to_string(), None, &store).unwrap();
        assert_eq!(req1.messages.len(), 1);
        let resp1_id = ctx1.response_id.clone();
        let mut emitter = ResponsesFrameEmitter::new(ctx1, store.clone());
        let _ = emitter.start_frames();
        let _ = emitter.push_event(CanonicalEvent::TextDelta {
            text: "hi there".to_string(),
        });
        let _ = emitter.finish();

        let turn2 = json!({
            "model": "claude-opus-4-6",
            "previous_response_id": resp1_id,
            "input": "what did I just say?"
        });
        let (req2, ctx2) = parse_request_value(turn2, "key:1".to_string(), None, &store).unwrap();
        assert_eq!(req2.system, vec!["You are helpful.".to_string()]);
        assert_eq!(req2.messages.len(), 3);
        assert_eq!(ctx2.parent_id.as_deref(), Some(resp1_id.as_str()));
        assert_eq!(ctx2.delta_messages.len(), 1);

        let resp2_id = ctx2.response_id.clone();
        let mut emitter2 = ResponsesFrameEmitter::new(ctx2, store.clone());
        let _ = emitter2.start_frames();
        let _ = emitter2.push_event(CanonicalEvent::TextDelta {
            text: "you said hello".to_string(),
        });
        let _ = emitter2.finish();

        let turn3 = json!({
            "model": "claude-opus-4-6",
            "previous_response_id": resp2_id,
            "input": "great"
        });
        let (req3, ctx3) = parse_request_value(turn3, "key:1".to_string(), None, &store).unwrap();
        assert_eq!(req3.system, vec!["You are helpful.".to_string()]);
        assert_eq!(req3.messages.len(), 5);
        assert_eq!(ctx3.parent_id.as_deref(), Some(resp2_id.as_str()));
        assert_eq!(ctx3.delta_messages.len(), 1);
    }

    #[test]
    fn late_instructions_keep_the_initial_prompt_across_full_and_delta_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(
            DiskResponseStore::new(&StoreConfig {
                state_dir: tmp.path().to_owned(),
                ..Default::default()
            })
            .unwrap(),
        );
        let parse = |body| parse_request_value(body, "caller".into(), None, &store).unwrap();
        let mut history = vec![
            json!({"role":"developer","content":"initial permissions"}),
            json!({"role":"user","content":"begin"}),
        ];
        let (first, ctx) = parse(json!({"model":"claude-test", "input":history}));
        let mut emitter = ResponsesFrameEmitter::new(ctx, store.clone());
        emitter.push_event(CanonicalEvent::ToolUseComplete {
            id: "one".into(),
            name: "read".into(),
            input: json!({}),
        });
        let (_, response) = emitter.finish();
        history.extend_from_slice(response["output"].as_array().unwrap());
        // The first item of a delta may itself be an instruction.
        let tail = [
            json!({"role":"developer","content":"updated workspace"}),
            json!({"type":"function_call_output","call_id":"one","output":"ok"}),
            json!({"role":"system","content":"updated settings"}),
            json!({"role":"user","content":"focus on tests"}),
        ];
        history.extend_from_slice(&tail);
        let (delta, ctx) = parse(
            json!({"model":"claude-test","previous_response_id":response["id"],"input":tail}),
        );
        let (full, _) = parse(json!({"model":"claude-test","input":history}));
        assert_eq!(first.system, ["initial permissions"]);
        assert_eq!(delta.system, first.system);
        assert_eq!(full.system, first.system);
        assert_eq!(delta.session_key, first.session_key);
        assert_eq!(
            serde_json::to_value(&full.messages).unwrap(),
            serde_json::to_value(&delta.messages).unwrap()
        );
        assert!(ctx.delta_system.is_empty());
        assert_eq!(
            ctx.delta_messages
                .iter()
                .map(|m| m.role)
                .collect::<Vec<_>>(),
            [Role::Developer, Role::Tool, Role::System, Role::User]
        );
        let mut emitter = ResponsesFrameEmitter::new(ctx, store.clone());
        emitter.push_event(CanonicalEvent::TextDelta {
            text: "done".into(),
        });
        let (_, next) = emitter.finish();
        let (again, _) =
            parse(json!({"model":"claude-test","previous_response_id":next["id"],"input":"more"}));
        assert_eq!(again.system, first.system);
        assert_eq!(again.session_key, first.session_key);
        assert_eq!(
            again
                .messages
                .iter()
                .filter(|m| m.role == Role::Developer)
                .count(),
            1
        );
    }

    #[test]
    fn parses_images_inside_function_call_output() {
        let tmp = tempfile::tempdir().unwrap();
        let store = DiskResponseStore::new(&StoreConfig {
            state_dir: tmp.path().to_path_buf(),
            response_ttl_hours: 24,
            max_disk_mb: 64,
            store_when_false: true,
            ..Default::default()
        })
        .unwrap();
        let req_val = json!({
            "model": "claude-opus-5-6",
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "call_img_1",
                    "output": [
                        {"type": "input_text", "text": "screenshot taken"},
                        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
                        {"type":"input_text","text":"after"}
                    ]
                }
            ]
        });
        let allocation = req_val["input"][0]["output"][1]["image_url"]
            .as_str()
            .unwrap()
            .as_ptr();
        let (canonical, ctx) =
            parse_request_value(req_val, "key:1".to_string(), None, &store).unwrap();
        assert_eq!(canonical.messages.len(), 1);
        let ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } = &canonical.messages[0].content[0]
        else {
            panic!("expected ToolResult")
        };
        assert_eq!(tool_use_id, "call_img_1");
        assert!(matches!(&content[..], [
            ContentBlock::Text {text: before},
            ContentBlock::Image {media_type,data},
            ContentBlock::Text {text: after},
        ] if before == "screenshot taken" && media_type == "image/png" && data.as_str() == "iVBORw0KGgo=" && after == "after"));
        let ContentBlock::Image { data, .. } = &content[1] else {
            unreachable!()
        };
        assert_eq!(data.as_ptr(), allocation);
        let ContentBlock::ToolResult {
            content: stored, ..
        } = &ctx.delta_messages[0].content[0]
        else {
            panic!()
        };
        let ContentBlock::Image { data: shared, .. } = &stored[1] else {
            panic!()
        };
        assert!(Arc::ptr_eq(data, shared));

        let store = Arc::new(store);
        let (_, response) = ResponsesFrameEmitter::new(ctx, store.clone()).finish();
        let (replayed, _) = parse_request_value(
            json!({"model":"claude-opus-5-6", "input":"next", "previous_response_id":response["id"]}),
            "key:1".into(), None, &store
        ).unwrap();
        assert_eq!(
            serde_json::to_value(&canonical.messages[0]).unwrap(),
            serde_json::to_value(&replayed.messages[0]).unwrap()
        );
    }

    fn disk(path: &std::path::Path) -> Arc<DiskResponseStore> {
        Arc::new(
            DiskResponseStore::new(&StoreConfig {
                state_dir: path.into(),
                ..Default::default()
            })
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn failed_storage_is_never_completed() {
        let tmp = tempfile::tempdir().unwrap();
        let store = disk(tmp.path());
        let (_, ctx) = parse_request_value(
            json!({"model":"claude-test","input":"hi"}),
            "caller".into(),
            None,
            &store,
        )
        .unwrap();
        // Replace the empty fixture directory with a file, even when tests run as root.
        std::fs::remove_dir(store.root_dir()).unwrap();
        std::fs::write(store.root_dir(), b"").unwrap();
        let tail = ResponsesFrameEmitter::new(ctx.clone(), store.clone())
            .finish_async()
            .await;
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].0, "response.failed");
        assert_eq!(tail[0].1["response"]["status"], "failed");
        assert!(store.head("caller", &ctx.response_id).is_none());
        assert!(
            render_json(ctx, store, Box::pin(futures_util::stream::empty()))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn incomplete_is_retrievable_and_stops_at_history_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let store = disk(tmp.path());
        let (_, ctx) = parse_request_value(
            json!({"model":"claude-test","input":"hi"}),
            "caller".into(),
            None,
            &store,
        )
        .unwrap();
        let id = ctx.response_id.clone();
        let mut emitter = ResponsesFrameEmitter::new(ctx, store.clone());
        emitter.push_event(CanonicalEvent::TextDelta {
            text: "partial".into(),
        });
        emitter.push_event(CanonicalEvent::MessageEnd {
            stop_reason: StopReason::MaxTokens,
            usage: Usage::default(),
        });
        let frames = emitter.finish_async().await;
        assert_eq!(frames.last().unwrap().0, "response.incomplete");
        let record = store.get("caller", &id).unwrap().unwrap();
        assert_eq!(
            record.response["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(record.response["output"][0]["status"], "incomplete");
        let mut bytes = store.max_history_bytes;
        store.read_node("caller", &id, &mut bytes).unwrap();
        let mut limited = (*store).clone();
        limited.max_history_bytes = store.max_history_bytes - bytes;
        let (_, ctx) = parse_request_value(
            json!({"model":"claude-test","input":"hi","previous_response_id":id}),
            "caller".into(),
            None,
            &limited,
        )
        .unwrap();
        let child = ctx.response_id.clone();
        ResponsesFrameEmitter::new(ctx, store.clone())
            .finish_async()
            .await;
        assert!(matches!(
            load_history(&limited, "caller", &child),
            Err(GatewayError::PayloadTooLarge(_))
        ));
        assert!(store.delete("caller", &id).unwrap());
        assert!(store.head("caller", &child).is_none());
    }
}
