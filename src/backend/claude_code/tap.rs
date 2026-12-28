use std::collections::{HashMap, HashSet};

use serde_json::Value;
use tokio::sync::mpsc;

use crate::backend::claude_code::proxy::{TapMessage, TapProxy, TapRegistration};
use crate::ir::{CanonicalEvent, StopReason, Usage};

pub const MCP_TOOL_PREFIX: &str = "mcp__tools__";

pub struct TapHandle {
    _registration: TapRegistration,
    rx: mpsc::Receiver<TapMessage>,
    open_streams: HashMap<i64, TapStreamState>,
    started_messages: HashSet<String>,
    dropped_messages: HashSet<String>,
}

#[derive(Default)]
struct TapStreamState {
    msg_id: String,
    block_tools: HashMap<usize, (String, String, String)>,
    usage: Usage,
}

impl TapHandle {
    pub fn attach(proxy: &TapProxy, session_id: &str) -> (Self, Vec<(String, String)>) {
        let (registration, rx, env) = proxy.register_session(session_id);
        let handle = Self {
            _registration: registration,
            rx,
            open_streams: HashMap::new(),
            started_messages: HashSet::new(),
            dropped_messages: HashSet::new(),
        };
        (handle, env)
    }

    // MCP parking can close the SSE stream before its JSONL rows arrive.
    // Keep the selected source for each message until Claude reports turn_duration.
    pub fn finish_turn(&mut self) {
        self.open_streams.clear();
        self.started_messages.clear();
        self.dropped_messages.clear();
    }

    pub fn has_started(&self, msg_id: &str) -> bool {
        self.started_messages.contains(msg_id)
    }

    pub fn mark_dropped(&mut self, msg_id: &str) {
        self.dropped_messages.insert(msg_id.to_string());
    }

    pub fn is_streaming(&self, bare_only: bool) -> bool {
        self.open_streams
            .values()
            .any(|st| !bare_only || st.msg_id.is_empty())
    }

    pub fn drain_events(&mut self) -> Vec<CanonicalEvent> {
        let mut out = Vec::new();
        while out.len() < 64
            && let Ok(msg) = self.rx.try_recv()
        {
            self.handle_message(msg, &mut out);
        }
        out
    }

    pub async fn recv_next(&mut self) -> Option<Vec<CanonicalEvent>> {
        let first = self.rx.recv().await?;
        let mut out = Vec::new();
        self.handle_message(first, &mut out);
        while out.len() < 64
            && let Ok(msg) = self.rx.try_recv()
        {
            self.handle_message(msg, &mut out);
        }
        Some(out)
    }

    fn handle_message(&mut self, msg: TapMessage, out: &mut Vec<CanonicalEvent>) {
        match msg {
            TapMessage::Open { stream_id } => {
                self.open_streams
                    .insert(stream_id, TapStreamState::default());
            }
            TapMessage::End { stream_id } => {
                self.open_streams.remove(&stream_id);
            }
            TapMessage::Event { stream_id, event } => {
                if self.open_streams.contains_key(&stream_id) {
                    self.handle_sse_event(stream_id, &event, out);
                }
            }
        }
    }

    fn handle_sse_event(&mut self, stream_id: i64, ev: &Value, out: &mut Vec<CanonicalEvent>) {
        let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
        if ev_type == "message_start" {
            let msg = ev.get("message").unwrap_or(&Value::Null);
            let msg_id = msg
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if self.dropped_messages.contains(&msg_id)
                || !self.started_messages.insert(msg_id.clone())
            {
                self.open_streams.remove(&stream_id);
                return;
            }
            let model = msg
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let usage = parse_anthropic_usage(msg.get("usage"));
            crate::metrics::TAP_MESSAGES.inc();
            self.open_streams.insert(
                stream_id,
                TapStreamState {
                    msg_id: msg_id.clone(),
                    block_tools: HashMap::new(),
                    usage: usage.clone(),
                },
            );
            out.push(CanonicalEvent::MessageStart {
                id: msg_id,
                model,
                usage,
            });
            return;
        }

        let Some(st) = self.open_streams.get_mut(&stream_id) else {
            return;
        };
        if st.msg_id.is_empty() || self.dropped_messages.contains(&st.msg_id) {
            return;
        }

        match ev_type {
            "content_block_start" => {
                let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = ev.get("content_block").unwrap_or(&Value::Null);
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    let id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let raw_name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    if let Some(stripped) = raw_name.strip_prefix(MCP_TOOL_PREFIX) {
                        let name = stripped.to_string();
                        st.block_tools
                            .insert(index, (id.clone(), name.clone(), String::new()));
                        out.push(CanonicalEvent::ToolUseStart { id, name });
                    }
                }
            }
            "content_block_delta" => {
                let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = ev.get("delta").unwrap_or(&Value::Null);
                match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text_delta" => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str) {
                            out.push(CanonicalEvent::TextDelta {
                                text: text.to_string(),
                            });
                        }
                    }
                    "thinking_delta" => {
                        if let Some(thinking) = delta.get("thinking").and_then(Value::as_str) {
                            out.push(CanonicalEvent::ThinkingDelta {
                                thinking: thinking.to_string(),
                            });
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta.get("signature").and_then(Value::as_str) {
                            out.push(CanonicalEvent::ThinkingSignature {
                                signature: sig.to_string(),
                            });
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str)
                            && let Some((tool_id, _, buf)) = st.block_tools.get_mut(&index)
                        {
                            buf.push_str(partial);
                            out.push(CanonicalEvent::ToolUseInputDelta {
                                id: tool_id.clone(),
                                partial_json: partial.to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some((tool_id, name, buf)) = st.block_tools.remove(&index) {
                    let input = serde_json::from_str::<Value>(&buf)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    out.push(CanonicalEvent::ToolUseComplete {
                        id: tool_id,
                        name,
                        input,
                    });
                }
            }
            "message_delta" => {
                let delta_usage = parse_anthropic_usage(ev.get("usage"));
                if delta_usage.output_tokens > 0 {
                    st.usage.output_tokens = delta_usage.output_tokens;
                }
                if delta_usage.input_tokens > 0 {
                    st.usage.input_tokens = delta_usage.input_tokens;
                }
                if delta_usage.cache_read_tokens > 0 {
                    st.usage.cache_read_tokens = delta_usage.cache_read_tokens;
                }
                if delta_usage.cache_write_tokens > 0 {
                    st.usage.cache_write_tokens = delta_usage.cache_write_tokens;
                }
                out.push(CanonicalEvent::UsageUpdate(st.usage.clone()));
                if let Some(stop) = ev["delta"]["stop_sequence"].as_str() {
                    out.push(CanonicalEvent::StopSequence(stop.into()));
                }
                if let Some(reason) = ev
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                    && reason == "max_tokens"
                {
                    out.push(CanonicalEvent::MessageEnd {
                        stop_reason: StopReason::MaxTokens,
                        usage: st.usage.clone(),
                    });
                }
            }
            _ => {}
        }
    }
}

pub fn strip_mcp_prefix(name: &str) -> &str {
    name.strip_prefix(MCP_TOOL_PREFIX).unwrap_or(name)
}

pub fn parse_anthropic_usage(val: Option<&Value>) -> Usage {
    let Some(obj) = val.and_then(Value::as_object) else {
        return Usage::default();
    };
    Usage {
        input_tokens: obj.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        output_tokens: obj
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: obj
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: obj
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}
