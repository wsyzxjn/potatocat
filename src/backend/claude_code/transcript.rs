use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Notify;

use serde_json::Value;

use crate::backend::claude_code::tap::{MCP_TOOL_PREFIX, parse_anthropic_usage, strip_mcp_prefix};
use crate::ir::{CanonicalEvent, Usage};

#[derive(Debug, Clone)]
pub enum TranscriptRow {
    UserPromptSeen,
    AssistantMessage {
        id: String,
        model: String,
        content: Vec<Value>,
        usage: Usage,
        truncated: bool,
        stop_sequence: Option<String>,
    },
    ApiError {
        status: u16,
        message: String,
    },
    TurnDone,
}

pub struct TranscriptTail {
    projects_dir: PathBuf,
    session_id: String,
    start_offset: u64,
    reader: Option<BufReader<File>>,
    pub changed: Arc<Notify>,
    watcher: Option<RecommendedWatcher>,
    partial: Vec<u8>,
    failed: bool,
}

impl TranscriptTail {
    pub fn new(projects_dir: PathBuf, session_id: String) -> Self {
        let start_offset = find_transcript_file(&projects_dir, &session_id)
            .and_then(|path| fs::metadata(path).ok())
            .map(|meta| meta.len())
            .unwrap_or(0);
        Self {
            projects_dir,
            session_id,
            start_offset,
            reader: None,
            partial: Vec::new(),
            changed: Default::default(),
            watcher: None,
            failed: false,
        }
    }

    pub fn poll(&mut self) -> Vec<TranscriptRow> {
        if self.reader.is_none() {
            let Some(path) = find_transcript_file(&self.projects_dir, &self.session_id) else {
                return Vec::new();
            };
            let Ok(mut file) = File::open(&path) else {
                return Vec::new();
            };
            if self.start_offset > 0 {
                let _ = file.seek(SeekFrom::Start(self.start_offset));
            }
            let changed = self.changed.clone();
            if let Ok(mut watcher) =
                notify::recommended_watcher(move |_: notify::Result<notify::Event>| {
                    changed.notify_one()
                })
                && watcher.watch(&path, RecursiveMode::NonRecursive).is_ok()
            {
                self.watcher = Some(watcher);
            }
            self.reader = Some(BufReader::with_capacity(64 * 1024, file));
        }

        let mut rows = Vec::new();
        let Some(reader) = self.reader.as_mut() else {
            return rows;
        };
        const MAX_LINE: usize = 16 * 1024 * 1024;
        let mut read = 0;
        while rows.len() < 64 {
            let left = MAX_LINE + 1 - self.partial.len();
            match (&mut *reader)
                .take(left as u64)
                .read_until(b'\n', &mut self.partial)
            {
                Ok(0) | Err(_) => break,
                Ok(_) if self.partial.len() > MAX_LINE => {
                    self.partial = Vec::new();
                    self.failed = true;
                    rows.push(TranscriptRow::ApiError {
                        status: 502,
                        message: "transcript line exceeds 16 MiB".into(),
                    });
                    break;
                }
                Ok(size) if self.partial.last() == Some(&b'\n') => {
                    read += size;
                    if let Some(parsed) = parse_row(&self.partial, &mut self.failed) {
                        rows.push(parsed);
                    }
                    self.partial.clear();
                    if self.partial.capacity() > 256 * 1024 {
                        self.partial = Vec::new();
                    }
                }
                Ok(_) => break,
            }
            if read >= 1024 * 1024 || rows.len() == 64 {
                self.changed.notify_one();
                break;
            }
        }
        rows
    }
}

pub(super) fn find_transcript_file(projects_dir: &Path, session_id: &str) -> Option<PathBuf> {
    let target_name = format!("{session_id}.jsonl");
    let entries = fs::read_dir(projects_dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path().join(&target_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn parse_row(line: &[u8], failed: &mut bool) -> Option<TranscriptRow> {
    let mut root: Value = serde_json::from_slice(line).ok()?;
    if root.get("isSidechain").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    let row_type = root.get("type").and_then(Value::as_str).unwrap_or("");
    match row_type {
        "queue-operation" => {
            if root.get("operation").and_then(Value::as_str) == Some("enqueue") {
                return Some(TranscriptRow::UserPromptSeen);
            }
        }
        "user" => {
            let is_meta = root.get("isMeta").and_then(Value::as_bool).unwrap_or(false);
            if !is_meta && is_user_prompt(root.get("message")) {
                *failed = false;
                return Some(TranscriptRow::UserPromptSeen);
            }
        }
        "assistant" => {
            let mut msg = root.get_mut("message")?.take();
            let id = msg
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let model = msg
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let content = match msg.get_mut("content").map(Value::take).unwrap_or_default() {
                Value::Array(parts) => parts,
                _ => Vec::new(),
            };
            let is_api_error = root
                .get("isApiErrorMessage")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if model == "<synthetic>" && is_api_error {
                *failed = true;
                let text = content
                    .iter()
                    .filter_map(|blk| {
                        if blk.get("type").and_then(Value::as_str) == Some("text") {
                            blk.get("text").and_then(Value::as_str)
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("");
                let status = root
                    .get("apiErrorStatus")
                    .and_then(Value::as_u64)
                    .unwrap_or(502) as u16;
                return Some(TranscriptRow::ApiError {
                    status,
                    message: if text.is_empty() {
                        "Claude Code returned an API error".to_string()
                    } else {
                        text
                    },
                });
            }
            let usage = parse_anthropic_usage(msg.get("usage"));
            return Some(TranscriptRow::AssistantMessage {
                id,
                model,
                content,
                usage,
                truncated: msg["stop_reason"] == "max_tokens",
                stop_sequence: msg["stop_sequence"].as_str().map(str::to_owned),
            });
        }
        "system" if root.get("subtype").and_then(Value::as_str) == Some("turn_duration") => {
            let was_failed = *failed;
            *failed = false;
            if !was_failed {
                return Some(TranscriptRow::TurnDone);
            }
        }
        _ => {}
    }
    None
}

fn is_user_prompt(msg: Option<&Value>) -> bool {
    let Some(content) = msg.and_then(|val| val.get("content")) else {
        return false;
    };
    match content {
        Value::String(text) => !text.is_empty(),
        Value::Array(blocks) => {
            if blocks.is_empty() {
                return false;
            }
            !blocks
                .iter()
                .any(|blk| blk.get("type").and_then(Value::as_str) == Some("tool_result"))
        }
        _ => false,
    }
}

pub fn normalize_tool_name(raw: &str) -> String {
    strip_mcp_prefix(raw).to_string()
}

pub(super) fn block_event(mut block: Value) -> Option<CanonicalEvent> {
    match block["type"].as_str()? {
        "thinking" => Some(CanonicalEvent::ThinkingDelta {
            thinking: block["thinking"].as_str()?.to_owned(),
        }),
        "text" => Some(CanonicalEvent::TextDelta {
            text: block["text"].as_str()?.to_owned(),
        }),
        "tool_use" => Some(CanonicalEvent::ToolUseComplete {
            id: block["id"].as_str()?.to_owned(),
            name: block["name"]
                .as_str()?
                .strip_prefix(MCP_TOOL_PREFIX)?
                .to_owned(),
            input: block
                .get_mut("input")
                .map(Value::take)
                .unwrap_or_else(|| serde_json::json!({})),
        }),
        _ => None,
    }
}
