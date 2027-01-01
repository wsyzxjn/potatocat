use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Child;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use base64::read::DecoderReader;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::{Notify, OwnedSemaphorePermit, mpsc, oneshot};
use tracing::{debug, warn};

use crate::backend::claude_code::mcp_helper::{McpCallbackRequest, McpCallbackResponse, McpTool};
use crate::backend::claude_code::proxy::{PROXY_CA_DIR_PREFIX, TapProxy};
use crate::backend::claude_code::pty::{spawn_in_pty, terminal, terminate_process_group};
use crate::backend::claude_code::tap::{MCP_TOOL_PREFIX, TapHandle};
use crate::backend::claude_code::transcript::{
    TranscriptRow, TranscriptTail, block_event, find_transcript_file, normalize_tool_name,
};
use crate::config::ClaudeCodeConfig;
use crate::error::GatewayError;
use crate::ir::{CanonicalEvent, ContentBlock, Message, Role, StopReason, ToolDef, Usage};
use crate::ir::{CanonicalRequest, ToolChoice};
use crate::metrics;

const USER_MARK: &str = "[user message]\n";
const ASYNC_PTY_WRITE_THRESHOLD: usize = 4 * 1024;

enum PasteExpectation {
    Image,
    Text {
        tail_compact: String,
        byte_len: usize,
    },
}

impl PasteExpectation {
    fn from_text(text: &str) -> Option<Self> {
        if text.is_empty() {
            return None;
        }
        let tail_line = text.trim().rsplit('\n').next().unwrap_or("").trim();
        let mut tail_chars: Vec<char> = tail_line.chars().rev().take(16).collect();
        tail_chars.reverse();
        let tail_snippet: String = tail_chars.into_iter().collect();
        let tail_compact = compact_whitespace(&tail_snippet);
        Some(Self::Text {
            tail_compact,
            byte_len: text.len(),
        })
    }

    fn shown(&self, before: &str, now: &str) -> bool {
        static IMAGE: OnceLock<Regex> = OnceLock::new();
        static TEXT: OnceLock<Regex> = OnceLock::new();
        if before == now {
            return false;
        }
        let markers = match self {
            Self::Image => IMAGE.get_or_init(|| Regex::new(r"\[Image #\d+\]").unwrap()),
            Self::Text { tail_compact, .. } => {
                // Existing lines can scroll off while an identical suffix is typed.
                if !tail_compact.is_empty()
                    && (now.ends_with(tail_compact)
                        || now.matches(tail_compact.as_str()).count()
                            > before.matches(tail_compact.as_str()).count())
                {
                    return true;
                }
                TEXT.get_or_init(|| Regex::new(r"\[Pasted text #\d+[^\]\n]*\]").unwrap())
            }
        };
        // Old markers remain on screen across pastes. A redraw alone is not an acknowledgement.
        markers.find_iter(now).any(|m| !before.contains(m.as_str()))
    }
}

pub struct PendingToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments: Value,
    pub responder: oneshot::Sender<McpCallbackResponse>,
}

pub struct ClaudeSession {
    _slot: OwnedSemaphorePermit,
    _registration: metrics::ChildRegistration,
    live_guard: Option<LiveSessionGuard>,
    pub session_id: String,
    pub model: String,
    pub system_hash: [u8; 32],
    pub tools: Vec<ToolDef>,
    pub last_used: Instant,
    pub parked_since: Option<Instant>,
    run_dir: tempfile::TempDir,
    pty_writer: Arc<Mutex<File>>,
    screen: Arc<Mutex<vt100::Parser>>,
    screen_notify: Arc<Notify>,
    child: Arc<Mutex<Option<Child>>>,
    exited: Arc<Mutex<Option<String>>>,
    exit_notify: Arc<Notify>,
    tap: Option<TapHandle>,
    transcript: TranscriptTail,
    buffered_rows: VecDeque<TranscriptRow>,
    mcp_rx: mpsc::Receiver<PendingToolCall>,
    // A single Claude turn can span many MCP pauses and API responses.
    // Answering a call removes its pending callback, not its delivery record.
    emitted_tools: HashSet<String>,
    // An announced tool may not reach MCP until the previous callback is answered.
    pending_tools: HashMap<String, Option<oneshot::Sender<McpCallbackResponse>>>,
    mcp_task: tokio::task::JoinHandle<()>,
    listed_file: Option<PathBuf>,
    user_rows_seen: usize,
    busy: bool,
    auto_trust: bool,
    turn_timeout: Duration,
    pub last_response: Option<String>,
    pub settings: [u8; 32],
    pub delta: bool,
    pub failed: bool,
    pub api_error: bool,
    paste_delay: Duration,
    delivered_messages: usize,
    history_hash: [u8; 32],
    reply: ReplyDigest,
}

pub(super) struct LiveSessionGuard {
    id: String,
    live: Arc<std::sync::Mutex<HashSet<String>>>,
}

impl LiveSessionGuard {
    pub(super) fn acquire(live: &Arc<std::sync::Mutex<HashSet<String>>>, id: String) -> Self {
        if let Ok(mut guard) = live.lock() {
            guard.insert(id.clone());
        }
        Self {
            id,
            live: live.clone(),
        }
    }

    pub(super) fn try_acquire(
        live: &Arc<std::sync::Mutex<HashSet<String>>>,
        id: String,
    ) -> Option<Self> {
        let inserted = live.lock().ok()?.insert(id.clone());
        inserted.then(|| Self {
            id,
            live: live.clone(),
        })
    }
}

impl Drop for LiveSessionGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.live.lock() {
            guard.remove(&self.id);
        }
    }
}

#[derive(Debug)]
struct PromptPiece {
    text: Option<String>,
    image_path: Option<PathBuf>,
}

pub fn hash_system_prompts(system: &[String]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in system {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

// Hash the canonical input directly, without retaining a copy of the conversation.
fn history_hash(mut hash: [u8; 32], messages: &[Message]) -> [u8; 32] {
    let mut idx = 0;
    while idx < messages.len() {
        if messages[idx].role == Role::Assistant {
            let mut reply = ReplyDigest::default();
            while idx < messages.len() && messages[idx].role == Role::Assistant {
                for block in &messages[idx].content {
                    match block {
                        ContentBlock::Text { text } => reply.text.update(text),
                        ContentBlock::ToolUse { id, name, input } => reply.tool(id, name, input),
                        _ => {}
                    }
                }
                idx += 1;
            }
            hash = reply.append(hash);
        } else {
            let mut h = Sha256::new();
            h.update(hash);
            serde_json::to_writer(&mut h, &messages[idx]).expect("serializable IR");
            hash = h.finalize().into();
            idx += 1;
        }
    }
    hash
}

fn logical_len(messages: &[Message]) -> usize {
    let mut count = 0;
    let mut idx = 0;
    while idx < messages.len() {
        if messages[idx].role == Role::Assistant {
            while idx < messages.len() && messages[idx].role == Role::Assistant {
                idx += 1;
            }
        } else {
            idx += 1;
        }
        count += 1;
    }
    count
}

fn prefix_end(messages: &[Message], logical_count: usize) -> Option<usize> {
    let mut idx = 0;
    let mut seen = 0;
    while seen < logical_count {
        if idx >= messages.len() {
            return None;
        }
        if messages[idx].role == Role::Assistant {
            while idx < messages.len() && messages[idx].role == Role::Assistant {
                idx += 1;
            }
        } else {
            idx += 1;
        }
        seen += 1;
    }
    Some(idx)
}

fn generation_body(req: &CanonicalRequest, builtins: bool) -> serde_json::Map<String, Value> {
    let mut body = serde_json::Map::new();
    let opts = &req.options;
    if !opts.stop_sequences.is_empty() {
        body.insert("stop_sequences".into(), json!(opts.stop_sequences));
    }
    let mut choice = match &opts.tool_choice {
        ToolChoice::Named(name) => json!({"type":"tool","name":format!("{MCP_TOOL_PREFIX}{name}")}),
        ToolChoice::Required => json!({"type":"any"}),
        ToolChoice::Auto if opts.serial_tools && (builtins || !req.tools.is_empty()) => {
            json!({"type":"auto"})
        }
        _ => Value::Null,
    };
    if !choice.is_null() {
        if opts.serial_tools {
            choice["disable_parallel_tool_use"] = json!(true);
        }
        body.insert("tool_choice".into(), choice);
    }
    if let Some(schema) = &opts.output_schema {
        let mut output = json!({"format":{"type":"json_schema","schema":schema}});
        if let Some(effort) = &req.effort {
            output["effort"] = json!(effort);
        }
        body.insert("output_config".into(), output);
    }
    body
}

pub fn settings(req: &CanonicalRequest) -> [u8; 32] {
    let mut hasher = Sha256::new();
    serde_json::to_writer(
        &mut hasher,
        &(
            &req.effort,
            req.max_tokens,
            &req.options.tool_choice,
            req.options.serial_tools,
            &req.options.stop_sequences,
            &req.options.output_schema,
        ),
    )
    .unwrap();
    hasher.finalize().into()
}

mod hex32 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&hex::encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 32], D::Error> {
        let raw = String::deserialize(deserializer)?;
        let decoded = hex::decode(&raw).map_err(serde::de::Error::custom)?;
        decoded
            .try_into()
            .map_err(|_| serde::de::Error::custom("expected 32-byte hex digest"))
    }
}

fn empty_sha256() -> [u8; 32] {
    Sha256::new().finalize().into()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplyHash {
    #[serde(with = "hex32")]
    pub text: [u8; 32],
    #[serde(with = "hex32")]
    pub tools: [u8; 32],
}

impl ReplyHash {
    pub fn is_empty(&self) -> bool {
        let empty = empty_sha256();
        self.text == empty && self.tools == empty
    }

    fn append(&self, hash: [u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(hash);
        h.update(self.text);
        h.update(self.tools);
        h.finalize().into()
    }

    fn matches(&self, replies: &[Message]) -> bool {
        let mut received = ReplyDigest::default();
        for block in replies.iter().flat_map(|msg| &msg.content) {
            match block {
                ContentBlock::Text { text } => received.text.update(text),
                ContentBlock::ToolUse { id, name, input } => received.tool(id, name, input),
                ContentBlock::Thinking { .. } => {}
                _ => return false,
            }
        }
        &received.finish() == self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumePoint {
    pub id: String,
    #[serde(with = "hex32")]
    pub system: [u8; 32],
    #[serde(with = "hex32")]
    pub hash: [u8; 32],
    pub count: usize,
    pub reply: ReplyHash,
    #[serde(default)]
    pub awaiting_reply: bool,
}
impl ResumePoint {
    pub fn matches(&self, req: &CanonicalRequest) -> bool {
        self.system == hash_system_prompts(&req.system)
            && matches_history(
                self.count,
                self.hash,
                &self.reply,
                &req.messages,
                self.awaiting_reply,
            )
    }
}

fn matches_history(
    count: usize,
    hash: [u8; 32],
    reply: &ReplyHash,
    messages: &[Message],
    allow_empty_retry: bool,
) -> bool {
    let Some(split) = prefix_end(messages, count) else {
        return false;
    };
    let (prefix, rest) = messages.split_at(split);
    let replies = rest
        .iter()
        .take_while(|m| m.role == Role::Assistant)
        .count();
    let has_next =
        rest.len() > replies || (allow_empty_retry && rest.is_empty() && reply.is_empty());
    has_next && history_hash([0; 32], prefix) == hash && reply.matches(&rest[..replies])
}

// Clients may omit thinking or split the same assistant text into different chunks.
#[derive(Default, Clone)]
struct ReplyDigest {
    text: Sha256,
    tools: Sha256,
}

impl ReplyDigest {
    fn finish(&self) -> ReplyHash {
        ReplyHash {
            text: self.text.clone().finalize().into(),
            tools: self.tools.clone().finalize().into(),
        }
    }

    fn is_empty(&self) -> bool {
        self.finish().is_empty()
    }

    fn append(&self, hash: [u8; 32]) -> [u8; 32] {
        self.finish().append(hash)
    }

    fn tool(&mut self, id: &str, name: &str, input: &Value) {
        serde_json::to_writer(&mut self.tools, &(id, name, input)).expect("serializable tool");
    }

    fn record(&mut self, event: &CanonicalEvent) {
        match event {
            CanonicalEvent::TextDelta { text } => self.text.update(text),
            CanonicalEvent::ToolUseComplete { id, name, input } => self.tool(id, name, input),
            _ => {}
        }
    }
}

pub(super) fn has_transcript(cfg: &ClaudeCodeConfig, session_id: &str) -> bool {
    let projects_dir = resolve_claude_config_dir(cfg).join("projects");
    find_transcript_file(&projects_dir, session_id).is_some()
}

fn mcp_content(content: Vec<ContentBlock>) -> Value {
    let mut parts: Vec<Value> = content
        .into_iter()
        .filter_map(|part| match part {
            ContentBlock::Text { text } => Some(json!({"type": "text", "text": text})),
            ContentBlock::Image { media_type, data } => Some(json!({
                "type": "image", "data": data, "mimeType": media_type
            })),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        parts.push(json!({"type":"text", "text":""}));
    }
    Value::Array(parts)
}

impl ClaudeSession {
    pub async fn spawn(
        cfg: &ClaudeCodeConfig,
        model: &str,
        request: Option<&CanonicalRequest>,
        resume: Option<&ResumePoint>,
        tap_proxy: Option<&TapProxy>,
        slot: OwnedSemaphorePermit,
    ) -> Result<Self, GatewayError> {
        let start = Instant::now();
        let effort = request.and_then(|r| r.effort.as_deref());
        let system = request.map_or(&[][..], |r| r.system.as_slice());
        let tools = request.map_or(&[][..], |r| r.tools.as_slice());
        let session_id = resume
            .map(|r| r.id.clone())
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let run_dir = tempfile::Builder::new()
            .prefix("potatocat-run-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .map_err(|err| GatewayError::Internal(format!("create run dir: {err}")))?;

        let (tap_handle, tap_env) = if let Some(proxy) = tap_proxy {
            let (handle, env) = TapHandle::attach(proxy, &session_id);
            (Some(handle), env)
        } else {
            (None, Vec::new())
        };

        let (mcp_tx, mcp_rx) = mpsc::channel::<PendingToolCall>(16);
        let socket_path = run_dir.path().join("mcp.sock");
        let listener = UnixListener::bind(&socket_path)
            .map_err(|err| GatewayError::Internal(format!("bind mcp socket: {err}")))?;
        let _ = fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600));

        let mut args = vec!["--model".to_string(), model.to_string()];
        let mut allowed_tools = Vec::new();

        let builtins = !cfg.builtin_tools.is_empty()
            && request.is_none_or(|r| r.options.tool_choice == ToolChoice::Auto);
        if builtins {
            let joined = cfg.builtin_tools.join(",");
            args.push("--tools".to_string());
            args.push(joined);
            for item in &cfg.builtin_tools {
                allowed_tools.push(item.clone());
            }
        } else {
            args.push("--tools".to_string());
            args.push(String::new());
        }

        let mut listed_file = None;
        if !tools.is_empty() {
            let tools_path = run_dir.path().join("tools.json");
            let listed_path = run_dir.path().join("listed");
            let mcp_tools: Vec<McpTool> = tools.iter().map(McpTool::from).collect();
            let tools_json = serde_json::to_vec(&mcp_tools)
                .map_err(|err| GatewayError::Internal(format!("serialize tools: {err}")))?;
            fs::write(&tools_path, tools_json)
                .map_err(|err| GatewayError::Internal(format!("write tools.json: {err}")))?;
            let _ = fs::set_permissions(&tools_path, fs::Permissions::from_mode(0o600));

            let self_exe = std::env::current_exe()
                .map_err(|err| GatewayError::Internal(format!("resolve current exe: {err}")))?;
            let mcp_cfg = json!({
                "mcpServers": {
                    "tools": {
                        "command": self_exe.to_string_lossy(),
                        "args": [
                            "mcp-helper",
                            socket_path.to_string_lossy(),
                            tools_path.to_string_lossy(),
                            listed_path.to_string_lossy()
                        ]
                    }
                }
            });
            args.push("--strict-mcp-config".to_string());
            args.push("--mcp-config".to_string());
            args.push(mcp_cfg.to_string());
            allowed_tools.push("mcp__tools".to_string());
            listed_file = Some(listed_path);
        } else {
            args.push("--strict-mcp-config".to_string());
            args.push("--mcp-config".to_string());
            args.push(json!({"mcpServers": {}}).to_string());
        }

        args.push("--setting-sources".to_string());
        args.push(String::new());
        args.push("--settings".to_string());
        args.push(
            json!({
                "disableDeepLinkRegistration": "disable",
                "showThinkingSummaries": true,
                "workflowKeywordTriggerEnabled": false
            })
            .to_string(),
        );

        if let Some(eff) = effort
            && !eff.is_empty()
        {
            args.push("--effort".to_string());
            args.push(eff.to_string());
        }

        args.push(
            if resume.is_some() {
                "--resume"
            } else {
                "--session-id"
            }
            .to_string(),
        );
        args.push(session_id.clone());

        if !system.is_empty() {
            let prompt_path = run_dir.path().join("append-system.md");
            fs::write(&prompt_path, system.join("\n\n"))
                .map_err(|err| GatewayError::Internal(format!("write system prompt: {err}")))?;
            let _ = fs::set_permissions(&prompt_path, fs::Permissions::from_mode(0o600));
            args.push("--append-system-prompt-file".to_string());
            args.push(prompt_path.to_string_lossy().into_owned());
        }

        args.push("--disable-slash-commands".to_string());
        args.push("--permission-mode".to_string());
        args.push("default".to_string());
        if !allowed_tools.is_empty() {
            args.push("--allowedTools".to_string());
            args.push(allowed_tools.join(","));
        }
        args.push("--no-chrome".to_string());

        let mut extra = tap_env;
        // Claude Code copies pasted images to its own temp tree. Keep those
        // copies inside the session TempDir, including on failed/cancelled turns.
        for name in ["CLAUDE_CODE_TMPDIR", "TMPDIR"] {
            extra.push((name.into(), run_dir.path().to_string_lossy().into_owned()));
        }
        if let Some(req) = request {
            if let Some(limit) = req.max_tokens {
                extra.push(("CLAUDE_CODE_MAX_OUTPUT_TOKENS".into(), limit.to_string()));
            }
            let body = generation_body(req, builtins);
            if !body.is_empty() {
                let encoded = serde_json::to_string(&body).unwrap();
                if encoded.len() > 120 * 1024 {
                    return Err(GatewayError::BadRequest(
                        "generation options too large for CLI".into(),
                    ));
                }
                extra.push(("CLAUDE_CODE_EXTRA_BODY".into(), encoded));
            }
        }
        let env = build_claude_env(cfg, &extra);
        let config_dir = resolve_claude_config_dir(cfg);
        let projects_dir = config_dir.join("projects");
        let transcript = TranscriptTail::new(projects_dir, session_id.clone());

        let workdir = cfg.workdir.as_deref().unwrap_or_else(|| run_dir.path());
        let _ = fs::create_dir_all(workdir);

        let (master, mut child) =
            spawn_in_pty(&cfg.binary, &args, &env, Some(workdir)).map_err(|err| {
                GatewayError::Internal(format!(
                    "failed to spawn claude binary {}: {err}",
                    cfg.binary.display()
                ))
            })?;

        let mut reader_fd = master.try_clone().map_err(|err| {
            terminate_process_group(&mut child, Duration::ZERO);
            GatewayError::Internal(format!("clone pty master: {err}"))
        })?;
        let pty_writer = Arc::new(Mutex::new(master));
        let screen = Arc::new(Mutex::new(terminal()));
        let screen_notify = Arc::new(Notify::new());
        let registration = metrics::ChildRegistration::new(child.id());
        let child_arc = Arc::new(Mutex::new(Some(child)));
        let exited = Arc::new(Mutex::new(None));
        let exit_notify = Arc::new(Notify::new());

        {
            let writer_ref = pty_writer.clone();
            let screen_ref = screen.clone();
            let notify_ref = screen_notify.clone();
            let child_ref = child_arc.clone();
            let exited_ref = exited.clone();
            let exit_notify_ref = exit_notify.clone();

            std::thread::spawn(move || {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    match reader_fd.read(&mut buf) {
                        Ok(0) => break,
                        Ok(count) => {
                            let slice = &buf[..count];
                            if contains_bytes(slice, b"\x1b[6n")
                                && let Ok(mut writer) = writer_ref.lock()
                            {
                                let _ = writer.write_all(b"\x1b[1;1R");
                            }
                            if (contains_bytes(slice, b"\x1b[c")
                                || contains_bytes(slice, b"\x1b[0c"))
                                && let Ok(mut writer) = writer_ref.lock()
                            {
                                let _ = writer.write_all(b"\x1b[?62;c");
                            }
                            if let Ok(mut scr) = screen_ref.lock() {
                                // Claude Code repaints changed cells only, sometimes mid-marker.
                                scr.process(slice);
                            }
                            notify_ref.notify_waiters();
                        }
                        Err(_) => break,
                    }
                }
                let status_text = if let Ok(mut guard) = child_ref.lock() {
                    if let Some(proc_child) = guard.as_mut() {
                        match proc_child.wait() {
                            Ok(status) => format!("exited with {status}"),
                            Err(err) => format!("wait error: {err}"),
                        }
                    } else {
                        "terminated".to_string()
                    }
                } else {
                    "ended".to_string()
                };
                if let Ok(mut guard) = exited_ref.lock() {
                    *guard = Some(status_text);
                }
                exit_notify_ref.notify_waiters();
            });
        }

        let mut session = Self {
            _slot: slot,
            _registration: registration,
            live_guard: None,
            session_id,
            model: model.to_string(),
            system_hash: hash_system_prompts(system),
            tools: tools.to_vec(),
            last_used: Instant::now(),
            parked_since: None,
            run_dir,
            pty_writer,
            screen,
            screen_notify,
            child: child_arc,
            exited,
            exit_notify,
            tap: tap_handle,
            transcript,
            buffered_rows: VecDeque::new(),
            mcp_rx,
            emitted_tools: HashSet::new(),
            pending_tools: HashMap::new(),
            mcp_task: tokio::spawn(run_mcp_socket_server(listener, mcp_tx)),
            listed_file,
            user_rows_seen: 0,
            busy: false,
            auto_trust: cfg.auto_trust,
            turn_timeout: Duration::from_secs(cfg.turn_timeout_secs),
            last_response: None,
            settings: request.map(settings).unwrap_or_default(),
            delta: false,
            failed: false,
            api_error: false,
            paste_delay: Duration::from_millis(cfg.paste_delay_ms),
            delivered_messages: resume.map_or(0, |r| r.count),
            history_hash: resume.map_or([0; 32], |r| r.hash),
            reply: ReplyDigest::default(),
        };

        session
            .wait_ready(Duration::from_secs(cfg.ready_timeout_secs))
            .await?;
        metrics::PTY_STARTS.inc();
        metrics::PTY_START_US.elapsed(start);
        if resume.is_some() {
            metrics::NATIVE_RESUMES.inc();
        }
        debug!(session_id = %session.session_id, model = %session.model, "claude PTY session ready");
        Ok(session)
    }

    pub fn is_alive(&self) -> bool {
        self.exited
            .lock()
            .map(|guard| guard.is_none())
            .unwrap_or(false)
    }

    pub fn over_rss_limit(&self, limit_mb: u64) -> bool {
        limit_mb > 0
            && !self.has_any_pending_tools()
            && self
                .child_rss_bytes()
                .is_some_and(|rss| rss > limit_mb.saturating_mul(1024 * 1024))
    }

    pub fn matches_history(&self, messages: &[Message]) -> bool {
        let reply = self.reply.finish();
        matches_history(
            self.delivered_messages,
            self.history_hash,
            &reply,
            messages,
            false,
        )
    }

    pub(super) fn set_live_guard(&mut self, guard: LiveSessionGuard) {
        self.live_guard = Some(guard);
    }

    pub(super) fn can_resume_after_failure(&self) -> bool {
        self.api_error
            && self.delivered_messages > 0
            && !self.has_any_pending_tools()
            && self.reply.is_empty()
    }

    pub fn resume_point(&self) -> ResumePoint {
        let reply = self.reply.finish();
        ResumePoint {
            id: self.session_id.clone(),
            system: self.system_hash,
            hash: self.history_hash,
            count: self.delivered_messages,
            awaiting_reply: self.api_error && reply.is_empty() && !self.has_any_pending_tools(),
            reply,
        }
    }

    pub fn child_rss_bytes(&self) -> Option<u64> {
        let pid = self.child.lock().ok()?.as_ref()?.id();
        metrics::rss_bytes(pid)
    }

    pub fn has_pending_tool(&self, call_id: &str) -> bool {
        self.pending_tools.contains_key(call_id)
    }

    pub fn has_any_pending_tools(&self) -> bool {
        !self.pending_tools.is_empty()
    }

    // Tap, transcript and MCP can each be the first to report the same call.
    fn announce_tool(&mut self, id: &str) -> bool {
        if !self.emitted_tools.insert(id.to_owned()) {
            return false;
        }
        self.pending_tools.insert(id.to_owned(), None);
        true
    }

    fn plain_screen(&self) -> String {
        self.screen.lock().unwrap().screen().contents()
    }

    fn compact_screen(&self) -> String {
        compact_whitespace(&self.plain_screen())
    }

    fn last_screen_snippet(&self) -> String {
        let cleaned = self.compact_screen();
        if cleaned.len() > 500 {
            cleaned[cleaned.ceil_char_boundary(cleaned.len() - 500)..].to_string()
        } else {
            cleaned
        }
    }

    fn write_pty(&self, bytes: &[u8]) -> Result<(), GatewayError> {
        let mut guard = self
            .pty_writer
            .lock()
            .map_err(|_| GatewayError::Internal("pty writer lock poisoned".to_string()))?;
        guard
            .write_all(bytes)
            .map_err(|err| GatewayError::Upstream {
                status: 502,
                message: format!("pty write failed: {err}"),
            })?;
        let _ = guard.flush();
        Ok(())
    }

    async fn write_pty_paste(&self, text: String) -> Result<(), GatewayError> {
        let is_small = text.len() <= ASYNC_PTY_WRITE_THRESHOLD;
        let writer = self.pty_writer.clone();
        let do_write = move || -> Result<(), GatewayError> {
            let mut guard = writer
                .lock()
                .map_err(|_| GatewayError::Internal("pty writer lock poisoned".to_string()))?;
            guard
                .write_all(b"\x1b[200~")
                .and_then(|_| guard.write_all(text.as_bytes()))
                .and_then(|_| guard.write_all(b"\x1b[201~"))
                .map_err(|err| GatewayError::Upstream {
                    status: 502,
                    message: format!("pty write failed: {err}"),
                })?;
            let _ = guard.flush();
            Ok(())
        };
        if is_small {
            return do_write();
        }
        tokio::task::spawn_blocking(do_write)
            .await
            .map_err(|err| GatewayError::Internal(format!("pty write task failed: {err}")))?
    }

    fn tools_listed(&self) -> bool {
        match &self.listed_file {
            None => true,
            Some(path) => path.exists(),
        }
    }

    async fn wait_ready(&mut self, timeout: Duration) -> Result<(), GatewayError> {
        let deadline = Instant::now() + timeout;
        static SIGN_IN_RE: OnceLock<Regex> = OnceLock::new();
        static FIRST_RUN_RE: OnceLock<Regex> = OnceLock::new();
        static TRUST_NO_RE: OnceLock<Regex> = OnceLock::new();
        static TRUST_YES_RE: OnceLock<Regex> = OnceLock::new();

        let sign_in_re = SIGN_IN_RE.get_or_init(|| {
            Regex::new(
                r"Select login method|Log in with your Claude account|claude\.ai/oauth/authorize",
            )
            .unwrap()
        });
        let first_run_re = FIRST_RUN_RE
            .get_or_init(|| Regex::new(r"Security notes:.*Press Enter to continue").unwrap());
        let trust_no_re = TRUST_NO_RE.get_or_init(|| Regex::new(r"❯\s*No,\s*exit").unwrap());
        let trust_yes_re = TRUST_YES_RE.get_or_init(|| Regex::new(r"❯\s*Yes,\s*I trust").unwrap());

        let mut trust_answered = 0usize;
        let mut yes_since: Option<Instant> = None;
        let mut last_down: Option<Instant> = None;
        let mut saw_prompt = false;

        loop {
            if let Some(reason) = self.exited.lock().ok().and_then(|guard| guard.clone()) {
                return Err(GatewayError::Upstream {
                    status: 502,
                    message: format!(
                        "Claude Code exited before prompt ({reason}): {}",
                        self.last_screen_snippet()
                    ),
                });
            }

            let plain = self.plain_screen();
            let compact = compact_whitespace(&plain);

            if sign_in_re.is_match(&plain) {
                return Err(GatewayError::Upstream {
                    status: 401,
                    message: format!(
                        "Claude Code requires interactive sign-in: {}",
                        self.last_screen_snippet()
                    ),
                });
            }
            if first_run_re.is_match(&compact) {
                return Err(GatewayError::Upstream {
                    status: 502,
                    message: format!(
                        "Claude Code first-run onboarding incomplete: {}",
                        self.last_screen_snippet()
                    ),
                });
            }
            if plain.contains("trust this folder") {
                if !self.auto_trust {
                    return Err(GatewayError::Upstream {
                        status: 502,
                        message: "Claude Code asked to trust workdir and auto_trust is false"
                            .to_string(),
                    });
                }
                if trust_answered < 3 {
                    let no_pos = last_match_start(trust_no_re, &plain);
                    let yes_pos = last_match_start(trust_yes_re, &plain);
                    if yes_pos > no_pos {
                        let started = *yes_since.get_or_insert_with(Instant::now);
                        if started.elapsed() >= Duration::from_millis(300) {
                            trust_answered += 1;
                            yes_since = None;
                            self.write_pty(b"\r")?;
                        }
                    } else if no_pos >= 0 {
                        yes_since = None;
                        let can_down = last_down
                            .map(|ts| ts.elapsed() >= Duration::from_secs(1))
                            .unwrap_or(true);
                        if can_down {
                            last_down = Some(Instant::now());
                            self.write_pty(b"\x1b[B")?;
                        }
                    }
                }
            } else if plain.contains("keep browser tools off") {
                self.write_pty(b"\x1b")?;
            } else if plain.contains("Choose the text style") {
                self.write_pty(b"\r")?;
            } else if plain.contains("❯\u{00a0}") {
                if self.tools_listed() {
                    return Ok(());
                }
                saw_prompt = true;
            }

            if Instant::now() >= deadline {
                if saw_prompt {
                    return Err(GatewayError::Upstream {
                        status: 504,
                        message: format!(
                            "Claude Code showed prompt but MCP tools were not listed within {}s",
                            timeout.as_secs()
                        ),
                    });
                }
                return Err(GatewayError::Upstream {
                    status: 504,
                    message: format!(
                        "Claude Code did not become ready within {}s: {}",
                        timeout.as_secs(),
                        self.last_screen_snippet()
                    ),
                });
            }

            tokio::select! {
                _ = self.screen_notify.notified() => {}
                _ = self.exit_notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_millis(150)) => {}
            }
        }
    }

    pub async fn run_turn(
        &mut self,
        mut messages: Vec<Message>,
        tools: Vec<ToolDef>,
        tx: mpsc::Sender<CanonicalEvent>,
    ) -> Result<Option<CanonicalEvent>, GatewayError> {
        self.last_used = Instant::now();
        self.parked_since = None;
        self.api_error = false;
        let delta = std::mem::take(&mut self.delta);
        let mut total_messages = logical_len(&messages);
        let seed = if delta {
            total_messages += self.delivered_messages;
            if self.reply.is_empty() {
                self.history_hash
            } else {
                total_messages += 1;
                self.reply.append(self.history_hash)
            }
        } else {
            [0; 32]
        };
        let next_hash = history_hash(seed, &messages);
        if !delta && self.delivered_messages > 0 {
            let split = prefix_end(&messages, self.delivered_messages).unwrap_or(messages.len());
            let replies = messages[split..]
                .iter()
                .take_while(|m| m.role == Role::Assistant)
                .count();
            messages.drain(..split + replies);
            if messages.is_empty() {
                messages.push(Message {
                    role: Role::User,
                    content: vec![ContentBlock::Text {
                        text: "Continue.".to_string(),
                    }],
                });
            }
        }
        let mut early_results = HashMap::new();
        if self.has_any_pending_tools() {
            // Queue new instructions and user input while Claude is still waiting.
            // Releasing MCP first would let the next model request race ahead.
            let mut results = Vec::new();
            messages.retain_mut(|msg| {
                results.extend(
                    msg.content
                        .extract_if(.., |b| matches!(b, ContentBlock::ToolResult { .. })),
                );
                !msg.content.is_empty()
            });
            if !messages.is_empty() {
                let pieces = self.build_prompt_pieces(messages)?;
                self.send_pieces(pieces).await?;
            }
            let mut updated_tools = if self.tools != tools {
                self.tools = tools;
                Some(self.tools.iter().map(McpTool::from).collect())
            } else {
                None
            };
            for block in results {
                let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } = block
                else {
                    continue;
                };
                let Some(responder) = self.pending_tools.remove(&tool_use_id) else {
                    continue;
                };
                let response = McpCallbackResponse {
                    content: mcp_content(content),
                    is_error,
                    tools: std::mem::take(&mut updated_tools),
                };
                if let Some(responder) = responder {
                    let _ = responder.send(response);
                } else {
                    early_results.insert(tool_use_id, response);
                }
            }
        } else {
            drop(tools);
            let pieces = self.build_prompt_pieces(messages)?;
            self.send_pieces(pieces).await?;
        }
        self.history_hash = next_hash;
        self.reply = ReplyDigest::default();
        self.delivered_messages = total_messages;
        self.stream_turn_events(tx, early_results).await
    }

    fn build_prompt_pieces(
        &self,
        messages: Vec<Message>,
    ) -> Result<Vec<PromptPiece>, GatewayError> {
        let mut pieces = Vec::new();
        let mut text_buf = String::new();
        let mut img_counter = 0usize;
        let multiple = messages.len() > 1;

        for msg in messages {
            let reminder = matches!(msg.role, Role::System | Role::Developer);
            if multiple && !text_buf.is_empty() {
                text_buf.push_str("\n\n");
            }
            if reminder {
                text_buf.push_str("<system-reminder>\n");
            } else if multiple {
                let label = match msg.role {
                    Role::Assistant => "Assistant",
                    Role::Tool => "Tool",
                    _ => "User",
                };
                text_buf.push_str(&format!("[{label}]\n"));
            }
            for block in msg.content {
                self.append_prompt_block(block, &mut text_buf, &mut pieces, &mut img_counter)?;
            }
            if reminder {
                text_buf.push_str("\n</system-reminder>");
            }
        }

        if !text_buf.is_empty() || pieces.is_empty() {
            pieces.push(PromptPiece {
                text: Some(if text_buf.trim().is_empty() {
                    ".".to_string()
                } else {
                    text_buf
                }),
                image_path: None,
            });
        }
        Ok(pieces)
    }

    fn append_prompt_block(
        &self,
        block: ContentBlock,
        text_buf: &mut String,
        pieces: &mut Vec<PromptPiece>,
        img_counter: &mut usize,
    ) -> Result<(), GatewayError> {
        match block {
            ContentBlock::Text { text } if !text.is_empty() => {
                if !text_buf.is_empty() && !text_buf.ends_with('\n') {
                    text_buf.push_str("\n\n");
                }
                if text_buf.is_empty() {
                    *text_buf = text;
                } else {
                    text_buf.push_str(&text);
                }
            }
            ContentBlock::Image { media_type, data } => {
                if !text_buf.is_empty() {
                    text_buf.push_str("\n\n");
                    pieces.push(PromptPiece {
                        text: Some(std::mem::take(text_buf)),
                        image_path: None,
                    });
                }
                *img_counter += 1;
                pieces.push(PromptPiece {
                    text: None,
                    image_path: Some(self.write_temp_image(*img_counter, &media_type, &data)?),
                });
            }
            ContentBlock::ToolUse { id, name, input } => {
                text_buf.push_str(&format!("\n[tool_call {name} id={id}]: {input}\n"));
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                text_buf.push_str(&format!(
                    "\n[tool_result id={tool_use_id} error={is_error}]:\n"
                ));
                for part in content {
                    self.append_prompt_block(part, text_buf, pieces, img_counter)?;
                }
                if !text_buf.is_empty() {
                    text_buf.push('\n');
                }
            }
            ContentBlock::Text { .. } | ContentBlock::Thinking { .. } => {}
        }
        Ok(())
    }

    fn write_temp_image(
        &self,
        index: usize,
        media_type: &str,
        data: &str,
    ) -> Result<PathBuf, GatewayError> {
        let ext = match media_type {
            "image/png" => "png",
            "image/jpeg" | "image/jpg" => "jpg",
            "image/gif" => "gif",
            "image/webp" => "webp",
            other => {
                return Err(GatewayError::BadRequest(format!(
                    "unsupported image media type: {other}"
                )));
            }
        };
        let mut decoded =
            DecoderReader::new(data.as_bytes(), &base64::engine::general_purpose::STANDARD);
        let img_dir = self.run_dir.path().join("images");
        fs::create_dir_all(&img_dir)
            .map_err(|err| GatewayError::Internal(format!("create image dir: {err}")))?;
        let path = img_dir.join(format!("image-{index}.{ext}"));
        let mut file = std::io::BufWriter::new(
            File::create(&path)
                .map_err(|err| GatewayError::Internal(format!("create image file: {err}")))?,
        );
        std::io::copy(&mut decoded, &mut file)
            .and_then(|_| file.flush())
            .map_err(|err| {
                if err.kind() == std::io::ErrorKind::InvalidData {
                    GatewayError::BadRequest(format!("invalid base64 image: {err}"))
                } else {
                    GatewayError::Internal(format!("write image file: {err}"))
                }
            })?;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        Ok(path)
    }

    async fn paste_pieces(&self, pieces: Vec<PromptPiece>) -> Result<(), GatewayError> {
        let count = pieces.len();
        for (idx, piece) in pieces.into_iter().enumerate() {
            let (text, expectation) = if let Some(path) = piece.image_path {
                (path.to_string_lossy().into_owned(), PasteExpectation::Image)
            } else if let Some(raw) = piece.text {
                let text = if idx == 0 {
                    pasteable_text(raw, self.busy)
                } else {
                    clean_paste(raw)
                };
                let Some(expectation) = PasteExpectation::from_text(&text) else {
                    continue;
                };
                (text, expectation)
            } else {
                continue;
            };
            // Wait for each text segment before sending the next image path. The
            // CLI can otherwise insert the image at the previous cursor position.
            let before = self.compact_screen();
            self.write_pty_paste(text).await?;
            if !self.wait_paste_shown(&expectation, &before).await? {
                // Final text still has transcript acknowledgement after Enter.
                let missing = match expectation {
                    PasteExpectation::Image => "image",
                    PasteExpectation::Text { .. } if idx + 1 < count => "text before image",
                    PasteExpectation::Text { .. } => continue,
                };
                return Err(GatewayError::Upstream {
                    status: 502,
                    message: format!("Claude Code did not confirm pasted {missing}"),
                });
            }
        }
        Ok(())
    }

    async fn send_pieces(&mut self, pieces: Vec<PromptPiece>) -> Result<(), GatewayError> {
        let before_rows = self.user_rows_seen;
        self.paste_pieces(pieces).await?;
        if !self.paste_delay.is_zero() {
            tokio::time::sleep(self.paste_delay).await;
        }

        for _attempt in 0..4 {
            self.write_pty(b"\r")?;
            let wait_until = Instant::now() + Duration::from_secs(3);
            while Instant::now() < wait_until {
                for row in self.transcript.poll() {
                    if matches!(row, TranscriptRow::UserPromptSeen) {
                        self.user_rows_seen += 1;
                        self.busy = true;
                    } else {
                        self.buffered_rows.push_back(row);
                    }
                }
                if self.user_rows_seen > before_rows {
                    let _ = fs::remove_dir_all(self.run_dir.path().join("images"));
                    return Ok(());
                }
                if let Some(reason) = self.exited.lock().ok().and_then(|guard| guard.clone()) {
                    return Err(GatewayError::Upstream {
                        status: 502,
                        message: format!("Claude Code exited after paste ({reason})"),
                    });
                }
                tokio::select! {
                    _ = self.transcript.changed.notified()=>{}
                    _ = self.screen_notify.notified()=>{}
                    _ = tokio::time::sleep(Duration::from_millis(30))=>{}
                }
            }
        }

        let _ = fs::remove_dir_all(self.run_dir.path().join("images"));
        Err(GatewayError::Upstream {
            status: 504,
            message: format!(
                "Claude Code did not accept pasted message: {}",
                self.last_screen_snippet()
            ),
        })
    }

    async fn wait_paste_shown(
        &self,
        expectation: &PasteExpectation,
        before: &str,
    ) -> Result<bool, GatewayError> {
        let wait_secs = match expectation {
            PasteExpectation::Image => 10,
            PasteExpectation::Text { byte_len, .. } => 10 + (byte_len / (64 * 1024)) as u64,
        };
        let deadline = Instant::now() + Duration::from_secs(wait_secs);

        while Instant::now() < deadline {
            if let Some(reason) = self.exited.lock().ok().and_then(|guard| guard.clone()) {
                return Err(GatewayError::Upstream {
                    status: 502,
                    message: format!("Claude Code exited while receiving paste ({reason})"),
                });
            }
            if expectation.shown(before, &self.compact_screen()) {
                return Ok(true);
            }
            tokio::select! {
                _ = self.screen_notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_millis(80)) => {}
            }
        }
        Ok(false)
    }

    pub(super) fn interrupt_turn(&mut self) {
        self.busy = false;
        let _ = self.write_pty(b"\x1b");
        debug!(session_id = %self.session_id, "sent Escape to interrupt claude turn");
    }

    async fn stream_turn_events(
        &mut self,
        tx: mpsc::Sender<CanonicalEvent>,
        mut early_results: HashMap<String, McpCallbackResponse>,
    ) -> Result<Option<CanonicalEvent>, GatewayError> {
        let deadline = Instant::now() + self.turn_timeout;
        let mut last_usage = Usage::default();
        let mut saw_tool_announcement = false;
        let mut first_tool_at: Option<Instant> = None;
        let mut last_tool_at: Option<Instant> = None;
        let mut tap_events = Vec::new();
        let mut ready_call = None;
        let mut final_reason = StopReason::EndTurn;
        let mut settle_until = None;

        'events: loop {
            if let Some(ref mut tap) = self.tap {
                tap_events.extend(tap.drain_events());
            }
            for ev in tap_events.drain(..) {
                match &ev {
                    CanonicalEvent::MessageEnd { stop_reason, usage } => {
                        final_reason = *stop_reason;
                        last_usage = usage.clone();
                        continue;
                    }
                    CanonicalEvent::UsageUpdate(usage)
                    | CanonicalEvent::MessageStart { usage, .. } => last_usage = usage.clone(),
                    CanonicalEvent::ToolUseStart { id, .. }
                    | CanonicalEvent::ToolUseInputDelta { id, .. }
                        if self.emitted_tools.contains(id) =>
                    {
                        continue;
                    }
                    CanonicalEvent::ToolUseComplete { id, .. } => {
                        if !self.announce_tool(id) {
                            continue;
                        }
                        saw_tool_announcement = true;
                    }
                    _ => {}
                }
                self.reply.record(&ev);
                if tx.send(ev).await.is_err() {
                    return Ok(None);
                }
            }

            // Drain the end of the tap through the same filters as live events.
            if let Some(until) = settle_until {
                if let Some(tap) = &mut self.tap {
                    if tap.is_streaming(false)
                        && let Ok(Some(events)) =
                            tokio::time::timeout_at(until, tap.recv_next()).await
                    {
                        tap_events = events;
                        continue;
                    }
                    tap.finish_turn();
                }
                self.emitted_tools.clear();
                self.pending_tools.clear();
                self.busy = false;
                self.last_used = Instant::now();
                return Ok(Some(CanonicalEvent::MessageEnd {
                    stop_reason: final_reason,
                    usage: last_usage,
                }));
            }

            while let Some(call) = ready_call.take().or_else(|| self.mcp_rx.try_recv().ok()) {
                if let Some(response) = early_results.remove(&call.call_id) {
                    let _ = call.responder.send(response);
                    continue;
                }
                let call_id = call.call_id;
                let first_delivery = self.announce_tool(&call_id);
                let Some(slot @ None) = self.pending_tools.get_mut(&call_id) else {
                    continue;
                };
                *slot = Some(call.responder);
                if first_delivery {
                    let clean_name = normalize_tool_name(&call.name);
                    self.reply.tool(&call_id, &clean_name, &call.arguments);
                    let _ = tx
                        .send(CanonicalEvent::ToolUseComplete {
                            id: call_id,
                            name: clean_name,
                            input: call.arguments,
                        })
                        .await;
                }
                let now = Instant::now();
                if first_tool_at.is_none() {
                    first_tool_at = Some(now);
                }
                last_tool_at = Some(now);
            }

            if let Some(tool_ts) = first_tool_at {
                let streaming = self
                    .tap
                    .as_ref()
                    .map(|handle| handle.is_streaming(false))
                    .unwrap_or(false);
                let all_expected_arrived =
                    saw_tool_announcement && self.pending_tools.values().all(Option::is_some);
                let quiet_settled = last_tool_at
                    .map(|ts| ts.elapsed() >= Duration::from_millis(150))
                    .unwrap_or(false);
                let max_wait_reached = tool_ts.elapsed() >= Duration::from_millis(1500);
                if (!streaming && (all_expected_arrived || quiet_settled)) || max_wait_reached {
                    self.parked_since = Some(Instant::now());
                    self.last_used = Instant::now();
                    return Ok(Some(CanonicalEvent::MessageEnd {
                        stop_reason: StopReason::ToolUse,
                        usage: last_usage,
                    }));
                }
            }

            for row in self.transcript.poll() {
                self.buffered_rows.push_back(row);
            }
            while let Some(row) = self.buffered_rows.pop_front() {
                match row {
                    TranscriptRow::UserPromptSeen => {
                        self.user_rows_seen += 1;
                        self.busy = true;
                    }
                    TranscriptRow::AssistantMessage {
                        id,
                        model,
                        content,
                        usage,
                        truncated,
                        stop_sequence,
                    } => {
                        if id.is_empty() || model == "<synthetic>" {
                            continue;
                        }
                        if let Some(tap) = &mut self.tap {
                            if tap.has_started(&id) {
                                continue;
                            }
                            tap.mark_dropped(&id);
                        }
                        if truncated {
                            final_reason = StopReason::MaxTokens;
                        }
                        if usage.input_tokens > 0 || usage.output_tokens > 0 {
                            last_usage = usage.clone();
                        }
                        if let Some(sequence) = stop_sequence {
                            let _ = tx.send(CanonicalEvent::StopSequence(sequence)).await;
                        }
                        // An MCP callback may have delivered some or all of this row.
                        // Start a message only when there's a fresh block to send.
                        let mut start = Some(CanonicalEvent::MessageStart { id, model, usage });
                        for event in content.into_iter().filter_map(block_event) {
                            if let CanonicalEvent::ToolUseComplete { id, .. } = &event {
                                if !self.announce_tool(id) {
                                    continue;
                                }
                                saw_tool_announcement = true;
                            }
                            if let Some(start) = start.take() {
                                metrics::TRANSCRIPT_MESSAGES.inc();
                                let _ = tx.send(start).await;
                            }
                            self.reply.record(&event);
                            if tx.send(event).await.is_err() {
                                return Ok(None);
                            }
                        }
                    }
                    TranscriptRow::ApiError { status, message } => {
                        self.busy = false;
                        self.failed = true;
                        self.api_error = true;
                        self.last_used = Instant::now();
                        return Ok(Some(CanonicalEvent::Error { status, message }));
                    }
                    TranscriptRow::TurnDone => {
                        settle_until =
                            Some(tokio::time::Instant::now() + Duration::from_millis(600));
                        continue 'events;
                    }
                }
            }

            if let Some(reason) = self.exited.lock().ok().and_then(|guard| guard.clone()) {
                return Ok(Some(CanonicalEvent::Error {
                    status: 502,
                    message: format!("Claude Code exited mid-turn ({reason})"),
                }));
            }
            if Instant::now() >= deadline {
                self.failed = true;
                self.interrupt_turn();
                return Ok(Some(CanonicalEvent::Error {
                    status: 504,
                    message: "Claude Code turn timed out".to_string(),
                }));
            }

            tokio::select! {
                events = async { self.tap.as_mut().unwrap().recv_next().await }, if self.tap.is_some() => {
                    tap_events = events.unwrap_or_default();
                }
                call=self.mcp_rx.recv()=>ready_call=call,
                _ = self.exit_notify.notified() => {}
                _ = self.transcript.changed.notified()=>{}
                _ = tokio::time::sleep(Duration::from_millis(if first_tool_at.is_some(){35}else{250})) => {}
            }
        }
    }
}

impl Drop for ClaudeSession {
    fn drop(&mut self) {
        self.mcp_task.abort();
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut proc_child) = guard.take()
        {
            std::thread::spawn(move || {
                terminate_process_group(&mut proc_child, Duration::from_secs(3));
            });
        }
    }
}

async fn run_mcp_socket_server(listener: UnixListener, tx: mpsc::Sender<PendingToolCall>) {
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            break;
        };
        let tx = tx.clone();
        tokio::spawn(async move {
            let (reader, mut writer) = stream.into_split();
            let mut buf_reader = BufReader::new(reader);
            let mut line = String::new();
            use tokio::io::AsyncReadExt;
            if (&mut buf_reader)
                .take(16 * 1024 * 1024)
                .read_line(&mut line)
                .await
                .unwrap_or(0)
                == 0
                || !line.ends_with('\n')
            {
                return;
            }
            let Ok(req) = serde_json::from_str::<McpCallbackRequest>(line.trim()) else {
                return;
            };
            let (resp_tx, resp_rx) = oneshot::channel();
            if tx
                .send(PendingToolCall {
                    call_id: req.tool_call_id,
                    name: req.name,
                    arguments: req.arguments,
                    responder: resp_tx,
                })
                .await
                .is_err()
            {
                return;
            }
            let response = match resp_rx.await {
                Ok(res) => res,
                Err(_) => McpCallbackResponse {
                    content: json!([{"type": "text", "text": "tool execution canceled"}]),
                    is_error: true,
                    tools: None,
                },
            };
            if let Ok(mut encoded) = serde_json::to_string(&response) {
                encoded.push('\n');
                if let Err(err) = writer.write_all(encoded.as_bytes()).await {
                    warn!("failed to write mcp callback response: {err}");
                }
            }
        });
    }
}

fn build_claude_env(cfg: &ClaudeCodeConfig, extra: &[(String, String)]) -> Vec<(String, String)> {
    let blocked: HashSet<&str> = [
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_CHILD_SESSION",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_SESSION_ATTENDED",
        "CLAUDE_CODE_EXECPATH",
        "CLAUDE_CODE_SSE_PORT",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_PROMPT_CACHE_TTL",
        "CLAUDE_CODE_EXTRA_BODY",
        "CLAUDE_PID",
        "CLAUDE_EFFORT",
        "ANTHROPIC_BETAS",
        "TERM",
        "COLUMNS",
        "LINES",
    ]
    .into_iter()
    .collect();

    let extra_keys: HashSet<String> = extra.iter().map(|(k, _)| k.to_ascii_uppercase()).collect();
    let mut out = Vec::new();

    for (key, val) in std::env::vars() {
        if blocked.contains(key.as_str())
            || key.starts_with("CLAUDE_CODE_MESSAGING_")
            || extra_keys.contains(&key.to_ascii_uppercase())
        {
            continue;
        }
        if cfg.config_dir.is_some()
            && (key == "CLAUDE_CONFIG_DIR" || key == "CLAUDE_SECURESTORAGE_CONFIG_DIR")
        {
            continue;
        }
        out.push((key, val));
    }

    if let Some(ref dir) = cfg.config_dir {
        out.push((
            "CLAUDE_CONFIG_DIR".to_string(),
            dir.to_string_lossy().into_owned(),
        ));
    }
    if let Some(ref token) = cfg.oauth_token
        && !token.trim().is_empty()
    {
        out.push(("CLAUDE_CODE_OAUTH_TOKEN".to_string(), token.clone()));
    }
    out.push((
        "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS".to_string(),
        "1".to_string(),
    ));
    out.push(("CLAUDE_CODE_PROMPT_CACHE_TTL".to_string(), "1h".to_string()));
    out.push(("TERM".to_string(), "xterm-256color".to_string()));
    for (key, val) in extra {
        out.push((key.clone(), val.clone()));
    }
    out
}

fn resolve_claude_config_dir(cfg: &ClaudeCodeConfig) -> PathBuf {
    if let Some(ref dir) = cfg.config_dir {
        return dir.clone();
    }
    if let Ok(env_dir) = std::env::var("CLAUDE_CONFIG_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".claude")
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

// A wrapped marker may span two indented rows of the input editor.
fn compact_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn last_match_start(re: &Regex, text: &str) -> isize {
    re.find_iter(text)
        .last()
        .map(|matched| matched.start() as isize)
        .unwrap_or(-1)
}

fn clean_paste(text: String) -> String {
    let needs_clean = text
        .bytes()
        .any(|b| b == b'\r' || b == 0x7f || (b < 0x20 && b != b'\n' && b != b'\t'));
    if !needs_clean {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            '\n' | '\t' => out.push(ch),
            c if (c as u32) < 0x20 || c == '\x7f' => {}
            other => out.push(other),
        }
    }
    out
}

fn pasteable_text(text: String, busy: bool) -> String {
    let cleaned = clean_paste(text);
    let trimmed = cleaned.trim_start_matches([' ', '\t', '\n']);
    if let Some(first) = trimmed.chars().next()
        && matches!(first, '/' | '!' | '#' | '&')
    {
        if busy {
            return format!("{USER_MARK}{trimmed}");
        }
        return format!("\n{trimmed}");
    }
    cleaned
}

pub fn cleanup_stale_temp_dirs(max_age: Duration) {
    let tmp = std::env::temp_dir();
    let Ok(entries) = fs::read_dir(&tmp) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("potatocat-run-") && !name_str.starts_with(PROXY_CA_DIR_PREFIX) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        if let Ok(modified) = meta.modified()
            && now.duration_since(modified).unwrap_or_default() > max_age
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, claude_code::ClaudeCodeBackend};
    use crate::config::StoreConfig;
    use crate::protocol::{anthropic, responses};
    use crate::store::DiskResponseStore;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn paste_acknowledgement_uses_rendered_cells_across_reads() {
        let mut term = terminal();
        term.process(b"\x1b[?1049h[Image #2]\r\n[Pasted text #3 +4 lines]");
        let before = term.screen().contents();
        // Reuse '[' and 'e' from '[Pasted ...]' by skipping unchanged cells.
        term.process(b"\r\x1b[CImag\x1b[");
        term.process(b"7G #4");
        assert!(!PasteExpectation::Image.shown(&before, &term.screen().contents()));
        term.process(b"]\x1b[K");
        let after = term.screen().contents();
        assert!(after.contains("[Image #4]"));
        assert!(PasteExpectation::Image.shown(&before, &after));
        term.process(b"\r\nstatus update");
        assert!(!PasteExpectation::Image.shown(&after, &term.screen().contents()));
    }

    #[test]
    fn wrapped_paste_markers_survive_editor_line_breaks() {
        let before = compact_whitespace("❯ [Pasted\n  text #1 +8 lines]");
        assert!(
            PasteExpectation::from_text("long text")
                .unwrap()
                .shown("❯", &before)
        );
        let after = compact_whitespace("❯ [Pasted text #1 +8 lines][Image\n  #2]");
        assert!(PasteExpectation::Image.shown(&before, &after));
        assert!(
            !PasteExpectation::from_text("another paste")
                .unwrap()
                .shown(&before, &after)
        );
    }

    #[test]
    fn text_acknowledgement_requires_new_echo_or_paste_marker() {
        let exp = PasteExpectation::from_text("repeated text").unwrap();
        let old = "[Pasted text #1 +8 lines] repeated text";
        assert!(!exp.shown(old, &format!("{old} [Image #2]")));
        assert!(exp.shown(old, &format!("{old} repeated text")));
        assert!(exp.shown(old, "scrolling repeated text"));
        assert!(exp.shown("one repeated text", "two repeated text"));
        assert!(exp.shown(old, &format!("{old} [Pasted text #3 +8 lines]")));
    }

    #[test]
    fn pasteable_escapes_leading_command_chars() {
        assert_eq!(pasteable_text("/help".to_string(), false), "\n/help");
        assert_eq!(
            pasteable_text("!ls".to_string(), true),
            "[user message]\n!ls"
        );
        assert_eq!(
            pasteable_text("hello\x1b[201~world".to_string(), false),
            "hello[201~world"
        );
    }

    fn fake_config(tmp: &tempfile::TempDir) -> ClaudeCodeConfig {
        let cfg_dir = tmp.path().join("claude-cfg");
        fs::create_dir_all(cfg_dir.join("projects/fake")).unwrap();

        let script_path = tmp.path().join("fake-claude.py");
        let script = include_str!("../../../tests/fixtures/claude.py");
        fs::write(&script_path, script).unwrap();
        fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

        ClaudeCodeConfig {
            binary: script_path,
            config_dir: Some(cfg_dir),
            workdir: Some(tmp.path().to_path_buf()),
            max_concurrent: 1,
            ready_timeout_secs: 10,
            turn_timeout_secs: 5,
            enable_tap: false,
            auto_discover_models: false,
            ..Default::default()
        }
    }

    fn mock_store(tmp: &tempfile::TempDir) -> Arc<DiskResponseStore> {
        Arc::new(
            DiskResponseStore::new(&StoreConfig {
                state_dir: tmp.path().to_owned(),
                ..Default::default()
            })
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn cancelling_during_ready_releases_slot_for_a_new_session() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = ClaudeCodeBackend::init(fake_config(&tmp), tmp.path());
        let (req, _) = responses::parse_request_value(
            json!({"model":"claude-test", "input":"ping"}),
            "key".into(),
            None,
            &mock_store(&tmp),
        )
        .unwrap();
        let mut starting = backend.invoke(req);
        assert!(futures_util::poll!(&mut starting).is_pending());
        assert_eq!(backend.slots.available_permits(), 0);
        drop(starting);
        assert_eq!(backend.slots.available_permits(), 1);

        File::create(tmp.path().join("claude-cfg/probe-temp")).unwrap();
        let session = backend
            .spawn_ephemeral_session("claude-test")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(backend.slots.available_permits(), 0);
        let dir = session.run_dir.path().to_owned();
        let image = dir
            .join("claude")
            .join(&session.session_id)
            .join("images/1.png");
        assert!(image.is_file());
        drop(session);
        assert!(!image.exists());
        assert!(!dir.exists());
        assert_eq!(backend.slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn dropping_a_live_turn_releases_the_slot_without_reusing_the_pty() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = ClaudeCodeBackend::init(fake_config(&tmp), tmp.path());
        let (req, _) = responses::parse_request_value(
            json!({"model":"claude-test","input":"start"}),
            "key".into(),
            Some("session".into()),
            &mock_store(&tmp),
        )
        .unwrap();
        let events = backend.invoke(req).await.unwrap();
        assert!(
            backend
                .spawn_ephemeral_session("claude-test")
                .await
                .unwrap()
                .is_none()
        );
        drop(events);
        let _slot = tokio::time::timeout(Duration::from_secs(2), backend.slots.acquire())
            .await
            .unwrap()
            .unwrap();
        assert!(backend.idle.lock().await.is_empty());
    }

    #[tokio::test]
    async fn responses_chain_reuses_a_pty_until_the_initial_prompt_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = ClaudeCodeBackend::init(fake_config(&tmp), tmp.path());
        let store = mock_store(&tmp);
        let mut parent = None::<String>;
        for (instructions, expected_turn) in [("initial", 1), ("initial", 2), ("changed", 1)] {
            let input = if parent.is_none() {
                json!("original question")
            } else {
                json!([{"role":"developer","content":"workspace update"},
                       {"role":"user","content":"next question"}])
            };
            let (req, ctx) = responses::parse_request_value(
                json!({"model":"claude-test","previous_response_id":parent,"instructions":instructions,"input":input}),
                "caller".into(), None, &store
            ).unwrap();
            parent = Some(ctx.response_id.clone());
            let events = backend.invoke(req).await.unwrap();
            let res = responses::render_json(ctx, store.clone(), events)
                .await
                .unwrap();
            let body: Value =
                serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 8192).await.unwrap())
                    .unwrap();
            let text = body["output"][0]["content"][0]["text"].as_str().unwrap();
            assert!(
                text.starts_with(&format!("reply-{expected_turn}:")),
                "{text}"
            );
            if expected_turn == 2 {
                assert!(!text.contains("original question"));
                assert!(text.contains("workspace update") && text.contains("next question"));
            }
            if instructions == "changed" {
                assert!(text.contains("original question"));
            }
        }
    }

    #[tokio::test]
    async fn delayed_transcript_does_not_reissue_answered_mcp_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = fake_config(&tmp);
        let dir = cfg.config_dir.clone().unwrap();
        let message = json!({"id":"batch","model":"claude-test","content":[
            {"type":"tool_use","id":"a","name":"mcp__tools__read","input":{}},
            {"type":"tool_use","id":"b","name":"mcp__tools__read","input":{}}
        ]});
        fs::write(
            dir.join("tool-reply.json"),
            json!({"message":message,"delayed":true}).to_string(),
        )
        .unwrap();
        let backend = ClaudeCodeBackend::init(cfg, tmp.path());
        let store = mock_store(&tmp);
        let mut parent = None::<String>;
        let mut input = json!("start");
        // With no tap or transcript yet, each serial callback parks the PTY once.
        for expected in [Some("a"), Some("b"), None] {
            let (req, ctx) = responses::parse_request_value(
                json!({"model":"claude-test","input":input,"previous_response_id":parent,
                       "tools":[{"name":"read"}]}),
                "caller".into(),
                None,
                &store,
            )
            .unwrap();
            parent = Some(ctx.response_id.clone());
            let events = backend.invoke(req).await.unwrap();
            let res = responses::render_json(ctx, store.clone(), events)
                .await
                .unwrap();
            let body: Value =
                serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 8192).await.unwrap())
                    .unwrap();
            let output = body["output"].as_array().unwrap();
            assert_eq!(output.len(), 1, "{output:?}");
            if let Some(id) = expected {
                assert_eq!(output[0]["call_id"], id);
                input = json!([{"type":"function_call_output","call_id":id,"output":"ok"}]);
            } else {
                assert_eq!(output[0]["content"][0]["text"], "reply-1:start");
            }
        }
        assert_eq!(
            fs::read_to_string(dir.join("results"))
                .unwrap()
                .lines()
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn delayed_transcript_does_not_replay_tapped_message_on_resume() {
        check_message_delivery(true).await;
    }

    #[tokio::test]
    async fn delayed_tap_does_not_replay_transcript_message_on_resume() {
        check_message_delivery(false).await;
    }

    async fn check_message_delivery(tap_first: bool) {
        use crate::backend::claude_code::proxy::TapMessage;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = fake_config(&tmp);
        cfg.enable_tap = true;
        let call = json!({"type":"tool_use","id":"a","name":"mcp__tools__read","input":{}});
        let message = json!({"id":"msg_tool","model":"claude-test","content":[
            {"type":"thinking","thinking":"plan"},{"type":"text","text":"checking"},call
        ]});
        fs::write(
            cfg.config_dir.as_ref().unwrap().join("tool-reply.json"),
            json!({"message":message,"delayed":tap_first}).to_string(),
        )
        .unwrap();
        let backend = ClaudeCodeBackend::init(cfg, tmp.path());
        let (req, _) = responses::parse_request_value(
            json!({"model":"claude-test","input":"start","tools":[{"name":"read"}]}),
            "caller".into(),
            None,
            &mock_store(&tmp),
        )
        .unwrap();
        let (mut session, _) = backend.acquire_session(&req, &req.model).await.unwrap();
        let tap = backend
            .ensure_tap_proxy()
            .await
            .unwrap()
            .session_sender(&session.session_id);
        let send_tap = |stream_id| {
            tap.try_send(TapMessage::Open { stream_id }).unwrap();
            for event in [
                json!({"type":"message_start","message":{"id":message["id"],"model":req.model}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}),
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"checking"}}),
                json!({"type":"content_block_start","index":2,"content_block":call}),
                json!({"type":"content_block_stop","index":2}),
            ] {
                tap.try_send(TapMessage::Event { stream_id, event })
                    .unwrap();
            }
            tap.try_send(TapMessage::End { stream_id }).unwrap();
        };
        if tap_first {
            send_tap(1);
            send_tap(2); // The same message on a second SSE stream.
        }

        let (tx, mut rx) = mpsc::channel(32);
        let terminal = session
            .run_turn(req.messages, req.tools.clone(), tx)
            .await
            .unwrap();
        let mut text = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();
        let mut stops = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                CanonicalEvent::TextDelta { text: delta } => text.push_str(&delta),
                CanonicalEvent::ThinkingDelta { thinking: delta } => thinking.push_str(&delta),
                CanonicalEvent::ToolUseComplete { id, .. } => calls.push(id),
                CanonicalEvent::MessageEnd { stop_reason, .. } => stops.push(stop_reason),
                _ => {}
            }
        }
        if let Some(CanonicalEvent::MessageEnd { stop_reason, .. }) = terminal {
            stops.push(stop_reason);
        }
        assert_eq!(text, "checking");
        assert_eq!(thinking, "plan");
        assert_eq!(calls, ["a"]);
        assert_eq!(stops, [StopReason::ToolUse]);

        if !tap_first {
            send_tap(1);
        }
        let result = Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "a".into(),
                content: vec![],
                is_error: false,
            }],
        };
        session.delta = true;
        let (tx, mut rx) = mpsc::channel(32);
        let terminal = session.run_turn(vec![result], req.tools, tx).await.unwrap();
        assert!(
            matches!(rx.recv().await, Some(CanonicalEvent::MessageStart { id, .. }) if id != "msg_tool")
        );
        assert!(
            matches!(rx.recv().await, Some(CanonicalEvent::TextDelta { text }) if text == "reply-1:start")
        );
        assert!(matches!(
            terminal,
            Some(CanonicalEvent::MessageEnd {
                stop_reason: StopReason::EndTurn,
                ..
            })
        ));
        assert!(rx.recv().await.is_none());
        assert!(!session.has_any_pending_tools());
        assert!(session.emitted_tools.is_empty());
        assert!(!session.tap.as_ref().unwrap().has_started("msg_tool"));
    }

    #[tokio::test]
    async fn parked_session_is_scoped_and_delivers_serial_results_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = fake_config(&tmp);
        let config_dir = cfg.config_dir.clone().unwrap();
        let results = config_dir.join("results");
        let backend = ClaudeCodeBackend::init(cfg, tmp.path());
        let store = mock_store(&tmp);
        let tools = json!([{"name":"first"}, {"name":"second"}]);
        let (req, ctx) = responses::parse_request_value(
            json!({"model":"claude-test", "input":"start", "tools":tools}),
            "caller".into(),
            None,
            &store,
        )
        .unwrap();
        let events = backend.invoke(req).await.unwrap();
        let res = responses::render_json(ctx, store.clone(), events)
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 8192).await.unwrap())
                .unwrap();
        let calls = body["output"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        let (resume, ctx) = responses::parse_request_value(
            json!({
                "model":"claude-test","previous_response_id":body["id"], "tools":tools,
                "input":[
                    {"role":"developer","content":"new workspace settings"},
                    {"type":"function_call_output", "call_id":calls[0]["call_id"], "output":"one"},
                    {"type":"function_call_output", "call_id":calls[1]["call_id"], "output":[
                        {"type":"input_text","text":"before"},
                        {"type":"input_image","image_url":"data:image/png;base64,YWJj"},
                        {"type":"input_text","text":"after"}
                    ]},
                    {"role":"user","content":"check the screenshot too"},
                    {"role":"system","content":"new context"}
                ]
            }),
            "caller".into(),
            None,
            &store,
        )
        .unwrap();

        for (scope, model) in [("other", "claude-test"), ("caller", "claude-other")] {
            let mut other = resume.clone();
            other.model = model.into();
            other.caller_scope = scope.into();
            assert!(matches!(
                backend.invoke(other).await,
                Err(GatewayError::Busy(_))
            ));
        }
        // An independent request reusing the affinity must leave both calls parked.
        let mut side = resume.clone();
        side.messages.truncate(1);
        assert!(matches!(
            backend.invoke(side).await,
            Err(GatewayError::Busy(_))
        ));
        let events = backend.invoke(resume).await.unwrap();
        let res = responses::render_json(ctx, store, events).await.unwrap();
        let body: Value =
            serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 8192).await.unwrap())
                .unwrap();
        assert_eq!(body["output"].as_array().unwrap().len(), 1);
        assert_eq!(body["output"][0]["type"], "message");
        let transcripts = fs::read_dir(config_dir.join("projects/fake"))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(transcripts.len(), 1);
        let log = fs::read_to_string(transcripts[0].path()).unwrap();
        let queued: Vec<_> = log
            .lines()
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .filter(|v| v["operation"] == "enqueue")
            .collect();
        assert_eq!(queued.len(), 1);
        let text = queued[0]["content"].as_str().unwrap();
        assert!(text.contains("<system-reminder>\nnew workspace settings\n</system-reminder>"));
        assert!(text.contains("check the screenshot too"));
        assert!(text.contains("<system-reminder>\nnew context\n</system-reminder>"));
        assert!(!text.contains("start"));
        let replies: Vec<Value> = fs::read_to_string(results)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0]["content"], json!([{"type":"text","text":"one"}]));
        assert_eq!(
            replies[1]["content"],
            json!([
                {"type":"text","text":"before"},
                {"type":"image","mimeType":"image/png","data":"YWJj"},
                {"type":"text","text":"after"}
            ])
        );
    }

    #[tokio::test]
    async fn anthropic_tool_result_keeps_image_position_in_replayed_prompt() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = ClaudeCodeBackend::init(fake_config(&tmp), tmp.path());
        let req = anthropic::parse_request_value(json!({
            "model":"claude-test",
            "messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"abc","content":[
                {"type":"text","text":"before"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"YWJj"}},
                {"type":"text","text":"after"}
            ]}]}]
        }), "caller".into(), None).unwrap();
        let (sess, _) = backend.acquire_session(&req, &req.model).await.unwrap();
        let pieces = sess.build_prompt_pieces(req.messages).unwrap();
        assert_eq!(pieces.len(), 3);
        assert!(pieces[0].text.as_ref().unwrap().contains("before"));
        assert_eq!(
            fs::read(pieces[1].image_path.as_ref().unwrap()).unwrap(),
            b"abc"
        );
        assert_eq!(pieces[2].text.as_ref().unwrap().trim(), "after");
        assert!(matches!(
            sess.write_temp_image(2, "image/png", "not-base64"),
            Err(GatewayError::BadRequest(_))
        ));
    }

    #[tokio::test]
    async fn fake_claude_pty_session_two_turns() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = ClaudeCodeBackend::init(fake_config(&tmp), tmp.path());
        let mut sess = backend
            .spawn_ephemeral_session("claude-opus-4-6")
            .await
            .unwrap()
            .unwrap();

        let msgs1 = vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: "ping-one".to_string(),
            }],
        }];
        let (tx1, mut rx1) = mpsc::channel(32);
        sess.run_turn(msgs1.clone(), Vec::new(), tx1).await.unwrap();
        let mut text1 = String::new();
        while let Some(ev) = rx1.recv().await {
            if let CanonicalEvent::TextDelta { text } = ev {
                text1.push_str(&text);
            }
        }
        assert_eq!(text1, "reply-1:ping-one");

        let msgs2 = vec![
            msgs1[0].clone(),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text { text: text1 }],
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "ping-two".to_string(),
                }],
            },
        ];
        assert!(sess.matches_history(&msgs2));
        assert!(!sess.matches_history(&msgs1));
        for idx in [0, 1] {
            let mut edited = msgs2.clone();
            edited[idx].content = vec![ContentBlock::Text {
                text: "edited".into(),
            }];
            assert!(!sess.matches_history(&edited));
        }
        let (tx2, mut rx2) = mpsc::channel(32);
        sess.run_turn(msgs2, Vec::new(), tx2).await.unwrap();
        let mut text2 = String::new();
        while let Some(ev) = rx2.recv().await {
            if let CanonicalEvent::TextDelta { text } = ev {
                text2.push_str(&text);
            }
        }
        assert_eq!(text2, "reply-2:ping-two");
    }

    #[tokio::test]
    async fn evicted_native_session_resumes_only_for_verified_history() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = fake_config(&tmp);
        cfg.native_resume = true;
        let backend = ClaudeCodeBackend::init(cfg, tmp.path());
        let store = mock_store(&tmp);
        let mut parent = None::<String>;
        for (key, expected) in [
            ("main", "reply-1:one"),
            ("side", "reply-1:other"),
            ("main", "reply-2:two"),
        ] {
            let input = if key == "side" {
                "other"
            } else if parent.is_some() {
                "two"
            } else {
                "one"
            };
            let (req,ctx)=responses::parse_request_value(json!({
                "model":"claude-test","input":input,"previous_response_id":if key=="side"{None}else{parent.as_ref()}
            }),"caller".into(),Some(key.into()),&store).unwrap();
            if key == "main" {
                parent = Some(ctx.response_id.clone());
            }
            let events = backend.invoke(req).await.unwrap();
            let res = responses::render_json(ctx, store.clone(), events)
                .await
                .unwrap();
            let body: Value =
                serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 8192).await.unwrap())
                    .unwrap();
            assert_eq!(body["output"][0]["content"][0]["text"], expected);
        }
    }

    #[tokio::test]
    async fn native_resume_persists_across_restart_for_completed_parked_and_api_error_turns() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = fake_config(&tmp);
        cfg.native_resume = true;
        let cfg_dir = cfg.config_dir.clone().unwrap();
        let store = mock_store(&tmp);

        // 1. Completed turn persisted across restart, including caller isolation and non-matching probe.
        let backend = ClaudeCodeBackend::init(cfg.clone(), tmp.path());
        let (req1, ctx1) = responses::parse_request_value(
            json!({"model":"claude-test","instructions":"sys","input":"one"}),
            "caller".into(),
            Some("thread-a".into()),
            &store,
        )
        .unwrap();
        let r1_id = ctx1.response_id.clone();
        let res1 = responses::render_json(ctx1, store.clone(), backend.invoke(req1).await.unwrap())
            .await
            .unwrap();
        let b1: Value =
            serde_json::from_slice(&axum::body::to_bytes(res1.into_body(), 8192).await.unwrap())
                .unwrap();
        assert_eq!(b1["output"][0]["content"][0]["text"], "reply-1:one");
        drop(backend);

        assert!(tmp.path().join("claude-sessions.json").is_file());
        let restarted = ClaudeCodeBackend::init(cfg.clone(), tmp.path());

        // Different caller scope must never match the persisted checkpoint or delete it.
        let (other_req, other_ctx) = responses::parse_request_value(
            json!({"model":"claude-test","instructions":"sys","input":[
                {"role":"user","content":"one"},
                {"role":"assistant","content":"reply-1:one"},
                {"role":"user","content":"two"}
            ]}),
            "other-caller".into(),
            Some("thread-a".into()),
            &store,
        )
        .unwrap();
        let other_res = responses::render_json(
            other_ctx,
            store.clone(),
            restarted.invoke(other_req).await.unwrap(),
        )
        .await
        .unwrap();
        let other_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(other_res.into_body(), 8192)
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(
            other_body["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .starts_with("reply-1:")
        );

        // Original caller resumes after restart even without previous_response_id or matching affinity.
        let (req2, ctx2) = responses::parse_request_value(
            json!({"model":"claude-test","instructions":"sys","input":[
                {"role":"user","content":"one"},
                {"role":"assistant","content":"reply-1:one"},
                {"role":"user","content":"two"}
            ]}),
            "caller".into(),
            None,
            &store,
        )
        .unwrap();
        let res2 =
            responses::render_json(ctx2, store.clone(), restarted.invoke(req2).await.unwrap())
                .await
                .unwrap();
        let b2: Value =
            serde_json::from_slice(&axum::body::to_bytes(res2.into_body(), 8192).await.unwrap())
                .unwrap();
        assert_eq!(b2["output"][0]["content"][0]["text"], "reply-2:two");

        // 2. Post-delivery API error (e.g. 429) saves awaiting_reply checkpoint and resumes on exact retry.
        fs::write(
            cfg_dir.join("api-error-once.json"),
            json!({"status": 429, "message": "5-hour limit"}).to_string(),
        )
        .unwrap();
        let full_turn3 = json!({"model":"claude-test","instructions":"sys","input":[
            {"role":"user","content":"one"},
            {"role":"assistant","content":"reply-1:one"},
            {"role":"user","content":"two"},
            {"role":"assistant","content":"reply-2:two"},
            {"role":"user","content":"three"}
        ]});
        let (req3, ctx3) = responses::parse_request_value(
            full_turn3.clone(),
            "caller".into(),
            Some("thread-a".into()),
            &store,
        )
        .unwrap();
        let err3 =
            responses::render_json(ctx3, store.clone(), restarted.invoke(req3).await.unwrap())
                .await
                .unwrap_err();
        assert_eq!(err3.status_code(), http::StatusCode::TOO_MANY_REQUESTS);
        drop(restarted);

        let after_429 = ClaudeCodeBackend::init(cfg.clone(), tmp.path());
        let (retry3, ctx_retry3) = responses::parse_request_value(
            full_turn3,
            "caller".into(),
            Some("thread-a".into()),
            &store,
        )
        .unwrap();
        let res_retry3 = responses::render_json(
            ctx_retry3,
            store.clone(),
            after_429.invoke(retry3).await.unwrap(),
        )
        .await
        .unwrap();
        let b_retry3: Value = serde_json::from_slice(
            &axum::body::to_bytes(res_retry3.into_body(), 8192)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            b_retry3["output"][0]["content"][0]["text"],
            "reply-4:Continue."
        );
        drop(after_429);

        // 3. Parked tool call persists across restart and resumes with only the tool result.
        let tool_backend = ClaudeCodeBackend::init(cfg.clone(), tmp.path());
        let (t1, t1_ctx) = responses::parse_request_value(
            json!({"model":"claude-test","input":"run tool","tools":[{"name":"read"}]}),
            "caller".into(),
            Some("thread-tool".into()),
            &store,
        )
        .unwrap();
        let t1_id = t1_ctx.response_id.clone();
        let t1_res = responses::render_json(
            t1_ctx,
            store.clone(),
            tool_backend.invoke(t1).await.unwrap(),
        )
        .await
        .unwrap();
        let t1_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(t1_res.into_body(), 8192)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(t1_body["output"][0]["call_id"], "call_0");
        drop(tool_backend);

        let resumed_tool = ClaudeCodeBackend::init(cfg, tmp.path());
        let (t2, t2_ctx) = responses::parse_request_value(
            json!({
                "model":"claude-test",
                "previous_response_id": t1_id,
                "tools":[{"name":"read"}],
                "input":[{"type":"function_call_output","call_id":"call_0","output":"tool-ok"}]
            }),
            "caller".into(),
            Some("thread-tool".into()),
            &store,
        )
        .unwrap();
        let t2_res = responses::render_json(
            t2_ctx,
            store.clone(),
            resumed_tool.invoke(t2).await.unwrap(),
        )
        .await
        .unwrap();
        let t2_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(t2_res.into_body(), 8192)
                .await
                .unwrap(),
        )
        .unwrap();
        let t2_text = t2_body["output"][0]["content"][0]["text"].as_str().unwrap();
        assert!(t2_text.starts_with("reply-2:"), "{t2_text}");
        assert!(t2_text.contains("tool-ok"), "{t2_text}");
        assert!(!t2_text.contains("run tool"), "{t2_text}");
        let _ = r1_id;
    }

    #[test]
    fn history_hash_merges_consecutive_assistant_messages() {
        let user = Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: "ask".into() }],
        };
        let combined = vec![
            user.clone(),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Text { text: "hi".into() },
                    ContentBlock::ToolUse {
                        id: "c1".into(),
                        name: "read".into(),
                        input: json!({"a": 1}),
                    },
                ],
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "next".into(),
                }],
            },
        ];
        let split = vec![
            user,
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text { text: "hi".into() }],
            },
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "c1".into(),
                    name: "read".into(),
                    input: json!({"a": 1}),
                }],
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "next".into(),
                }],
            },
        ];
        assert_eq!(logical_len(&combined), logical_len(&split));
        assert_eq!(
            history_hash([0; 32], &combined),
            history_hash([0; 32], &split)
        );
    }
}
