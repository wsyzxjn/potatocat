mod accounts;
pub use accounts::configured;
pub mod catalog;
pub mod mcp_helper;
pub mod proxy;
pub mod pty;
pub mod session;
pub mod tap;
pub mod transcript;
pub mod usage;
pub mod warmup;

use crate::metrics;
use futures_util::StreamExt;
use session::{ResumePoint, settings};
use std::collections::{HashMap, VecDeque};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::{Mutex, OnceCell, Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{info, warn};

use crate::backend::claude_code::catalog::ModelCatalog;
use crate::backend::claude_code::proxy::TapProxy;
use crate::backend::claude_code::session::{
    ClaudeSession, cleanup_stale_temp_dirs, hash_system_prompts,
};
use crate::backend::claude_code::usage::UsageTracker;
use crate::backend::{Backend, EventStream, ModelInfo, UsageSnapshot};
use crate::config::ClaudeCodeConfig;
use crate::error::GatewayError;
use crate::ir::{CanonicalEvent, CanonicalRequest, ContentBlock, Role};

fn save_json(path: &Path, value: &impl serde::Serialize) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(&mut temp);
        serde_json::to_writer(&mut writer, value)?;
        writer.flush()?;
    }
    temp.persist(path)?;
    Ok(())
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct SessionKey {
    caller_scope: String,
    model: String,
    affinity: String,
}

pub struct ClaudeCodeBackend {
    cfg: ClaudeCodeConfig,
    idle: Arc<Mutex<HashMap<SessionKey, ClaudeSession>>>,
    slots: Arc<Semaphore>,
    retired: Arc<Mutex<VecDeque<(SessionKey, ResumePoint)>>>,
    tap_proxy: OnceCell<Option<Arc<TapProxy>>>,
    catalog: Arc<ModelCatalog>,
    usage: Arc<UsageTracker>,
}

impl ClaudeCodeBackend {
    pub fn new(cfg: ClaudeCodeConfig, state_dir: &Path) -> Arc<Self> {
        cleanup_stale_temp_dirs(Duration::from_secs(3600));
        let slots = Arc::new(Semaphore::new(cfg.max_concurrent));
        Self::start(cfg, state_dir, slots)
    }

    fn start(cfg: ClaudeCodeConfig, state_dir: &Path, slots: Arc<Semaphore>) -> Arc<Self> {
        let backend = Self::with_slots(cfg, state_dir, slots);
        let reaper_ref = backend.clone();
        tokio::spawn(async move {
            reaper_ref.reap_loop().await;
        });
        warmup::spawn_warmup_loop(backend.clone(), state_dir.to_path_buf());
        backend
    }

    #[cfg(test)]
    fn init(cfg: ClaudeCodeConfig, state_dir: &Path) -> Arc<Self> {
        let slots = Arc::new(Semaphore::new(cfg.max_concurrent));
        Self::with_slots(cfg, state_dir, slots)
    }

    fn with_slots(cfg: ClaudeCodeConfig, state_dir: &Path, slots: Arc<Semaphore>) -> Arc<Self> {
        Arc::new(Self {
            slots,
            retired: Default::default(),
            idle: Arc::new(Mutex::new(HashMap::new())),
            tap_proxy: OnceCell::new(),
            catalog: ModelCatalog::new(&cfg, state_dir),
            usage: UsageTracker::new(state_dir),
            cfg,
        })
    }

    async fn spawn_ephemeral_session(
        &self,
        model: &str,
    ) -> Result<Option<ClaudeSession>, GatewayError> {
        if self.low_memory() {
            return Ok(None);
        }
        let Ok(slot) = self.slots.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let tap_proxy = self.ensure_tap_proxy().await;
        ClaudeSession::spawn(&self.cfg, model, None, None, tap_proxy.as_deref(), slot)
            .await
            .map(Some)
    }

    async fn ensure_tap_proxy(&self) -> Option<Arc<TapProxy>> {
        if !self.cfg.enable_tap {
            return None;
        }
        self.tap_proxy
            .get_or_init(|| async {
                match TapProxy::start(self.usage.clone()).await {
                    Ok(proxy) => Some(proxy),
                    Err(err) => {
                        warn!(
                            "failed to start loopback tap proxy; falling back to transcript: {err}"
                        );
                        None
                    }
                }
            })
            .await
            .clone()
    }

    async fn reap_loop(&self) {
        let idle_ttl = Duration::from_secs(self.cfg.idle_ttl_secs);
        let park_timeout = Duration::from_secs(self.cfg.park_timeout_secs);
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            let mut idle = self.idle.lock().await;
            let now = Instant::now();
            let mut retired = self.retired.lock().await;
            idle.retain(|key, sess| {
                let expired = match sess.parked_since {
                    Some(ts) => now.duration_since(ts) > park_timeout,
                    None => now.duration_since(sess.last_used) > idle_ttl,
                };
                let keep = sess.is_alive()
                    && !expired
                    && !sess.over_rss_limit(self.cfg.max_session_rss_mb);
                if !keep {
                    if !sess.is_alive() {
                        metrics::REAPED_EXIT.inc();
                    } else if expired {
                        metrics::REAPED_EXPIRED.inc();
                    } else {
                        metrics::REAPED_RSS.inc();
                    }
                    if self.cfg.native_resume && !sess.has_any_pending_tools() {
                        remember(&mut retired, key.clone(), sess);
                    }
                    info!(session_id = %sess.session_id, "reaped claude session");
                }
                keep
            });
        }
    }

    fn resolve_model(&self, requested: &str) -> String {
        let stripped = requested
            .strip_prefix("claude/")
            .or_else(|| requested.strip_prefix("anthropic/"))
            .unwrap_or(requested);
        self.cfg
            .model_aliases
            .get(stripped)
            .or_else(|| self.cfg.model_aliases.get(requested))
            .cloned()
            .unwrap_or_else(|| stripped.to_string())
    }

    async fn acquire_session(
        &self,
        req: &CanonicalRequest,
        resolved_model: &str,
    ) -> Result<(ClaudeSession, SessionKey), GatewayError> {
        let mut key = SessionKey {
            caller_scope: req.caller_scope.clone(),
            model: resolved_model.to_owned(),
            affinity: req.session_key.clone().unwrap_or_default(),
        };
        let incoming = tool_ids(req);
        // A parked turn is owned by its pending calls. A side request with the
        // same affinity must not consume it, even if it includes older results.
        let candidate = {
            let mut idle = self.idle.lock().await;
            if incoming.is_empty() {
                idle.remove(&key)
            } else {
                let owner = idle
                    .iter()
                    .find(|(owner, sess)| {
                        owner.caller_scope == key.caller_scope
                            && owner.model == key.model
                            && incoming.iter().any(|id| sess.has_pending_tool(id))
                    })
                    .map(|(owner, _)| owner.clone());
                owner.and_then(|owner| idle.remove(&owner))
            }
        };
        if let Some(session) = candidate {
            let resuming = session.has_any_pending_tools();
            let rejection = if !session.is_alive() {
                "process exited"
            } else if session.settings != settings(req) {
                "generation settings changed"
            } else if session.system_hash != hash_system_prompts(&req.system) {
                "initial instructions changed"
            } else if !resuming && session.tools != req.tools {
                "tool definitions changed"
            } else if !session.matches_history(&req.messages) {
                "conversation prefix changed"
            } else {
                if req.session_key.is_none() {
                    key.affinity = session.session_id.clone();
                }
                metrics::PTY_REUSES.inc();
                return Ok((session, key));
            };
            if resuming {
                warn!(
                    reason = rejection,
                    messages = req.messages.len(),
                    "replaying history instead of resuming a pending tool call"
                );
            }
        }

        let resume = if self.cfg.native_resume {
            let mut retired = self.retired.lock().await;
            retired
                .iter()
                .rposition(|(k, _)| k == &key)
                .and_then(|pos| retired.remove(pos))
                .map(|(_, point)| point)
        } else {
            None
        };
        let resume = resume.filter(|p| p.matches(req));
        // A slot follows the PTY, including startup, parked calls and cancellation.
        let slot = {
            let mut idle = self.idle.lock().await;
            loop {
                let low = self.low_memory();
                if !low && let Ok(slot) = self.slots.clone().try_acquire_owned() {
                    break slot;
                }
                let oldest = idle
                    .iter()
                    .filter(|(_, sess)| !sess.has_any_pending_tools())
                    .min_by_key(|(_, sess)| sess.last_used)
                    .map(|(key, _)| key.clone());
                let Some(oldest) = oldest else {
                    if low {
                        return Err(GatewayError::Busy("low system memory".into()));
                    }
                    return Err(GatewayError::Busy(format!(
                        "all {} Claude Code slots are busy",
                        self.cfg.max_concurrent
                    )));
                };
                if let Some(sess) = idle.remove(&oldest) {
                    metrics::EVICTIONS.inc();
                    if self.cfg.native_resume {
                        remember(&mut *self.retired.lock().await, oldest, &sess);
                    }
                }
                if low {
                    return Err(GatewayError::Busy(
                        "low system memory, releasing an idle PTY".into(),
                    ));
                }
            }
        };
        let tap_proxy = self.ensure_tap_proxy().await;
        let start = |slot, point| {
            ClaudeSession::spawn(
                &self.cfg,
                resolved_model,
                Some(req),
                point,
                tap_proxy.as_deref(),
                slot,
            )
        };
        let session = match start(slot, resume.as_ref()).await {
            Ok(session) => session,
            Err(e) if resume.is_some() => {
                warn!("native resume failed, replaying history: {e}");
                let slot = self
                    .slots
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| GatewayError::Busy("no free slot for replay".into()))?;
                start(slot, None).await?
            }
            Err(e) => return Err(e),
        };
        if req.session_key.is_none() {
            key.affinity = session.session_id.clone();
        }
        Ok((session, key))
    }
}

#[async_trait]
impl Backend for ClaudeCodeBackend {
    fn name(&self) -> &'static str {
        "claude-code"
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.catalog.list()
    }

    fn usage(&self) -> Option<UsageSnapshot> {
        Some(self.usage.snapshot())
    }

    fn supports_model(&self, model: &str) -> bool {
        let lower = model.to_ascii_lowercase();
        let bare = lower
            .strip_prefix("claude/")
            .or_else(|| lower.strip_prefix("anthropic/"))
            .unwrap_or(&lower);
        bare.starts_with("claude")
            || self
                .cfg
                .models
                .iter()
                .any(|item| item.eq_ignore_ascii_case(bare))
            || self.cfg.model_aliases.contains_key(model)
            || self.cfg.model_aliases.contains_key(bare)
    }

    async fn invoke(&self, mut req: CanonicalRequest) -> Result<EventStream, GatewayError> {
        let started = Instant::now();
        // Thinking is never pasted into the PTY. Clients can omit it from a
        // full resend even when the stored Responses chain contains it.
        req.messages.retain_mut(|message| {
            if message.role == Role::Assistant {
                message
                    .content
                    .retain(|block| !matches!(block, ContentBlock::Thinking { .. }));
                return !message.content.is_empty();
            }
            true
        });
        let resolved_model = self.resolve_model(&req.model);
        let (session, conv_key) = self.acquire_session(&req, &resolved_model).await?;
        Ok(self.run(session, conv_key, &mut req, started))
    }

    async fn try_delta(
        &self,
        parent: &str,
        req: &mut CanonicalRequest,
    ) -> Result<Option<EventStream>, GatewayError> {
        if req.messages.is_empty() || req.messages.iter().any(|m| m.role == Role::Assistant) {
            return Ok(None);
        }
        let started = Instant::now();
        let model = self.resolve_model(&req.model);
        let mut idle = self.idle.lock().await;
        let Some((key, sess)) = idle.iter().find(|(key, s)| {
            key.caller_scope == req.caller_scope
                && key.model == model
                && s.last_response.as_deref() == Some(parent)
        }) else {
            return Ok(None);
        };
        if !sess.is_alive()
            || sess.settings != settings(req)
            || (!sess.has_any_pending_tools()
                && (Some(&key.affinity) != req.session_key.as_ref()
                    || (!req.reuse_tools && sess.tools != req.tools)))
        {
            return Ok(None);
        }
        let results = tool_ids(req);
        if sess.has_any_pending_tools() && !results.iter().any(|id| sess.has_pending_tool(id)) {
            return Ok(None);
        }
        if req.reuse_tools {
            req.tools = sess.tools.clone();
        }
        let mut key = key.clone();
        let mut session = idle.remove(&key).unwrap();
        drop(idle);
        if let Some(affinity) = &req.session_key {
            key.affinity = affinity.clone();
        }
        session.delta = true;
        metrics::PTY_REUSES.inc();
        Ok(Some(self.run(session, key, req, started)))
    }

    async fn status(&self) -> serde_json::Value {
        let idle = self.idle.lock().await;
        let parked = idle.values().filter(|s| s.has_any_pending_tools()).count();
        let free = self.slots.available_permits();
        let configured = self.can_launch();
        let low = self.low_memory();
        let available = idle.len() - parked;
        serde_json::json!({"provider":self.name(),"ready":configured && (available>0 || (free>0 && !low)),
            "configured":configured,"idle":available,"parked":parked,"free_slots":free,
            "active":self.cfg.max_concurrent.saturating_sub(free+idle.len()), "memory_pressure":low})
    }
}

fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

fn remember(
    retired: &mut VecDeque<(SessionKey, ResumePoint)>,
    key: SessionKey,
    sess: &ClaudeSession,
) {
    if retired.len() >= 64 {
        retired.pop_front();
    }
    retired.push_back((key, sess.resume_point()));
}

fn tool_ids(req: &CanonicalRequest) -> Vec<&str> {
    req.messages
        .iter()
        .rev()
        .take_while(|m| m.role != Role::Assistant)
        .flat_map(|m| &m.content)
        .filter_map(|b| {
            if let ContentBlock::ToolResult { tool_use_id, .. } = b {
                Some(tool_use_id.as_str())
            } else {
                None
            }
        })
        .collect()
}

impl ClaudeCodeBackend {
    fn can_launch(&self) -> bool {
        let binary = &self.cfg.binary;
        let executable = if binary.components().count() > 1 {
            executable(binary)
        } else {
            std::env::var_os("PATH")
                .is_some_and(|p| std::env::split_paths(&p).any(|d| executable(&d.join(binary))))
        };
        executable && self.cfg.config_dir.as_ref().is_none_or(|p| p.is_dir())
    }

    fn low_memory(&self) -> bool {
        self.cfg.min_available_mb > 0
            && metrics::available_mb().is_some_and(|mb| mb < self.cfg.min_available_mb)
    }

    fn run(
        &self,
        mut session: ClaudeSession,
        mut conv_key: SessionKey,
        req: &mut CanonicalRequest,
        started: Instant,
    ) -> EventStream {
        session.last_response = req.response_id.take();
        let retired = self.cfg.native_resume.then(|| self.retired.clone());
        let idle = self.idle.clone();
        let max_rss_mb = self.cfg.max_session_rss_mb;
        let (tx, rx) = mpsc::channel::<CanonicalEvent>(64);
        let messages = std::mem::take(&mut req.messages);
        let tools = std::mem::take(&mut req.tools);

        tokio::spawn(async move {
            let run_result = tokio::select! {
                biased;
                _ = tx.closed() => {
                    session.interrupt_turn();
                    return;
                }
                result = session.run_turn(messages, tools, tx.clone()) => result,
            };
            if let Err(err) = run_result {
                warn!(session_id = %session.session_id, "claude turn failed: {err}");
                let _ = tx
                    .send(CanonicalEvent::Error {
                        status: err.status_code().as_u16(),
                        message: err.to_string(),
                    })
                    .await;
                return;
            }
            if !tx.is_closed() && session.is_alive() && !session.failed {
                if session.over_rss_limit(max_rss_mb) {
                    metrics::REAPED_RSS.inc();
                    if let Some(retired) = retired {
                        remember(&mut *retired.lock().await, conv_key, &session);
                    }
                    return;
                }
                if session.has_any_pending_tools() {
                    conv_key.affinity = session.session_id.clone();
                }
                idle.lock().await.insert(conv_key, session);
            }
        });

        let mut first = true;
        Box::pin(ReceiverStream::new(rx).inspect(move |ev| {
            if first
                && matches!(
                    ev,
                    CanonicalEvent::TextDelta { .. }
                        | CanonicalEvent::ThinkingDelta { .. }
                        | CanonicalEvent::ToolUseStart { .. }
                        | CanonicalEvent::ToolUseComplete { .. }
                )
            {
                first = false;
                metrics::FIRST_DELTAS.inc();
                metrics::FIRST_DELTA_US.elapsed(started);
            }
        }))
    }
}
