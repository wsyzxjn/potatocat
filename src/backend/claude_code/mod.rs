pub mod catalog;
pub mod mcp_helper;
pub mod proxy;
pub mod pty;
pub mod session;
pub mod tap;
pub mod transcript;
pub mod usage;
pub mod warmup;

use std::collections::HashMap;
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
    tap_proxy: OnceCell<Option<Arc<TapProxy>>>,
    catalog: Arc<ModelCatalog>,
    usage: Arc<UsageTracker>,
}

impl ClaudeCodeBackend {
    pub fn new(cfg: ClaudeCodeConfig, state_dir: &Path) -> Arc<Self> {
        cleanup_stale_temp_dirs(Duration::from_secs(3600));
        let backend = Self::init(cfg, state_dir);
        let reaper_ref = backend.clone();
        tokio::spawn(async move {
            reaper_ref.reap_loop().await;
        });
        warmup::spawn_warmup_loop(backend.clone(), state_dir.to_path_buf());
        backend
    }

    fn init(cfg: ClaudeCodeConfig, state_dir: &Path) -> Arc<Self> {
        Arc::new(Self {
            slots: Arc::new(Semaphore::new(cfg.max_concurrent)),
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
        let Ok(slot) = self.slots.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let tap_proxy = self.ensure_tap_proxy().await;
        ClaudeSession::spawn(&self.cfg, model, None, &[], &[], tap_proxy.as_deref(), slot)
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
            idle.retain(|_, sess| {
                let expired = match sess.parked_since {
                    Some(ts) => now.duration_since(ts) > park_timeout,
                    None => now.duration_since(sess.last_used) > idle_ttl,
                };
                let keep = sess.is_alive()
                    && !expired
                    && !sess.over_rss_limit(self.cfg.max_session_rss_mb);
                if !keep {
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
        let incoming: Vec<_> = req
            .messages
            .iter()
            .rev()
            .take_while(|m| m.role != Role::Assistant)
            .flat_map(|msg| &msg.content)
            .filter_map(|block| match block {
                ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
                _ => None,
            })
            .collect();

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
            } else if session.effort != req.effort {
                "effort changed"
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

        // A slot follows the PTY, including startup, parked calls and cancellation.
        let slot = {
            let mut idle = self.idle.lock().await;
            loop {
                if let Ok(slot) = self.slots.clone().try_acquire_owned() {
                    break slot;
                }
                let oldest = idle
                    .iter()
                    .filter(|(_, sess)| !sess.has_any_pending_tools())
                    .min_by_key(|(_, sess)| sess.last_used)
                    .map(|(key, _)| key.clone());
                let Some(oldest) = oldest else {
                    return Err(GatewayError::Busy(format!(
                        "all {} Claude Code slots are busy",
                        self.cfg.max_concurrent
                    )));
                };
                idle.remove(&oldest);
            }
        };
        let tap_proxy = self.ensure_tap_proxy().await;
        let session = ClaudeSession::spawn(
            &self.cfg,
            resolved_model,
            req.effort.as_deref(),
            &req.system,
            &req.tools,
            tap_proxy.as_deref(),
            slot,
        )
        .await?;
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
        let (mut session, mut conv_key) = self.acquire_session(&req, &resolved_model).await?;
        let idle = self.idle.clone();
        let max_rss_mb = self.cfg.max_session_rss_mb;
        let (tx, rx) = mpsc::channel::<CanonicalEvent>(64);
        let messages = req.messages;
        let tools = req.tools;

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
            if !tx.is_closed() && session.is_alive() && !session.over_rss_limit(max_rss_mb) {
                if session.has_any_pending_tools() {
                    conv_key.affinity = session.session_id.clone();
                }
                idle.lock().await.insert(conv_key, session);
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}
