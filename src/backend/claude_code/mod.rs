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
use serde::{Deserialize, Serialize};
use session::{LiveSessionGuard, ResumePoint, has_transcript, settings};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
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

const RESUME_CACHE_FILENAME: &str = "claude-sessions.json";
const RESUME_SCHEMA_VERSION: u32 = 1;
const MAX_RESUME_ENTRIES: usize = 64;
const MAX_RESUME_FILE_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
struct SessionKey {
    caller_scope: String,
    model: String,
    affinity: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedResume {
    #[serde(flatten)]
    key: SessionKey,
    #[serde(flatten)]
    point: ResumePoint,
}

#[derive(Debug, Serialize, Deserialize)]
struct ResumeFile {
    version: u32,
    sessions: Vec<PersistedResume>,
}

struct ResumeStore {
    path: PathBuf,
    entries: Mutex<VecDeque<(SessionKey, ResumePoint)>>,
    write_lock: Mutex<()>,
}

impl ResumeStore {
    fn load(path: PathBuf) -> Self {
        let mut entries = VecDeque::new();
        if let Ok(file) = File::open(&path) {
            let mut reader = BufReader::new(file.take(MAX_RESUME_FILE_BYTES));
            match serde_json::from_reader::<_, ResumeFile>(&mut reader) {
                Ok(parsed) if parsed.version == RESUME_SCHEMA_VERSION => {
                    for item in parsed.sessions {
                        entries.retain(|(_, existing): &(SessionKey, ResumePoint)| {
                            existing.id != item.point.id
                        });
                        if entries.len() >= MAX_RESUME_ENTRIES {
                            entries.pop_front();
                        }
                        entries.push_back((item.key, item.point));
                    }
                }
                Ok(parsed) => {
                    warn!(
                        version = parsed.version,
                        path = %path.display(),
                        "ignoring native resume index with unsupported schema version"
                    );
                }
                Err(err) => {
                    warn!(
                        path = %path.display(),
                        "ignoring unreadable native resume index: {err}"
                    );
                }
            }
        }
        Self {
            path,
            entries: Mutex::new(entries),
            write_lock: Mutex::new(()),
        }
    }

    async fn save(&self, key: SessionKey, point: ResumePoint) {
        {
            let mut entries = self.entries.lock().await;
            entries.retain(|(_, existing)| existing.id != point.id);
            if entries.len() >= MAX_RESUME_ENTRIES {
                entries.pop_front();
            }
            entries.push_back((key, point));
        }
        self.persist().await;
    }

    async fn remove_id(&self, id: &str) {
        let changed = {
            let mut entries = self.entries.lock().await;
            let before = entries.len();
            entries.retain(|(_, existing)| existing.id != id);
            entries.len() != before
        };
        if changed {
            self.persist().await;
        }
    }

    async fn persist(&self) {
        let _write_guard = self.write_lock.lock().await;
        let snapshot = {
            let entries = self.entries.lock().await;
            ResumeFile {
                version: RESUME_SCHEMA_VERSION,
                sessions: entries
                    .iter()
                    .map(|(key, point)| PersistedResume {
                        key: key.clone(),
                        point: point.clone(),
                    })
                    .collect(),
            }
        };
        let path = self.path.clone();
        let result = tokio::task::spawn_blocking(move || save_json(&path, &snapshot))
            .await
            .unwrap_or_else(|err| Err(std::io::Error::other(err)));
        if let Err(err) = result {
            warn!("failed to persist native resume index: {err}");
        }
    }

    async fn ranked_candidates(
        &self,
        key: &SessionKey,
        req: &CanonicalRequest,
        live: &Arc<std::sync::Mutex<HashSet<String>>>,
    ) -> Vec<ResumePoint> {
        let live_snapshot: HashSet<String> =
            live.lock().map(|guard| guard.clone()).unwrap_or_default();
        let entries = self.entries.lock().await;
        let mut matches: Vec<(bool, usize, usize, ResumePoint)> = entries
            .iter()
            .enumerate()
            .filter(|(_, (entry_key, point))| {
                entry_key.caller_scope == key.caller_scope
                    && entry_key.model == key.model
                    && !live_snapshot.contains(&point.id)
                    && point.matches(req)
            })
            .map(|(idx, (entry_key, point))| {
                (
                    entry_key.affinity == key.affinity,
                    point.count,
                    idx,
                    point.clone(),
                )
            })
            .collect();
        matches.sort_by_key(|a| std::cmp::Reverse((a.0, a.1, a.2)));
        matches.into_iter().map(|(_, _, _, point)| point).collect()
    }

    async fn acquire_match(
        &self,
        key: &SessionKey,
        req: &CanonicalRequest,
        cfg: &ClaudeCodeConfig,
        live: &Arc<std::sync::Mutex<HashSet<String>>>,
    ) -> Option<(ResumePoint, LiveSessionGuard)> {
        let candidates = self.ranked_candidates(key, req, live).await;
        for point in candidates {
            if !has_transcript(cfg, &point.id) {
                continue;
            }
            if let Some(guard) = LiveSessionGuard::try_acquire(live, point.id.clone()) {
                return Some((point, guard));
            }
        }
        None
    }

    async fn has_match(
        &self,
        key: &SessionKey,
        req: &CanonicalRequest,
        cfg: &ClaudeCodeConfig,
        live: &Arc<std::sync::Mutex<HashSet<String>>>,
    ) -> bool {
        let candidates = self.ranked_candidates(key, req, live).await;
        candidates
            .iter()
            .any(|point| has_transcript(cfg, &point.id))
    }
}

pub struct ClaudeCodeBackend {
    cfg: ClaudeCodeConfig,
    idle: Arc<Mutex<HashMap<SessionKey, ClaudeSession>>>,
    slots: Arc<Semaphore>,
    retired: Arc<ResumeStore>,
    live_ids: Arc<std::sync::Mutex<HashSet<String>>>,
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
        let resume_path = state_dir.join(RESUME_CACHE_FILENAME);
        let retired = if cfg.native_resume {
            ResumeStore::load(resume_path)
        } else {
            ResumeStore {
                path: resume_path,
                entries: Mutex::new(VecDeque::new()),
                write_lock: Mutex::new(()),
            }
        };
        Arc::new(Self {
            slots,
            retired: Arc::new(retired),
            live_ids: Arc::new(std::sync::Mutex::new(HashSet::new())),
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
            idle.retain(|_, sess| {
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
                if idle.remove(&oldest).is_some() {
                    metrics::EVICTIONS.inc();
                }
                if low {
                    return Err(GatewayError::Busy(
                        "low system memory, releasing an idle PTY".into(),
                    ));
                }
            }
        };
        let resumed = if self.cfg.native_resume {
            self.retired
                .acquire_match(&key, req, &self.cfg, &self.live_ids)
                .await
        } else {
            None
        };
        let (resume, mut resume_guard) = match resumed {
            Some((point, guard)) => (Some(point), Some(guard)),
            None => (None, None),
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
        let mut session = match start(slot, resume.as_ref()).await {
            Ok(session) => session,
            Err(e) if resume.is_some() => {
                let dead_id = resume.as_ref().unwrap().id.clone();
                resume_guard.take();
                self.retired.remove_id(&dead_id).await;
                warn!(session_id = %dead_id, "native resume failed, replaying history: {e}");
                let slot = self
                    .slots
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| GatewayError::Busy("no free slot for replay".into()))?;
                start(slot, None).await?
            }
            Err(e) => return Err(e),
        };
        let guard = resume_guard.unwrap_or_else(|| {
            LiveSessionGuard::acquire(&self.live_ids, session.session_id.clone())
        });
        session.set_live_guard(guard);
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
    pub(super) async fn has_resume_match(&self, req: &CanonicalRequest, model: &str) -> bool {
        if !self.cfg.native_resume {
            return false;
        }
        let key = SessionKey {
            caller_scope: req.caller_scope.clone(),
            model: model.to_owned(),
            affinity: req.session_key.clone().unwrap_or_default(),
        };
        self.retired
            .has_match(&key, req, &self.cfg, &self.live_ids)
            .await
    }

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
            let terminal = match run_result {
                Ok(ev) => ev,
                Err(err) => {
                    warn!(session_id = %session.session_id, "claude turn failed: {err}");
                    drop(session);
                    let _ = tx
                        .send(CanonicalEvent::Error {
                            status: err.status_code().as_u16(),
                            message: err.to_string(),
                        })
                        .await;
                    return;
                }
            };
            // Persist the checkpoint and release/park the session before sending
            // the terminal event so immediate follow-up turns or retries never race.
            if session.can_resume_after_failure() {
                if let Some(retired) = retired {
                    retired.save(conv_key, session.resume_point()).await;
                }
                drop(session);
            } else if !tx.is_closed() && session.is_alive() && !session.failed {
                if let Some(retired) = retired {
                    retired.save(conv_key.clone(), session.resume_point()).await;
                }
                if session.over_rss_limit(max_rss_mb) {
                    metrics::REAPED_RSS.inc();
                    drop(session);
                } else {
                    if session.has_any_pending_tools() {
                        conv_key.affinity = session.session_id.clone();
                    }
                    idle.lock().await.insert(conv_key, session);
                }
            } else {
                drop(session);
            }
            if let Some(ev) = terminal {
                let _ = tx.send(ev).await;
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
