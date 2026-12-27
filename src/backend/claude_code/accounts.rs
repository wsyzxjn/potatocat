use super::*;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Accounts {
    entries: Vec<(String, Arc<ClaudeCodeBackend>)>,
    next: AtomicUsize,
}

pub fn configured(mut cfg: ClaudeCodeConfig, root: &Path) -> Arc<dyn Backend> {
    if cfg.accounts.is_empty() {
        return ClaudeCodeBackend::new(cfg, root);
    }
    cleanup_stale_temp_dirs(Duration::from_secs(3600));
    let slots = Arc::new(Semaphore::new(cfg.max_concurrent));
    let entries = std::mem::take(&mut cfg.accounts)
        .into_iter()
        .map(|account| {
            let mut local = cfg.clone();
            local.config_dir = Some(account.config_dir);
            local.oauth_token = account.oauth_token;
            let path = root.join("accounts").join(&account.name);
            (
                account.name,
                ClaudeCodeBackend::start(local, &path, slots.clone()),
            )
        })
        .collect();
    Arc::new(Accounts {
        entries,
        next: AtomicUsize::new(0),
    })
}

fn utilization(snapshot: &UsageSnapshot, model: &str) -> u32 {
    snapshot
        .windows
        .iter()
        .filter(|w| {
            matches!(w.kind.as_str(), "five_hour" | "seven_day")
                || w.model
                    .as_ref()
                    .is_some_and(|family| model.contains(family))
        })
        .map(|w| (w.used_percent * 100.0) as u32)
        .max()
        .unwrap_or(0)
}

#[async_trait]
impl Backend for Accounts {
    fn name(&self) -> &'static str {
        "claude-code"
    }
    fn models(&self) -> Vec<ModelInfo> {
        let mut seen = std::collections::HashSet::new();
        self.entries
            .iter()
            .flat_map(|(_, b)| b.models())
            .filter(|m| seen.insert(m.id.clone()))
            .collect()
    }
    fn supports_model(&self, model: &str) -> bool {
        self.entries.iter().any(|(_, b)| b.supports_model(model))
    }
    fn all_usage(&self) -> Vec<UsageSnapshot> {
        self.entries
            .iter()
            .map(|(name, b)| {
                let mut s = b.usage.snapshot();
                s.provider = format!("claude-code/{name}");
                s
            })
            .collect()
    }
    async fn status(&self) -> Value {
        let mut accounts = Vec::new();
        let mut inactive = 0;
        for (name, b) in &self.entries {
            let mut state = b.status().await;
            inactive += state["idle"].as_u64().unwrap() + state["parked"].as_u64().unwrap();
            state.as_object_mut().unwrap().remove("active");
            state["account"] = json!(name);
            state["quota_exhausted"] = json!(utilization(&b.usage.snapshot(), "") >= 10000);
            accounts.push(state);
        }
        let first = &self.entries[0].1;
        let free = first.slots.available_permits();
        json!({"provider":self.name(),"ready":accounts.iter().any(|v|v["ready"]==true && v["quota_exhausted"]!=true),
            "free_slots":free,"active":first.cfg.max_concurrent.saturating_sub(free+inactive as usize),"accounts":accounts})
    }
    async fn try_delta(
        &self,
        parent: &str,
        req: &mut CanonicalRequest,
    ) -> Result<Option<EventStream>, GatewayError> {
        for (_, backend) in &self.entries {
            // A pending MCP callback belongs to its original CLI even at quota.
            if utilization(
                &backend.usage.snapshot(),
                &backend.resolve_model(&req.model),
            ) >= 10000
                && tool_ids(req).is_empty()
            {
                continue;
            }
            if let Some(stream) = backend.try_delta(parent, req).await? {
                return Ok(Some(stream));
            }
        }
        Ok(None)
    }
    async fn invoke(&self, req: CanonicalRequest) -> Result<EventStream, GatewayError> {
        let count = self.entries.len();
        let start = self.next.fetch_add(1, Ordering::Relaxed) % count;
        let ids = tool_ids(&req);
        let mut best = None;
        let mut victim = None;
        for offset in 0..count {
            let idx = (start + offset) % count;
            let b = &self.entries[idx].1;
            let model = b.resolve_model(&req.model);
            let idle = b.idle.lock().await;
            let mut owned = false;
            for (key, s) in idle.iter() {
                if !s.has_any_pending_tools()
                    && victim
                        .as_ref()
                        .is_none_or(|(time, _, _)| s.last_used < *time)
                {
                    victim = Some((s.last_used, idx, key.clone()));
                }
                if key.caller_scope != req.caller_scope || key.model != model {
                    continue;
                }
                if ids.iter().any(|id| s.has_pending_tool(id)) {
                    drop(idle);
                    return b.invoke(req).await;
                }
                owned |= Some(&key.affinity) == req.session_key.as_ref();
            }
            drop(idle);
            let usage = utilization(&b.usage.snapshot(), &model);
            if usage >= 10000 || !b.can_launch() {
                continue;
            }
            let rank = (!owned, usage, offset, idx);
            if best.is_none_or(|old| rank < old) {
                best = Some(rank);
            }
        }
        let (fresh, _, _, idx) =
            best.ok_or_else(|| GatewayError::Busy("no available Claude account".into()))?;
        let backend = &self.entries[idx].1;
        if fresh
            && backend.slots.available_permits() == 0
            && let Some((_, owner, key)) = victim
            && owner != idx
        {
            let other = &self.entries[owner].1;
            if let Some(session) = other.idle.lock().await.remove(&key) {
                metrics::EVICTIONS.inc();
                if other.cfg.native_resume {
                    remember(&mut *other.retired.lock().await, key, &session);
                }
            }
        }
        backend.invoke(req).await
    }
}
