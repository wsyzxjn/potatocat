use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::{info, warn};

use super::ClaudeCodeBackend;
use super::usage::{FIVE_HOURS, SEVEN_DAYS};
use crate::backend::UsageSnapshot;
use crate::error::GatewayError;
use crate::ir::{CanonicalEvent, ContentBlock, Message, Role, StopReason};
use crate::store::unix_now;

const WARMUP_STATE_FILENAME: &str = "claude-warmup.json";
const CHECK_INTERVAL: Duration = Duration::from_secs(60);
const STARTUP_GRACE: Duration = Duration::from_secs(90);
const MIN_WARMUP_COOLDOWN_SECS: u64 = 15 * 60;
const POST_RESET_GRACE_SECS: u64 = 45;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WarmupState {
    #[serde(default)]
    last_warmed_at: u64,
    #[serde(default)]
    last_attempt_at: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmupMode {
    Off,
    Week,
    All,
}

impl WarmupMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "5h" | "five_hour" => Self::All,
            "week" | "weekly" | "7d" | "seven_day" => Self::Week,
            _ => Self::Off,
        }
    }
}

pub fn spawn_warmup_loop(backend: Arc<ClaudeCodeBackend>, state_dir: PathBuf) {
    let mode = WarmupMode::parse(&backend.cfg.warmup_mode);
    if mode == WarmupMode::Off {
        return;
    }
    let state_path = state_dir.join(WARMUP_STATE_FILENAME);
    info!(
        mode = ?mode,
        model = %backend.cfg.warmup_model,
        "claude window warm-up loop enabled"
    );

    tokio::spawn(async move {
        tokio::time::sleep(STARTUP_GRACE).await;
        let mut state = load_state(&state_path).unwrap_or_default();
        loop {
            maybe_warmup_once(&backend, mode, &state_path, &mut state).await;
            tokio::time::sleep(CHECK_INTERVAL).await;
        }
    });
}

fn needs_warmup(
    mode: WarmupMode,
    snap: &UsageSnapshot,
    state: &WarmupState,
    now: u64,
) -> Option<&'static str> {
    if mode == WarmupMode::Off {
        return None;
    }
    if now.saturating_sub(state.last_attempt_at) < MIN_WARMUP_COOLDOWN_SECS {
        return None;
    }
    let due = |kind: &str, span: u64| {
        let reset = snap
            .windows
            .iter()
            .find(|w| w.kind == kind)
            .and_then(|w| w.resets_at);
        if let Some(ts) = reset.filter(|&ts| ts > state.last_warmed_at) {
            return now >= ts.saturating_add(POST_RESET_GRACE_SECS);
        }
        // No fresh reset (e.g. transcript-only mode). Probe at most once per window.
        let last = state.last_attempt_at.max(state.last_warmed_at);
        last == 0 || now.saturating_sub(last) >= span
    };
    if due("seven_day", SEVEN_DAYS) {
        return Some("seven_day");
    }
    if mode == WarmupMode::All && due("five_hour", FIVE_HOURS) {
        return Some("five_hour");
    }
    None
}

async fn warmup_result(mut events: mpsc::Receiver<CanonicalEvent>) -> Result<(), GatewayError> {
    let mut completed = false;
    while let Some(event) = events.recv().await {
        match event {
            CanonicalEvent::Error { status, message } => {
                return Err(GatewayError::Upstream { status, message });
            }
            CanonicalEvent::MessageEnd {
                stop_reason: StopReason::EndTurn,
                ..
            } => completed = true,
            CanonicalEvent::MessageEnd { .. } => {
                completed = false;
                break;
            }
            _ => {}
        }
    }
    if completed {
        Ok(())
    } else {
        Err(GatewayError::Upstream {
            status: 502,
            message: "warm-up did not complete normally".into(),
        })
    }
}

async fn maybe_warmup_once(
    backend: &ClaudeCodeBackend,
    mode: WarmupMode,
    state_path: &Path,
    state: &mut WarmupState,
) {
    let now = unix_now();
    let snap = backend.usage.observed();
    let Some(reason) = needs_warmup(mode, &snap, state, now) else {
        return;
    };

    let model = backend.cfg.warmup_model.trim();
    let model = if model.is_empty() {
        "claude-haiku-4-5"
    } else {
        model
    };
    let Some(session) = backend.spawn_ephemeral_session(model).await.transpose() else {
        info!("skipping warm-up because all Claude Code slots are busy");
        return;
    };
    state.last_attempt_at = now;
    if let Err(err) = super::save_json(state_path, state) {
        warn!("failed to persist warm-up attempt: {err}");
    }
    let mut session = match session {
        Ok(sess) => sess,
        Err(err) => {
            warn!("warm-up session spawn failed: {err}");
            return;
        }
    };
    info!(window = reason, model = %model, "starting claude subscription window warm-up");
    let (tx, rx) = mpsc::channel(16);
    let msg = vec![Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: "Reply with OK.".to_string(),
        }],
    }];
    let (run, outcome) = tokio::join!(session.run_turn(msg, Vec::new(), tx), warmup_result(rx));
    drop(session);

    match run.and(outcome) {
        Ok(()) => {
            state.last_warmed_at = unix_now();
            if let Err(err) = super::save_json(state_path, state) {
                warn!("failed to persist warm-up completion: {err}");
            }
            let after = backend.usage.snapshot();
            info!(
                window = reason,
                windows = after.windows.len(),
                "claude window warm-up completed"
            );
        }
        Err(err) => {
            warn!("claude window warm-up turn failed: {err}");
        }
    }
}

fn load_state(path: &Path) -> Option<WarmupState> {
    let file = File::open(path).ok()?;
    let reader = BufReader::with_capacity(1024, file.take(32 * 1024));
    serde_json::from_reader(reader).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::UsageWindow;

    #[test]
    fn missing_or_stale_headers_cannot_trigger_repeated_warmups() {
        let now = 2_000_000_000;
        let mut snap = UsageSnapshot::default();
        let state = WarmupState {
            last_attempt_at: now - 2,
            last_warmed_at: now,
        };
        assert_eq!(
            needs_warmup(WarmupMode::Week, &snap, &WarmupState::default(), now),
            Some("seven_day")
        );
        for delta in [900, 1800, 2700, FIVE_HOURS - 1] {
            assert_eq!(
                needs_warmup(WarmupMode::All, &snap, &state, now + delta),
                None
            );
        }
        assert_eq!(
            needs_warmup(WarmupMode::All, &snap, &state, now + FIVE_HOURS),
            Some("five_hour")
        );
        assert_eq!(
            needs_warmup(WarmupMode::Week, &snap, &state, now + SEVEN_DAYS - 1),
            None
        );
        assert_eq!(
            needs_warmup(WarmupMode::Week, &snap, &state, now + SEVEN_DAYS),
            Some("seven_day")
        );
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "anthropic-ratelimit-unified-7d-utilization",
            "0.8".parse().unwrap(),
        );
        for reset in [None, Some(now - 50)] {
            if let Some(ts) = reset {
                headers.insert(
                    "anthropic-ratelimit-unified-7d-reset",
                    ts.to_string().parse().unwrap(),
                );
            }
            snap.windows = super::super::usage::parse_ratelimit_headers(&headers);
            assert_eq!(
                needs_warmup(WarmupMode::Week, &snap, &state, now + 1800),
                None
            );
        }
    }

    #[test]
    fn expired_usage_is_hidden_from_clients_but_kept_for_grace_period() {
        let tracker = super::super::usage::UsageTracker::in_memory();
        let reset = unix_now() - 1;
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "anthropic-ratelimit-unified-7d-utilization",
            "0.8".parse().unwrap(),
        );
        headers.insert(
            "anthropic-ratelimit-unified-7d-reset",
            reset.to_string().parse().unwrap(),
        );
        tracker.record_headers(&headers);
        assert_eq!(tracker.snapshot().windows[0].resets_at, None);
        let observed = tracker.observed();
        let state = WarmupState::default();
        assert_eq!(
            needs_warmup(WarmupMode::Week, &observed, &state, reset + 1),
            None
        );
        assert_eq!(
            needs_warmup(WarmupMode::Week, &observed, &state, reset + 45),
            Some("seven_day")
        );
    }

    #[tokio::test]
    async fn only_normal_completion_counts_as_a_warmed_window() {
        let error = CanonicalEvent::Error {
            status: 429,
            message: "limited".into(),
        };
        let end = |stop_reason| CanonicalEvent::MessageEnd {
            stop_reason,
            usage: Default::default(),
        };
        for (events, success) in [
            (vec![], false),
            (vec![error], false),
            (vec![end(StopReason::ToolUse)], false),
            (
                vec![end(StopReason::MaxTokens), end(StopReason::EndTurn)],
                false,
            ),
            (vec![end(StopReason::EndTurn)], true),
        ] {
            let (tx, rx) = mpsc::channel(4);
            for event in events {
                tx.send(event).await.unwrap();
            }
            drop(tx);
            assert_eq!(warmup_result(rx).await.is_ok(), success);
        }
    }

    #[test]
    fn warmup_triggers_only_when_due_and_respects_cooldown() {
        let now = 2_000_000_000u64;
        let snap = UsageSnapshot {
            provider: "claude-code".to_string(),
            updated_at: Some(now - 600),
            windows: vec![
                UsageWindow {
                    kind: "five_hour".to_string(),
                    name: "5 hours".to_string(),
                    used_percent: 20.0,
                    resets_at: Some(now - 100),
                    span_secs: 18_000,
                    model: None,
                    status: None,
                },
                UsageWindow {
                    kind: "seven_day".to_string(),
                    name: "7 days".to_string(),
                    used_percent: 10.0,
                    resets_at: Some(now + 10_000),
                    span_secs: 604_800,
                    model: None,
                    status: None,
                },
            ],
        };
        let fresh = WarmupState::default();
        assert_eq!(needs_warmup(WarmupMode::Off, &snap, &fresh, now), None);
        assert_eq!(needs_warmup(WarmupMode::Week, &snap, &fresh, now), None);
        assert_eq!(
            needs_warmup(WarmupMode::All, &snap, &fresh, now),
            Some("five_hour")
        );

        let cooled = WarmupState {
            last_warmed_at: now - 60,
            last_attempt_at: now - 60,
        };
        assert_eq!(needs_warmup(WarmupMode::All, &snap, &cooled, now), None);
    }
}
