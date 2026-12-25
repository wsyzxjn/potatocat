use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use http::HeaderMap;
use tracing::debug;

use crate::backend::{UsageSnapshot, UsageWindow};
use crate::store::unix_now;

pub(super) const FIVE_HOURS: u64 = 5 * 3600;
pub(super) const SEVEN_DAYS: u64 = 7 * 24 * 3600;
const USAGE_CACHE_FILENAME: &str = "claude-usage.json";

struct WindowMeta {
    kind: &'static str,
    header_tag: &'static str,
    name: &'static str,
    model: Option<&'static str>,
    span_secs: u64,
}

const WINDOW_SPECS: &[WindowMeta] = &[
    WindowMeta {
        kind: "five_hour",
        header_tag: "5h",
        name: "5 hours",
        model: None,
        span_secs: FIVE_HOURS,
    },
    WindowMeta {
        kind: "seven_day",
        header_tag: "7d",
        name: "7 days",
        model: None,
        span_secs: SEVEN_DAYS,
    },
    WindowMeta {
        kind: "seven_day_opus",
        header_tag: "7d_opus",
        name: "7 days · Opus",
        model: Some("opus"),
        span_secs: SEVEN_DAYS,
    },
    WindowMeta {
        kind: "seven_day_sonnet",
        header_tag: "7d_sonnet",
        name: "7 days · Sonnet",
        model: Some("sonnet"),
        span_secs: SEVEN_DAYS,
    },
    WindowMeta {
        kind: "seven_day_overage_included",
        header_tag: "7d_oi",
        name: "7 days · Fable",
        model: Some("fable"),
        span_secs: SEVEN_DAYS,
    },
];

pub struct UsageTracker {
    cache_path: PathBuf,
    state: Mutex<UsageSnapshot>,
}

impl UsageTracker {
    pub fn new(state_dir: &Path) -> Arc<Self> {
        let cache_path = state_dir.join(USAGE_CACHE_FILENAME);
        let initial = load_cached_usage(&cache_path).unwrap_or_else(|| UsageSnapshot {
            provider: "claude-code".to_string(),
            updated_at: None,
            windows: Vec::new(),
        });
        Arc::new(Self {
            cache_path,
            state: Mutex::new(initial),
        })
    }

    #[cfg(test)]
    pub fn in_memory() -> Arc<Self> {
        Arc::new(Self {
            cache_path: PathBuf::new(),
            state: Mutex::new(UsageSnapshot {
                provider: "claude-code".to_string(),
                updated_at: None,
                windows: Vec::new(),
            }),
        })
    }

    pub fn record_headers(&self, headers: &HeaderMap) {
        let parsed = parse_ratelimit_headers(headers);
        if parsed.is_empty() {
            return;
        }
        let now = unix_now();
        let snapshot_to_save = {
            let Ok(mut guard) = self.state.lock() else {
                return;
            };
            let mut by_kind: HashMap<String, UsageWindow> = guard
                .windows
                .drain(..)
                .map(|w| (w.kind.clone(), w))
                .collect();
            for win in parsed {
                by_kind.insert(win.kind.clone(), win);
            }
            let mut merged: Vec<UsageWindow> = by_kind.into_values().collect();
            merged.sort_by_key(|w| window_order(&w.kind));
            guard.provider = "claude-code".to_string();
            guard.updated_at = Some(now);
            guard.windows = merged;
            guard.clone()
        };
        if !self.cache_path.as_os_str().is_empty()
            && let Err(err) = super::save_json(&self.cache_path, &snapshot_to_save)
        {
            debug!("failed to persist claude usage snapshot: {err}");
        }
    }

    // The scheduler needs the original reset time, including just-expired windows.
    pub(super) fn observed(&self) -> UsageSnapshot {
        self.state
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_else(|_| UsageSnapshot {
                provider: "claude-code".to_string(),
                ..Default::default()
            })
    }

    pub fn snapshot(&self) -> UsageSnapshot {
        let now = unix_now();
        let mut snap = self.observed();
        for win in &mut snap.windows {
            if let Some(reset) = win.resets_at
                && now >= reset
            {
                win.used_percent = 0.0;
                win.resets_at = None;
                win.status = None;
            }
        }
        snap
    }
}

fn window_order(kind: &str) -> usize {
    WINDOW_SPECS
        .iter()
        .position(|meta| meta.kind == kind)
        .unwrap_or(WINDOW_SPECS.len())
}

fn find_meta_by_kind(kind: &str) -> Option<&'static WindowMeta> {
    let norm = kind.trim().to_ascii_lowercase();
    WINDOW_SPECS
        .iter()
        .find(|meta| meta.kind == norm || meta.header_tag == norm)
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn parse_percent(raw: &str) -> Option<f64> {
    let val = raw.parse::<f64>().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let pct = (val * 100.0 * 100.0).round() / 100.0;
    Some(pct)
}

pub fn parse_ratelimit_headers(headers: &HeaderMap) -> Vec<UsageWindow> {
    let mut out = Vec::new();
    let mut seen = HashMap::<&'static str, usize>::new();

    for meta in WINDOW_SPECS {
        let util_key = format!(
            "anthropic-ratelimit-unified-{}-utilization",
            meta.header_tag
        );
        let reset_key = format!("anthropic-ratelimit-unified-{}-reset", meta.header_tag);
        let status_key = format!("anthropic-ratelimit-unified-{}-status", meta.header_tag);
        let util_raw = header_str(headers, &util_key);
        let reset_raw = header_str(headers, &reset_key);
        let status_raw = header_str(headers, &status_key);
        if util_raw.is_none() && status_raw.is_none() {
            continue;
        }
        let used_percent = match util_raw.and_then(parse_percent) {
            Some(pct) => pct,
            None if status_raw == Some("rejected") => 100.0,
            None => continue,
        };
        let resets_at = reset_raw
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&ts| ts > 0);
        let idx = out.len();
        seen.insert(meta.kind, idx);
        out.push(UsageWindow {
            kind: meta.kind.to_string(),
            name: meta.name.to_string(),
            used_percent,
            resets_at,
            span_secs: meta.span_secs,
            model: meta.model.map(ToOwned::to_owned),
            status: status_raw.map(ToOwned::to_owned),
        });
    }

    if let Some(claim) = header_str(headers, "anthropic-ratelimit-unified-representative-claim")
        && let Some(meta) = find_meta_by_kind(claim)
        && !seen.contains_key(meta.kind)
    {
        let util_raw = header_str(headers, "anthropic-ratelimit-unified-utilization");
        let reset_raw = header_str(headers, "anthropic-ratelimit-unified-reset");
        let status_raw = header_str(headers, "anthropic-ratelimit-unified-status");
        let used_percent = match util_raw.and_then(parse_percent) {
            Some(pct) => Some(pct),
            None if status_raw == Some("rejected") => Some(100.0),
            None => None,
        };
        if let Some(pct) = used_percent {
            let resets_at = reset_raw
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&ts| ts > 0);
            out.push(UsageWindow {
                kind: meta.kind.to_string(),
                name: meta.name.to_string(),
                used_percent: pct,
                resets_at,
                span_secs: meta.span_secs,
                model: meta.model.map(ToOwned::to_owned),
                status: status_raw.map(ToOwned::to_owned),
            });
        }
    }

    out
}

fn load_cached_usage(path: &Path) -> Option<UsageSnapshot> {
    let file = File::open(path).ok()?;
    let reader = BufReader::with_capacity(4 * 1024, file.take(256 * 1024));
    serde_json::from_reader(reader).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;

    #[test]
    fn parses_unified_ratelimit_headers_and_persists() {
        let tmp = tempfile::tempdir().unwrap();
        let tracker = UsageTracker::new(tmp.path());
        let future_5h = unix_now() + 3600;
        let future_7d = unix_now() + 86400;

        let mut headers = HeaderMap::new();
        headers.insert(
            "anthropic-ratelimit-unified-5h-utilization",
            HeaderValue::from_static("0.42"),
        );
        headers.insert(
            "anthropic-ratelimit-unified-5h-reset",
            HeaderValue::from_str(&future_5h.to_string()).unwrap(),
        );
        headers.insert(
            "anthropic-ratelimit-unified-5h-status",
            HeaderValue::from_static("allowed"),
        );
        headers.insert(
            "anthropic-ratelimit-unified-7d-utilization",
            HeaderValue::from_static("0.175"),
        );
        headers.insert(
            "anthropic-ratelimit-unified-7d-reset",
            HeaderValue::from_str(&future_7d.to_string()).unwrap(),
        );
        headers.insert(
            "anthropic-ratelimit-unified-7d_oi-utilization",
            HeaderValue::from_static("0.05"),
        );

        tracker.record_headers(&headers);

        let reloaded = UsageTracker::new(tmp.path());
        let snap = reloaded.snapshot();
        assert!(snap.updated_at.is_some());
        assert_eq!(snap.windows.len(), 3);
        assert_eq!(snap.windows[0].kind, "five_hour");
        assert_eq!(snap.windows[0].used_percent, 42.0);
        assert_eq!(snap.windows[0].resets_at, Some(future_5h));
        assert_eq!(snap.windows[1].kind, "seven_day");
        assert_eq!(snap.windows[1].used_percent, 17.5);
        assert_eq!(snap.windows[2].kind, "seven_day_overage_included");
        assert_eq!(snap.windows[2].model.as_deref(), Some("fable"));
    }
}
