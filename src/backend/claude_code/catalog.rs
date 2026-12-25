use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use bytes::Bytes;
use flate2::read::GzDecoder;
use http::header::{ACCEPT_ENCODING, CONTENT_ENCODING, HOST, USER_AGENT};
use http::{Method, Request, StatusCode, Uri};
use http_body_util::{BodyExt, Empty};
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use tracing::{info, warn};

use crate::backend::ModelInfo;
use crate::backend::claude_code::proxy::{
    build_default_client_tls, connect_upstream, detect_host_https_proxy,
};
use crate::config::ClaudeCodeConfig;

const MODELS_DEV_HOST: &str = "models.dev";
const MODELS_DEV_PATH: &str = "/api.json";
const CATALOG_CACHE_FILENAME: &str = "models-anthropic.json";
const CATALOG_REFRESH_INTERVAL: Duration = Duration::from_secs(24 * 3600);
const MAX_DOWNLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_CLAUDE_JSON_BYTES: u64 = 16 * 1024 * 1024;

type ClaudeModelData = (Vec<(String, Option<String>)>, HashMap<String, bool>);

#[derive(Default)]
struct ClaudeStateModels {
    mtime: Option<SystemTime>,
    extra: Vec<(String, Option<String>)>,
    entitled: HashMap<String, bool>,
}

pub struct ModelCatalog {
    auto_discover: bool,
    configured_models: Vec<String>,
    cache_path: PathBuf,
    claude_state_path: PathBuf,
    cached_catalog: Mutex<Vec<ModelInfo>>,
    claude_state: Mutex<ClaudeStateModels>,
}

impl ModelCatalog {
    pub fn new(cfg: &ClaudeCodeConfig, state_dir: &Path) -> Arc<Self> {
        let cache_path = state_dir.join(CATALOG_CACHE_FILENAME);
        let claude_state_path = resolve_claude_state_path(cfg);
        let initial = if cfg.auto_discover_models {
            load_cached_catalog(&cache_path).unwrap_or_default()
        } else {
            Vec::new()
        };
        let catalog = Arc::new(Self {
            auto_discover: cfg.auto_discover_models,
            configured_models: cfg.models.clone(),
            cache_path,
            claude_state_path,
            cached_catalog: Mutex::new(initial),
            claude_state: Mutex::new(ClaudeStateModels::default()),
        });
        if cfg.auto_discover_models {
            let bg = catalog.clone();
            tokio::spawn(async move {
                bg.refresh_loop().await;
            });
        }
        catalog
    }

    async fn refresh_loop(self: Arc<Self>) {
        let needs_immediate = self.is_cache_stale();
        if needs_immediate {
            self.refresh_once().await;
        }
        loop {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            if self.is_cache_stale() {
                self.refresh_once().await;
            }
        }
    }

    fn is_cache_stale(&self) -> bool {
        let Ok(meta) = fs::metadata(&self.cache_path) else {
            return true;
        };
        let Ok(modified) = meta.modified() else {
            return true;
        };
        SystemTime::now()
            .duration_since(modified)
            .unwrap_or(CATALOG_REFRESH_INTERVAL)
            >= CATALOG_REFRESH_INTERVAL
    }

    async fn refresh_once(&self) {
        match fetch_and_parse_models_dev(&self.cache_path).await {
            Ok(models) if !models.is_empty() => {
                let count = models.len();
                if let Ok(mut guard) = self.cached_catalog.lock() {
                    *guard = models;
                }
                info!(
                    models = count,
                    "refreshed Anthropic model catalog from models.dev"
                );
            }
            Ok(_) => {
                warn!("models.dev returned empty Anthropic model list; keeping existing catalog");
            }
            Err(err) => {
                warn!("failed to refresh Anthropic model catalog from models.dev: {err}");
            }
        }
    }

    pub fn list(&self) -> Vec<ModelInfo> {
        if !self.auto_discover {
            return if self.configured_models.is_empty() {
                fallback_models()
            } else {
                self.configured_models
                    .iter()
                    .cloned()
                    .map(ModelInfo::minimal)
                    .collect()
            };
        }

        let mut by_id: HashMap<String, ModelInfo> = HashMap::new();
        if let Ok(guard) = self.cached_catalog.lock() {
            for item in guard.iter() {
                by_id.insert(item.id.clone(), item.clone());
            }
        }

        let (extra, entitled) = self.read_claude_state_cached();
        for (id, label) in extra {
            by_id.entry(id.clone()).or_insert_with(|| {
                let mut info = ModelInfo::minimal(id);
                info.name = label;
                info
            });
        }

        for configured in &self.configured_models {
            let trimmed = configured.trim();
            if !trimmed.is_empty() {
                by_id
                    .entry(trimmed.to_string())
                    .or_insert_with(|| ModelInfo::minimal(trimmed.to_string()));
            }
        }

        if by_id.is_empty() {
            for item in fallback_models() {
                by_id.insert(item.id.clone(), item);
            }
        }

        let configured_set: HashSet<&str> = self
            .configured_models
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut out: Vec<ModelInfo> = by_id
            .into_values()
            .filter(|item| {
                if configured_set.contains(item.id.as_str()) {
                    return true;
                }
                let canonical = canonical_claude_id(&item.id).unwrap_or_else(|| item.id.clone());
                entitled.get(&canonical).copied().unwrap_or(true)
            })
            .collect();

        out.sort_by(|a, b| {
            let da = a.release_date.as_deref().unwrap_or("");
            let db = b.release_date.as_deref().unwrap_or("");
            db.cmp(da).then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    fn read_claude_state_cached(&self) -> ClaudeModelData {
        let Ok(meta) = fs::metadata(&self.claude_state_path) else {
            return (Vec::new(), HashMap::new());
        };
        let mtime = meta.modified().ok();
        if let Ok(guard) = self.claude_state.lock()
            && guard.mtime.is_some()
            && guard.mtime == mtime
        {
            return (guard.extra.clone(), guard.entitled.clone());
        }
        let Ok(parsed) = parse_claude_json_file(&self.claude_state_path) else {
            return (Vec::new(), HashMap::new());
        };
        if let Ok(mut guard) = self.claude_state.lock() {
            guard.mtime = mtime;
            guard.extra = parsed.0.clone();
            guard.entitled = parsed.1.clone();
        }
        parsed
    }
}

fn resolve_claude_state_path(cfg: &ClaudeCodeConfig) -> PathBuf {
    if let Some(ref dir) = cfg.config_dir {
        return dir.join(".claude.json");
    }
    if let Ok(env_dir) = std::env::var("CLAUDE_CONFIG_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir).join(".claude.json");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".claude.json")
}

fn fallback_models() -> Vec<ModelInfo> {
    vec![
        ModelInfo {
            id: "claude-opus-4-6".to_string(),
            name: Some("Claude Opus 4.6".to_string()),
            context_length: Some(1_000_000),
            max_output_tokens: Some(128_000),
            reasoning: true,
            reasoning_efforts: vec![
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "max".to_string(),
            ],
            input_modalities: vec!["text".to_string(), "image".to_string()],
            output_modalities: vec!["text".to_string()],
            release_date: Some("2026-02-05".to_string()),
        },
        ModelInfo {
            id: "claude-sonnet-4-6".to_string(),
            name: Some("Claude Sonnet 4.6".to_string()),
            context_length: Some(1_000_000),
            max_output_tokens: Some(64_000),
            reasoning: true,
            reasoning_efforts: vec![
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "max".to_string(),
            ],
            input_modalities: vec!["text".to_string(), "image".to_string()],
            output_modalities: vec!["text".to_string()],
            release_date: Some("2026-02-17".to_string()),
        },
        ModelInfo {
            id: "claude-haiku-4-5".to_string(),
            name: Some("Claude Haiku 4.5".to_string()),
            context_length: Some(200_000),
            max_output_tokens: Some(64_000),
            reasoning: true,
            reasoning_efforts: Vec::new(),
            input_modalities: vec!["text".to_string(), "image".to_string()],
            output_modalities: vec!["text".to_string()],
            release_date: Some("2025-10-15".to_string()),
        },
    ]
}

fn load_cached_catalog(path: &Path) -> Option<Vec<ModelInfo>> {
    let file = File::open(path).ok()?;
    let reader = BufReader::with_capacity(8 * 1024, file.take(2 * 1024 * 1024));
    serde_json::from_reader(reader).ok()
}

async fn fetch_and_parse_models_dev(cache_path: &Path) -> Result<Vec<ModelInfo>, String> {
    let client_tls = build_default_client_tls()?;
    let upstream_proxy = detect_host_https_proxy();
    let tcp = connect_upstream(MODELS_DEV_HOST, 443, None, upstream_proxy.as_ref()).await?;
    let (tls, is_h2) = client_tls.connect(MODELS_DEV_HOST, tcp).await?;

    let req_builder = Request::builder()
        .method(Method::GET)
        .header(ACCEPT_ENCODING, "gzip")
        .header(USER_AGENT, concat!("potatocat/", env!("CARGO_PKG_VERSION")));
    let req = if is_h2 {
        let uri = Uri::builder()
            .scheme("https")
            .authority(MODELS_DEV_HOST)
            .path_and_query(MODELS_DEV_PATH)
            .build()
            .map_err(|err| format!("build uri: {err}"))?;
        req_builder
            .uri(uri)
            .body(Empty::<Bytes>::new())
            .map_err(|err| format!("build request: {err}"))?
    } else {
        req_builder
            .uri(MODELS_DEV_PATH)
            .header(HOST, MODELS_DEV_HOST)
            .body(Empty::<Bytes>::new())
            .map_err(|err| format!("build request: {err}"))?
    };

    let resp = if is_h2 {
        let (mut sender, conn) = hyper::client::conn::http2::Builder::new(TokioExecutor::new())
            .handshake(TokioIo::new(tls))
            .await
            .map_err(|err| format!("h2 handshake models.dev: {err}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        sender
            .send_request(req)
            .await
            .map_err(|err| format!("h2 GET models.dev: {err}"))?
    } else {
        let (mut sender, conn) = hyper::client::conn::http1::Builder::new()
            .handshake(TokioIo::new(tls))
            .await
            .map_err(|err| format!("h1 handshake models.dev: {err}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        sender
            .send_request(req)
            .await
            .map_err(|err| format!("h1 GET models.dev: {err}"))?
    };

    if resp.status() != StatusCode::OK {
        return Err(format!("models.dev returned HTTP {}", resp.status()));
    }
    let is_gzip = resp
        .headers()
        .get(CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("gzip"))
        .unwrap_or(false);

    // Spool the compressed download to a temp file so we never hold the multi-MiB
    // catalog in RAM, then stream-parse only the "anthropic" section in spawn_blocking.
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let dl_path = cache_path.with_file_name(format!(
        ".tmp-models-dev-{}-{}.dl",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));

    let mut dl_file =
        File::create(&dl_path).map_err(|err| format!("create temp download file: {err}"))?;
    let mut body = resp.into_body();
    let mut total_bytes = 0usize;
    while let Some(frame_res) = body.frame().await {
        let frame = match frame_res {
            Ok(f) => f,
            Err(err) => {
                let _ = fs::remove_file(&dl_path);
                return Err(format!("read models.dev body: {err}"));
            }
        };
        if let Some(chunk) = frame.data_ref() {
            total_bytes += chunk.len();
            if total_bytes > MAX_DOWNLOAD_BYTES {
                let _ = fs::remove_file(&dl_path);
                return Err(format!(
                    "models.dev response exceeded {MAX_DOWNLOAD_BYTES} bytes"
                ));
            }
            if let Err(err) = dl_file.write_all(chunk) {
                let _ = fs::remove_file(&dl_path);
                return Err(format!("write temp download file: {err}"));
            }
        }
    }
    drop(dl_file);

    let cache_path_owned = cache_path.to_path_buf();

    tokio::task::spawn_blocking(move || -> Result<Vec<ModelInfo>, String> {
        let result = (|| -> Result<Vec<ModelInfo>, String> {
            let file =
                File::open(&dl_path).map_err(|err| format!("open temp download file: {err}"))?;
            let models = if is_gzip {
                parse_models_dev_anthropic_reader(BufReader::with_capacity(
                    16 * 1024,
                    GzDecoder::new(file),
                ))?
            } else {
                parse_models_dev_anthropic_reader(BufReader::with_capacity(16 * 1024, file))?
            };
            if !models.is_empty() {
                super::save_json(&cache_path_owned, &models)
                    .map_err(|err| format!("save catalog: {err}"))?;
            }
            Ok(models)
        })();
        let _ = fs::remove_file(&dl_path);
        result
    })
    .await
    .map_err(|err| format!("catalog parse task failed: {err}"))?
}

#[derive(Deserialize)]
struct ModelsDevAnthropicProvider {
    #[serde(default)]
    models: HashMap<String, ModelsDevModel>,
}

#[derive(Deserialize)]
struct ModelsDevModel {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    reasoning: bool,
    #[serde(default)]
    reasoning_options: Vec<ModelsDevReasoningOption>,
    #[serde(default)]
    limit: Option<ModelsDevLimit>,
    #[serde(default)]
    modalities: Option<ModelsDevModalities>,
    #[serde(default)]
    release_date: Option<String>,
}

#[derive(Deserialize)]
struct ModelsDevReasoningOption {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    values: Vec<String>,
}

#[derive(Deserialize)]
struct ModelsDevLimit {
    #[serde(default)]
    context: Option<u64>,
    #[serde(default)]
    output: Option<u64>,
}

#[derive(Deserialize)]
struct ModelsDevModalities {
    #[serde(default)]
    input: Vec<String>,
    #[serde(default)]
    output: Vec<String>,
}

struct AnthropicOnlyRoot {
    anthropic: Option<ModelsDevAnthropicProvider>,
}

impl<'de> Deserialize<'de> for AnthropicOnlyRoot {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RootVisitor;
        impl<'de> Visitor<'de> for RootVisitor {
            type Value = AnthropicOnlyRoot;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("models.dev root object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut anthropic = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "anthropic" {
                        anthropic = Some(map.next_value::<ModelsDevAnthropicProvider>()?);
                    } else {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(AnthropicOnlyRoot { anthropic })
            }
        }
        deserializer.deserialize_map(RootVisitor)
    }
}

fn parse_models_dev_anthropic_reader<R: Read>(reader: R) -> Result<Vec<ModelInfo>, String> {
    let root: AnthropicOnlyRoot =
        serde_json::from_reader(reader).map_err(|err| format!("parse models.dev JSON: {err}"))?;
    let Some(provider) = root.anthropic else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (key, raw) in provider.models {
        let id = raw.id.unwrap_or(key);
        if !id.starts_with("claude-") {
            continue;
        }
        let mut efforts = Vec::new();
        for opt in raw.reasoning_options {
            if opt.kind == "effort" && !opt.values.is_empty() {
                efforts = opt.values;
                break;
            }
        }
        let (context_length, max_output_tokens) = match raw.limit {
            Some(lim) => (lim.context, lim.output),
            None => (None, None),
        };
        let (input_modalities, output_modalities) = match raw.modalities {
            Some(mods) => (mods.input, mods.output),
            None => (Vec::new(), Vec::new()),
        };
        out.push(ModelInfo {
            id,
            name: raw.name,
            context_length,
            max_output_tokens,
            reasoning: raw.reasoning || !efforts.is_empty(),
            reasoning_efforts: efforts,
            input_modalities,
            output_modalities,
            release_date: raw.release_date,
        });
    }
    out.sort_by(|a, b| {
        let da = a.release_date.as_deref().unwrap_or("");
        let db = b.release_date.as_deref().unwrap_or("");
        db.cmp(da).then_with(|| a.id.cmp(&b.id))
    });
    Ok(out)
}

#[derive(Deserialize)]
struct ClaudeJsonModelFields {
    #[serde(rename = "additionalModelOptionsCache", default)]
    options: Vec<ClaudeModelOption>,
    #[serde(rename = "modelAccessCache", default)]
    access: Vec<ClaudeModelAccess>,
}

#[derive(Deserialize)]
struct ClaudeModelOption {
    #[serde(default)]
    value: Option<String>,
    #[serde(default)]
    label: String,
    #[serde(default)]
    disabled: bool,
}

#[derive(Deserialize)]
struct ClaudeModelAccess {
    #[serde(rename = "apiName", default)]
    api_name: String,
    #[serde(default)]
    entitled: Option<bool>,
}

fn canonical_claude_id(raw: &str) -> Option<String> {
    let mut v = raw.trim().to_ascii_lowercase();
    if let Some(idx) = v.find('[')
        && idx > 0
        && v.ends_with(']')
    {
        v.truncate(idx);
    }
    if !v.starts_with("claude-") || v.contains(' ') || v.contains('/') {
        return None;
    }
    Some(v)
}

fn parse_claude_json_file(path: &Path) -> Result<ClaudeModelData, String> {
    let file = File::open(path).map_err(|err| format!("open {}: {err}", path.display()))?;
    let reader = BufReader::with_capacity(16 * 1024, file.take(MAX_CLAUDE_JSON_BYTES));
    parse_claude_json_reader(reader)
}

fn parse_claude_json_reader<R: Read>(reader: R) -> Result<ClaudeModelData, String> {
    let parsed: ClaudeJsonModelFields =
        serde_json::from_reader(reader).map_err(|err| format!("parse .claude.json: {err}"))?;
    let mut extra = Vec::new();
    let mut seen = HashSet::new();
    let mut entitled = HashMap::new();

    for opt in parsed.options {
        if opt.disabled {
            continue;
        }
        let Some(val) = opt.value else {
            continue;
        };
        let Some(id) = canonical_claude_id(&val) else {
            continue;
        };
        if seen.insert(id.clone()) {
            let label = opt.label.trim();
            extra.push((id, (!label.is_empty()).then(|| label.to_string())));
        }
    }

    for acc in parsed.access {
        let Some(id) = canonical_claude_id(&acc.api_name) else {
            continue;
        };
        let Some(flag) = acc.entitled else {
            continue;
        };
        entitled.insert(id.clone(), flag);
        if flag && seen.insert(id.clone()) {
            extra.push((id, None));
        }
    }

    Ok((extra, entitled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn streams_only_anthropic_from_models_dev_gzip() {
        let sample = r#"{
            "openai": {"models": {"gpt-6": {"id": "gpt-6", "name": "GPT 6"}}},
            "anthropic": {
                "models": {
                    "claude-opus-5-6": {
                        "id": "claude-opus-5-6",
                        "name": "Claude Opus 5.6",
                        "reasoning": true,
                        "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh", "max"]}],
                        "limit": {"context": 1000000, "output": 128000},
                        "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                        "release_date": "2026-12-21"
                    },
                    "claude-haiku-5-5": {
                        "id": "claude-haiku-5-5",
                        "name": "Claude Haiku 5.5",
                        "reasoning": true,
                        "release_date": "2026-10-07"
                    }
                }
            },
            "google": {"models": {"gemini-4": {"id": "gemini-4"}}}
        }"#;
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(sample.as_bytes()).unwrap();
        let gz = enc.finish().unwrap();
        let models = parse_models_dev_anthropic_reader(GzDecoder::new(gz.as_slice())).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "claude-opus-5-6");
        assert_eq!(models[0].context_length, Some(1_000_000));
        assert_eq!(models[0].max_output_tokens, Some(128_000));
        assert_eq!(
            models[0].reasoning_efforts,
            vec!["low", "medium", "high", "xhigh", "max"]
        );
        assert_eq!(models[1].id, "claude-haiku-5-5");
    }

    #[test]
    fn parses_claude_json_options_and_entitlements() {
        let raw = r#"{
            "unrelated": {"nested": [1, 2, 3]},
            "additionalModelOptionsCache": [
                {"value": "claude-mythos-5-2[1m]", "label": "Claude Mythos 5.2", "disabled": false},
                {"value": "claude-disabled-1", "label": "No", "disabled": true},
                {"value": "default", "label": "Default", "disabled": false}
            ],
            "modelAccessCache": [
                {"apiName": "claude-opus-5-6", "entitled": true},
                {"apiName": "claude-gated-9", "entitled": false}
            ]
        }"#;
        let (extra, entitled) = parse_claude_json_reader(raw.as_bytes()).unwrap();
        assert_eq!(extra.len(), 2);
        assert_eq!(
            extra[0],
            (
                "claude-mythos-5-2".to_string(),
                Some("Claude Mythos 5.2".to_string())
            )
        );
        assert_eq!(extra[1], ("claude-opus-5-6".to_string(), None));
        assert_eq!(entitled.get("claude-opus-5-6"), Some(&true));
        assert_eq!(entitled.get("claude-gated-9"), Some(&false));
    }
}
