pub mod claude_code;

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::error::GatewayError;
use crate::ir::{CanonicalEvent, CanonicalRequest};

pub type EventStream = Pin<Box<dyn Stream<Item = CanonicalEvent> + Send + 'static>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageWindow {
    pub kind: String,
    pub name: String,
    pub used_percent: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at: Option<u64>,
    pub span_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageSnapshot {
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<u64>,
    #[serde(default)]
    pub windows: Vec<UsageWindow>,
}

impl UsageSnapshot {
    pub fn ratelimit_headers(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for win in &self.windows {
            let Some(reset) = win.resets_at else {
                continue;
            };
            let tag = match win.kind.as_str() {
                "five_hour" => "5h",
                "seven_day" => "7d",
                "seven_day_overage_included" => "7d_oi",
                _ => continue,
            };
            let ratio = win.used_percent / 100.0;
            out.push((
                format!("anthropic-ratelimit-unified-{tag}-utilization"),
                format!("{ratio:.4}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string(),
            ));
            out.push((
                format!("anthropic-ratelimit-unified-{tag}-reset"),
                reset.to_string(),
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_efforts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_date: Option<String>,
}

impl ModelInfo {
    pub fn minimal(id: String) -> Self {
        Self {
            id,
            name: None,
            context_length: None,
            max_output_tokens: None,
            reasoning: true,
            reasoning_efforts: Vec::new(),
            input_modalities: Vec::new(),
            output_modalities: Vec::new(),
            release_date: None,
        }
    }
}

#[async_trait]
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn models(&self) -> Vec<ModelInfo>;
    fn supports_model(&self, model: &str) -> bool;
    async fn try_delta(
        &self,
        _parent: &str,
        _req: &mut CanonicalRequest,
    ) -> Result<Option<EventStream>, GatewayError> {
        Ok(None)
    }
    async fn status(&self) -> serde_json::Value {
        serde_json::json!({"provider":self.name(),"ready":true})
    }
    fn all_usage(&self) -> Vec<UsageSnapshot> {
        self.usage().into_iter().collect()
    }
    async fn invoke(&self, req: CanonicalRequest) -> Result<EventStream, GatewayError>;
    fn usage(&self) -> Option<UsageSnapshot> {
        None
    }
}

#[derive(Default)]
pub struct BackendRegistry {
    backends: Vec<Arc<dyn Backend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self {
            backends: Vec::new(),
        }
    }

    pub fn register(&mut self, backend: Arc<dyn Backend>) {
        self.backends.push(backend);
    }

    pub fn resolve(&self, model: &str) -> Result<Arc<dyn Backend>, GatewayError> {
        for backend in &self.backends {
            if backend.supports_model(model) {
                return Ok(backend.clone());
            }
        }
        Err(GatewayError::NotFound(format!(
            "no backend configured for model '{model}'"
        )))
    }

    pub fn list_models(&self) -> Vec<(ModelInfo, &'static str)> {
        let mut out = Vec::new();
        for backend in &self.backends {
            let owner = backend.name();
            for model in backend.models() {
                out.push((model, owner));
            }
        }
        out
    }

    pub async fn status(&self) -> Vec<serde_json::Value> {
        let mut status = Vec::new();
        for backend in &self.backends {
            status.push(backend.status().await);
        }
        status
    }

    pub fn usage_snapshots(&self) -> Vec<UsageSnapshot> {
        self.backends
            .iter()
            .flat_map(|backend| backend.all_usage())
            .collect()
    }
}
