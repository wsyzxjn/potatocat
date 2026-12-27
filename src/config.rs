use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub store: StoreConfig,
    #[serde(default)]
    pub claude_code: ClaudeCodeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_listen")]
    pub listen: String,
    #[serde(default)]
    pub api_keys: Vec<String>,
    #[serde(default = "default_max_body_mb")]
    pub max_body_mb: usize,
    #[serde(default = "default_max_concurrent")]
    pub max_parsing: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreConfig {
    #[serde(default = "default_state_dir")]
    pub state_dir: PathBuf,
    #[serde(default = "default_response_ttl_hours")]
    pub response_ttl_hours: u64,
    #[serde(default = "default_max_disk_mb")]
    pub max_disk_mb: u64,
    #[serde(default = "default_true")]
    pub store_when_false: bool,
    #[serde(default = "default_max_body_mb")]
    pub max_history_mb: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountConfig {
    pub name: String,
    pub config_dir: PathBuf,
    #[serde(default)]
    pub oauth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaudeCodeConfig {
    #[serde(default)]
    pub accounts: Vec<AccountConfig>,
    #[serde(default = "default_min_available_mb")]
    pub min_available_mb: u64,
    #[serde(default)]
    pub native_resume: bool,
    #[serde(default)]
    pub paste_delay_ms: u64,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_claude_binary")]
    pub binary: PathBuf,
    #[serde(default)]
    pub config_dir: Option<PathBuf>,
    #[serde(default)]
    pub oauth_token: Option<String>,
    #[serde(default)]
    pub workdir: Option<PathBuf>,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_idle_ttl_secs")]
    pub idle_ttl_secs: u64,
    #[serde(default = "default_park_timeout_secs")]
    pub park_timeout_secs: u64,
    #[serde(default = "default_ready_timeout_secs")]
    pub ready_timeout_secs: u64,
    #[serde(default = "default_turn_timeout_secs")]
    pub turn_timeout_secs: u64,
    #[serde(default = "default_true")]
    pub auto_trust: bool,
    #[serde(default = "default_true")]
    pub enable_tap: bool,
    #[serde(default = "default_true")]
    pub auto_discover_models: bool,
    #[serde(default = "default_max_session_rss_mb")]
    pub max_session_rss_mb: u64,
    #[serde(default = "default_warmup_mode")]
    pub warmup_mode: String,
    #[serde(default = "default_warmup_model")]
    pub warmup_model: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub model_aliases: HashMap<String, String>,
    #[serde(default)]
    pub builtin_tools: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            api_keys: Vec::new(),
            max_body_mb: default_max_body_mb(),
            max_parsing: default_max_concurrent(),
        }
    }
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            state_dir: default_state_dir(),
            response_ttl_hours: default_response_ttl_hours(),
            max_disk_mb: default_max_disk_mb(),
            store_when_false: true,
            max_history_mb: default_max_body_mb(),
        }
    }
}

impl Default for ClaudeCodeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            accounts: Vec::new(),
            min_available_mb: default_min_available_mb(),
            native_resume: false,
            paste_delay_ms: 0,
            binary: default_claude_binary(),
            config_dir: None,
            oauth_token: None,
            workdir: None,
            max_concurrent: default_max_concurrent(),
            idle_ttl_secs: default_idle_ttl_secs(),
            park_timeout_secs: default_park_timeout_secs(),
            ready_timeout_secs: default_ready_timeout_secs(),
            turn_timeout_secs: default_turn_timeout_secs(),
            auto_trust: true,
            enable_tap: true,
            auto_discover_models: true,
            max_session_rss_mb: default_max_session_rss_mb(),
            warmup_mode: default_warmup_mode(),
            warmup_model: default_warmup_model(),
            models: Vec::new(),
            model_aliases: HashMap::new(),
            builtin_tools: Vec::new(),
        }
    }
}

impl Config {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let mut config = match path {
            Some(cfg_path) => {
                let content = std::fs::read_to_string(cfg_path)
                    .map_err(|err| format!("failed to read {}: {err}", cfg_path.display()))?;
                toml::from_str::<Config>(&content)
                    .map_err(|err| format!("failed to parse {}: {err}", cfg_path.display()))?
            }
            None => Config::default(),
        };

        if let Ok(listen) = std::env::var("POTATOCAT_LISTEN")
            && !listen.trim().is_empty()
        {
            config.server.listen = listen;
        }
        if let Ok(key) = std::env::var("POTATOCAT_API_KEY") {
            let trimmed = key.trim().to_string();
            if !trimmed.is_empty() && !config.server.api_keys.contains(&trimmed) {
                config.server.api_keys.push(trimmed);
            }
        }
        if let Ok(binary) = std::env::var("POTATOCAT_CLAUDE_BIN")
            && !binary.trim().is_empty()
        {
            config.claude_code.binary = PathBuf::from(binary);
        }
        if let Ok(cfg_dir) = std::env::var("POTATOCAT_CLAUDE_CONFIG_DIR")
            && !cfg_dir.trim().is_empty()
        {
            config.claude_code.config_dir = Some(PathBuf::from(cfg_dir));
        }
        if let Ok(token) = std::env::var("POTATOCAT_CLAUDE_OAUTH_TOKEN")
            && !token.trim().is_empty()
        {
            config.claude_code.oauth_token = Some(token);
        }
        if let Ok(state_dir) = std::env::var("POTATOCAT_STATE_DIR")
            && !state_dir.trim().is_empty()
        {
            config.store.state_dir = PathBuf::from(state_dir);
        }

        if config.claude_code.max_concurrent == 0 {
            config.claude_code.max_concurrent = 1;
        }
        let mut names = std::collections::HashSet::new();
        let mut dirs = std::collections::HashSet::new();
        for account in &config.claude_code.accounts {
            if account.name.is_empty()
                || account.name == "."
                || account.name == ".."
                || !account
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                || !names.insert(&account.name)
                || !dirs.insert(&account.config_dir)
            {
                return Err(
                    "accounts need distinct names (letters, digits, ._-) and config directories"
                        .into(),
                );
            }
        }
        if config.claude_code.native_resume && config.claude_code.workdir.is_none() {
            return Err("native_resume needs a stable claude_code.workdir".into());
        }
        if config.server.max_parsing == 0 || config.store.max_history_mb == 0 {
            return Err("max_parsing and max_history_mb must be positive".into());
        }
        Ok(config)
    }
}

fn default_min_available_mb() -> u64 {
    96
}

fn default_listen() -> String {
    "127.0.0.1:3426".to_string()
}

fn default_max_body_mb() -> usize {
    64
}

fn default_state_dir() -> PathBuf {
    PathBuf::from("/var/lib/potatocat")
}

fn default_response_ttl_hours() -> u64 {
    24
}

fn default_max_disk_mb() -> u64 {
    2048
}

fn default_claude_binary() -> PathBuf {
    PathBuf::from("claude")
}

fn default_max_concurrent() -> usize {
    2
}

fn default_idle_ttl_secs() -> u64 {
    3600
}

fn default_park_timeout_secs() -> u64 {
    300
}

fn default_ready_timeout_secs() -> u64 {
    45
}

fn default_turn_timeout_secs() -> u64 {
    1800
}

fn default_true() -> bool {
    true
}

fn default_max_session_rss_mb() -> u64 {
    384
}

fn default_warmup_mode() -> String {
    "off".to_string()
}

fn default_warmup_model() -> String {
    "claude-haiku-4-5".to_string()
}
