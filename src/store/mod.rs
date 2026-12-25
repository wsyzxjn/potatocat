use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::warn;

use crate::config::StoreConfig;
use crate::error::GatewayError;
use crate::ir::Message;

const MAX_STORED_NODE_BYTES: u64 = 128 * 1024 * 1024;
const ZSTD_LEVEL: i32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredResponse {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub model: String,
    pub created_at: u64,
    pub instructions: Option<String>,
    #[serde(default)]
    pub system: Vec<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone)]
pub struct DiskResponseStore {
    root: PathBuf,
    ttl: Duration,
    max_disk_bytes: u64,
    pub store_when_false: bool,
}

impl DiskResponseStore {
    pub fn new(cfg: &StoreConfig) -> Result<Self, GatewayError> {
        let root = cfg.state_dir.join("responses");
        fs::create_dir_all(&root).map_err(|err| {
            GatewayError::Internal(format!(
                "failed to create response store dir {}: {err}",
                root.display()
            ))
        })?;
        Ok(Self {
            root,
            ttl: Duration::from_secs(cfg.response_ttl_hours.saturating_mul(3600)),
            max_disk_bytes: cfg.max_disk_mb.saturating_mul(1024 * 1024),
            store_when_false: cfg.store_when_false,
        })
    }

    fn scope_dir(&self, scope: &str) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(scope.as_bytes());
        let digest = hex::encode(hasher.finalize());
        self.root.join(&digest[..16])
    }

    fn item_path(&self, scope: &str, response_id: &str) -> Result<PathBuf, GatewayError> {
        if response_id.is_empty()
            || response_id.len() > 256
            || response_id
                .chars()
                .any(|ch| ch == '/' || ch == '\\' || ch == '\0')
            || response_id.contains("..")
        {
            return Err(GatewayError::BadRequest(format!(
                "invalid previous_response_id: {response_id}"
            )));
        }
        let mut hasher = Sha256::new();
        hasher.update(response_id.as_bytes());
        let filename = format!("{}.json.zst", hex::encode(hasher.finalize()));
        Ok(self.scope_dir(scope).join(filename))
    }

    pub fn get(
        &self,
        scope: &str,
        response_id: &str,
    ) -> Result<Option<StoredResponse>, GatewayError> {
        let path = self.item_path(scope, response_id)?;
        if !path.exists() {
            return Ok(None);
        }
        let file = match fs::File::open(&path) {
            Ok(handle) => handle,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(GatewayError::Internal(format!(
                    "failed to open stored response {}: {err}",
                    path.display()
                )));
            }
        };
        let decoder = zstd::stream::read::Decoder::new(file)
            .map_err(|err| GatewayError::Internal(format!("zstd decode init error: {err}")))?;
        let limited = decoder.take(MAX_STORED_NODE_BYTES.saturating_add(1));
        let reader = BufReader::with_capacity(16 * 1024, limited);
        let stored: StoredResponse = serde_json::from_reader(reader)
            .map_err(|err| GatewayError::Internal(format!("corrupt stored response: {err}")))?;
        if stored.id != response_id {
            return Ok(None);
        }
        let now = unix_now();
        if self.ttl.as_secs() > 0 && now.saturating_sub(stored.created_at) > self.ttl.as_secs() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        Ok(Some(stored))
    }

    pub fn put(&self, scope: &str, record: &StoredResponse) -> Result<(), GatewayError> {
        let path = self.item_path(scope, &record.id)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                GatewayError::Internal(format!(
                    "failed to create scope dir {}: {err}",
                    parent.display()
                ))
            })?;
        }

        let tmp_name = format!(
            ".tmp-{}-{}.zst",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = path.with_file_name(tmp_name);
        {
            let file = fs::File::create(&tmp_path)
                .map_err(|err| GatewayError::Internal(format!("create temp store file: {err}")))?;
            let encoder = zstd::stream::write::Encoder::new(file, ZSTD_LEVEL)
                .map_err(|err| GatewayError::Internal(format!("zstd encode init error: {err}")))?;
            let mut buffered = BufWriter::with_capacity(16 * 1024, encoder);
            serde_json::to_writer(&mut buffered, record).map_err(|err| {
                let _ = fs::remove_file(&tmp_path);
                GatewayError::Internal(format!("serialize stored response: {err}"))
            })?;
            buffered.flush().map_err(|err| {
                let _ = fs::remove_file(&tmp_path);
                GatewayError::Internal(format!("zstd flush error: {err}"))
            })?;
            let inner_encoder = buffered.into_inner().map_err(|err| {
                let _ = fs::remove_file(&tmp_path);
                GatewayError::Internal(format!("zstd buffer unwrap error: {err}"))
            })?;
            inner_encoder.finish().map_err(|err| {
                GatewayError::Internal(format!("zstd encode finish error: {err}"))
            })?;
        }
        fs::rename(&tmp_path, &path).map_err(|err| {
            let _ = fs::remove_file(&tmp_path);
            GatewayError::Internal(format!("rename stored response: {err}"))
        })?;
        Ok(())
    }

    pub fn prune(&self) {
        let now = SystemTime::now();
        let mut entries: Vec<(PathBuf, SystemTime, u64)> = Vec::new();
        let Ok(scope_dirs) = fs::read_dir(&self.root) else {
            return;
        };
        for scope_entry in scope_dirs.flatten() {
            let scope_path = scope_entry.path();
            if !scope_path.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(&scope_path) else {
                continue;
            };
            for file_entry in files.flatten() {
                let file_path = file_entry.path();
                let Ok(meta) = file_entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                let expired = self.ttl.as_secs() > 0
                    && now.duration_since(modified).unwrap_or_default() > self.ttl;
                if expired {
                    if let Err(err) = fs::remove_file(&file_path) {
                        warn!(
                            "failed to prune expired response {}: {err}",
                            file_path.display()
                        );
                    }
                    continue;
                }
                entries.push((file_path, modified, meta.len()));
            }
        }

        if self.max_disk_bytes == 0 {
            return;
        }
        let mut total: u64 = entries.iter().map(|item| item.2).sum();
        if total <= self.max_disk_bytes {
            return;
        }
        entries.sort_by_key(|item| item.1);
        for (file_path, _, size) in entries {
            if total <= self.max_disk_bytes {
                break;
            }
            if fs::remove_file(&file_path).is_ok() {
                total = total.saturating_sub(size);
            }
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root
    }
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ContentBlock, Role};

    #[test]
    fn roundtrip_and_scope_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = StoreConfig {
            state_dir: tmp.path().to_path_buf(),
            response_ttl_hours: 24,
            max_disk_mb: 64,
            store_when_false: true,
        };
        let store = DiskResponseStore::new(&cfg).unwrap();
        let rec = StoredResponse {
            id: "resp_test_1".to_string(),
            parent_id: None,
            model: "claude-opus-4-6".to_string(),
            created_at: unix_now(),
            instructions: Some("be brief".to_string()),
            system: Vec::new(),
            messages: vec![Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "hi".to_string(),
                }],
            }],
        };
        store.put("key:alpha", &rec).unwrap();

        let loaded = store.get("key:alpha", "resp_test_1").unwrap().unwrap();
        assert_eq!(loaded.parent_id, None);
        assert_eq!(loaded.messages.len(), 1);
        assert_eq!(loaded.instructions.as_deref(), Some("be brief"));

        let other = store.get("key:beta", "resp_test_1").unwrap();
        assert!(other.is_none());
    }
}
