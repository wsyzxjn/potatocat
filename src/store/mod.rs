use crate::ir::ToolDef;
use serde_json::Value;
use std::collections::{BinaryHeap, VecDeque};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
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
    pub response: Value,
    pub tools: Option<Vec<ToolDef>>,
    pub warmup: bool,
}

#[derive(Debug, Clone)]
pub struct Head {
    pub root_id: String,
    pub instructions: Option<String>,
    pub depth: usize,
    pub oldest: u64,
}

#[derive(Debug, Clone)]
pub struct DiskResponseStore {
    root: PathBuf,
    ttl: Duration,
    max_disk_bytes: u64,
    pub store_when_false: bool,
    pub max_history_bytes: u64,
    heads: Arc<Mutex<VecDeque<(PathBuf, Head)>>>,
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
            max_history_bytes: (cfg.max_history_mb as u64).saturating_mul(1024 * 1024),
            heads: Default::default(),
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
        let mut remaining = MAX_STORED_NODE_BYTES;
        self.read_node(scope, response_id, &mut remaining)
    }

    pub fn remember(&self, scope: &str, id: &str, head: Head) {
        // Only routing metadata. Larger instructions always use the disk path.
        if head.instructions.as_ref().is_some_and(|s| s.len() > 16384) {
            return;
        }
        if let Ok(path) = self.item_path(scope, id) {
            let mut heads = self.heads.lock().unwrap();
            if heads.len() >= 64 {
                heads.pop_front();
            }
            heads.push_back((path, head));
        }
    }

    pub fn head(&self, scope: &str, id: &str) -> Option<Head> {
        let path = self.item_path(scope, id).ok()?;
        let head = self
            .heads
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|(p, _)| p == &path)?
            .1
            .clone();
        if (!self.ttl.is_zero() && unix_now().saturating_sub(head.oldest) > self.ttl.as_secs())
            || !path.is_file()
        {
            return None;
        }
        Some(head)
    }

    pub fn delete(&self, scope: &str, id: &str) -> Result<bool, GatewayError> {
        match fs::remove_file(self.item_path(scope, id)?) {
            Ok(()) => {
                self.heads.lock().unwrap().clear();
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(GatewayError::Internal(format!(
                "delete stored response: {e}"
            ))),
        }
    }

    pub fn read_node(
        &self,
        scope: &str,
        response_id: &str,
        remaining: &mut u64,
    ) -> Result<Option<StoredResponse>, GatewayError> {
        let path = self.item_path(scope, response_id)?;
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
        let limit = (*remaining).min(MAX_STORED_NODE_BYTES);
        let mut reader = BufReader::with_capacity(16 * 1024, decoder.take(limit + 1));
        let result = serde_json::from_reader(&mut reader);
        let consumed = limit + 1 - reader.get_ref().limit();
        if consumed > limit {
            return Err(GatewayError::PayloadTooLarge(
                "stored history exceeds byte budget".into(),
            ));
        }
        *remaining -= consumed;
        let stored: StoredResponse = result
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

        let write = || -> std::io::Result<()> {
            let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
            let mut compressor = zstd::stream::write::Encoder::new(&mut file, ZSTD_LEVEL)?;
            {
                let mut writer = BufWriter::with_capacity(16384, &mut compressor);
                serde_json::to_writer(&mut writer, record)?;
                writer.flush()?;
            }
            compressor.finish()?;
            file.persist(path)?;
            Ok(())
        };
        write().map_err(|e| GatewayError::Internal(format!("write response state: {e}")))
    }

    pub fn prune(&self) {
        const BATCH: usize = 512;
        let now = SystemTime::now();
        loop {
            let mut oldest = BinaryHeap::with_capacity(BATCH + 1);
            let mut total = 0u64;
            let Ok(dirs) = fs::read_dir(&self.root) else {
                return;
            };
            for scope in dirs.flatten() {
                let Ok(files) = fs::read_dir(scope.path()) else {
                    continue;
                };
                for entry in files.flatten() {
                    let path = entry.path();
                    if !entry.file_name().to_string_lossy().ends_with(".json.zst") {
                        continue;
                    }
                    let Ok(meta) = entry.metadata() else { continue };
                    if !meta.is_file() {
                        continue;
                    }
                    let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                    if !self.ttl.is_zero()
                        && now.duration_since(modified).unwrap_or_default() > self.ttl
                    {
                        if let Err(err) = fs::remove_file(&path) {
                            warn!("failed to prune response: {err}");
                        }
                        continue;
                    }
                    if self.max_disk_bytes > 0 {
                        total = total.saturating_add(meta.len());
                        oldest.push((modified, path, meta.len()));
                        if oldest.len() > BATCH {
                            oldest.pop();
                        }
                    }
                }
            }
            if total <= self.max_disk_bytes {
                return;
            }
            let before = total;
            for (_, path, size) in oldest.into_sorted_vec() {
                if total <= self.max_disk_bytes {
                    break;
                }
                if fs::remove_file(path).is_ok() {
                    total = total.saturating_sub(size);
                }
            }
            self.heads.lock().unwrap().clear();
            if total == before || total <= self.max_disk_bytes {
                return;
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
            ..Default::default()
        };
        let store = DiskResponseStore::new(&cfg).unwrap();
        let rec = StoredResponse {
            id: "resp_test_1".to_string(),
            parent_id: None,
            tools: None,
            response: Value::Null,
            warmup: false,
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
