use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use serde_json::{Value, json};

pub struct Counter(AtomicU64);
impl Counter {
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Relaxed);
    }
    pub fn inc(&self) {
        self.add(1);
    }
    pub fn elapsed(&self, since: Instant) {
        self.add(since.elapsed().as_micros() as u64);
    }
}

// Process totals only. No labels derived from prompts, keys or individual sessions.
macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        $(pub static $name: Counter = Counter(AtomicU64::new(0));)*
        pub fn snapshot() -> Value {
            Value::Object([ $((stringify!($name).to_ascii_lowercase(),json!($name.0.load(Relaxed)))),* ].into_iter().collect())
        }
    }
}
counters! {
    PTY_STARTS, PTY_START_US, PTY_REUSES, NATIVE_RESUMES, REAPED_EXPIRED, REAPED_RSS,
    REAPED_EXIT, EVICTIONS, DELTA_HITS, HISTORY_LOADS, HISTORY_BYTES, HISTORY_US,
    INPUT_BYTES, INPUT_WIRE_BYTES, OUTPUT_BYTES, OUTPUT_WIRE_BYTES, SAVED_INPUT_BYTES,
    FIRST_DELTAS, FIRST_DELTA_US, TLS_CONNECTS, TLS_CONNECT_US, UPSTREAM_REQUESTS,
    TAP_MESSAGES, TRANSCRIPT_MESSAGES, STORE_FAILURES, PARSE_BUSY,
}

static CHILDREN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
pub struct ChildRegistration(u32);
impl ChildRegistration {
    pub fn new(pid: u32) -> Self {
        CHILDREN.lock().unwrap().push(pid);
        Self(pid)
    }
}
impl Drop for ChildRegistration {
    fn drop(&mut self) {
        CHILDREN.lock().unwrap().retain(|&p| p != self.0);
    }
}
pub fn claude_rss_bytes() -> Option<u64> {
    let pids = CHILDREN.lock().unwrap().clone();
    if !cfg!(target_os = "linux") {
        return None;
    }
    Some(pids.into_iter().filter_map(rss_bytes).sum())
}

pub fn rss_bytes(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
        let pages = statm.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        return (page_size > 0).then(|| pages.saturating_mul(page_size as u64));
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

pub fn available_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = info
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?;
        return Some(kb / 1024);
    }
    #[cfg(not(target_os = "linux"))]
    None
}
