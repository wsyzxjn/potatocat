use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Once};
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpTool {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

impl From<&crate::ir::ToolDef> for McpTool {
    fn from(tool: &crate::ir::ToolDef) -> Self {
        Self {
            name: tool.name.clone(),
            description: tool.description.clone(),
            input_schema: tool.input_schema.clone(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct McpCallbackRequest {
    pub tool_call_id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct McpCallbackResponse {
    pub content: Value,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<McpTool>>,
}

#[derive(Debug, Deserialize)]
struct RpcRequest {
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

pub fn run_mcp_helper(
    socket_path: PathBuf,
    tools_path: PathBuf,
    listed_path: Option<PathBuf>,
) -> Result<(), String> {
    let mut raw_tools = String::new();
    fs::File::open(&tools_path)
        .and_then(|f| f.take(64 * 1024 * 1024).read_to_string(&mut raw_tools))
        .map_err(|err| format!("read tools {}: {err}", tools_path.display()))?;
    let initial_tools: Vec<McpTool> =
        serde_json::from_str(&raw_tools).map_err(|err| format!("parse tools json: {err}"))?;

    let tools_state = Arc::new(Mutex::new(initial_tools));
    let stdout_lock = Arc::new(Mutex::new(io::stdout()));
    let listed_once = Arc::new(Once::new());
    let socket_path = Arc::new(socket_path);
    let listed_path = Arc::new(listed_path);

    let calls = Arc::new(tokio::sync::Semaphore::new(16));
    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(64 * 1024, stdin.lock());
    let mut line = String::new();

    loop {
        line.clear();
        match (&mut reader).take(16 * 1024 * 1024).read_line(&mut line) {
            Ok(0) => break,
            Ok(_) if !line.ends_with('\n') => return Err("MCP line too large or truncated".into()),
            Ok(_) => {}
            Err(err) => return Err(format!("stdin read error: {err}")),
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<RpcRequest>(trimmed) else {
            continue;
        };
        let Some(req_id) = req.id else {
            continue;
        };

        let tools_state = tools_state.clone();
        let stdout_lock = stdout_lock.clone();
        let listed_once = listed_once.clone();
        let socket_path = socket_path.clone();
        let listed_path = listed_path.clone();

        let call = req.method == "tools/call";
        let permit = if call {
            let Ok(permit) = calls.clone().try_acquire_owned() else {
                write_json_line(
                    &stdout_lock,
                    &json!({"jsonrpc":"2.0","id":req_id,"error":{"code":-32000,"message":"too many active tool calls"}}),
                );
                continue;
            };
            Some(permit)
        } else {
            None
        };
        let handle = move || {
            let _permit = permit;
            let (result, rpc_err) = match req.method.as_str() {
                "initialize" => (
                    Some(json!({
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {"listChanged": true}},
                        "serverInfo": {"name": "potatocat", "version": "0.1.0"}
                    })),
                    None,
                ),
                "tools/list" => {
                    let list = tools_state.lock().unwrap().clone();
                    (Some(json!({"tools": list})), None)
                }
                "tools/call" => {
                    let name = req
                        .params
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let arguments = req
                        .params
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let tool_call_id = req
                        .params
                        .get("_meta")
                        .and_then(|meta| meta.get("claudecode/toolUseId"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));

                    let cb_req = McpCallbackRequest {
                        tool_call_id,
                        name,
                        arguments,
                    };
                    match invoke_socket(&socket_path, &cb_req) {
                        Ok(cb_res) => {
                            if let Some(tools) = cb_res.tools {
                                let mut guard = tools_state.lock().unwrap();
                                if *guard != tools {
                                    *guard = tools;
                                    drop(guard);
                                    write_json_line(
                                        &stdout_lock,
                                        &json!({
                                            "jsonrpc": "2.0",
                                            "method": "notifications/tools/list_changed"
                                        }),
                                    );
                                }
                            }
                            (
                                Some(json!({
                                    "content": cb_res.content,
                                    "isError": cb_res.is_error
                                })),
                                None,
                            )
                        }
                        Err(err) => (None, Some(json!({"code": -32000, "message": err}))),
                    }
                }
                _ => (
                    None,
                    Some(json!({"code": -32601, "message": "method not found"})),
                ),
            };

            let mut response = json!({"jsonrpc": "2.0", "id": req_id});
            if let Some(err) = rpc_err {
                response["error"] = err;
            } else if let Some(res) = result {
                response["result"] = res;
            }
            write_json_line(&stdout_lock, &response);

            if req.method == "tools/list"
                && let Some(ref path) = *listed_path
            {
                listed_once.call_once(|| {
                    let _ = fs::write(path, b"");
                });
            }
        };
        if call {
            thread::Builder::new()
                .spawn(handle)
                .map_err(|e| e.to_string())?;
        } else {
            handle();
        }
    }

    Ok(())
}

fn invoke_socket(
    socket_path: &PathBuf,
    req: &McpCallbackRequest,
) -> Result<McpCallbackResponse, String> {
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|err| format!("connect mcp socket {}: {err}", socket_path.display()))?;
    let mut line = serde_json::to_string(req).map_err(|err| format!("encode callback: {err}"))?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .map_err(|err| format!("write callback: {err}"))?;
    stream
        .flush()
        .map_err(|err| format!("flush callback: {err}"))?;

    let mut reader = BufReader::new(stream.take(64 * 1024 * 1024));
    let mut resp_line = String::new();
    reader
        .read_line(&mut resp_line)
        .map_err(|err| format!("read callback response: {err}"))?;
    serde_json::from_str::<McpCallbackResponse>(resp_line.trim())
        .map_err(|err| format!("parse callback response: {err}"))
}

fn write_json_line(stdout_lock: &Mutex<io::Stdout>, value: &Value) {
    if let Ok(mut out) = stdout_lock.lock() {
        let _ = serde_json::to_writer(&mut *out, value);
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    #[test]
    fn invoke_unix_socket_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("mcp.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let req: McpCallbackRequest = serde_json::from_str(line.trim()).unwrap();
            assert_eq!(req.name, "read_file");
            assert_eq!(req.tool_call_id, "call_123");

            let resp = McpCallbackResponse {
                content: json!([{"type": "text", "text": "file-content"}]),
                is_error: false,
                tools: None,
            };
            let mut writer = stream;
            let mut encoded = serde_json::to_string(&resp).unwrap();
            encoded.push('\n');
            writer.write_all(encoded.as_bytes()).unwrap();
        });

        let res = invoke_socket(
            &sock_path,
            &McpCallbackRequest {
                tool_call_id: "call_123".to_string(),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.txt"}),
            },
        )
        .unwrap();
        assert!(!res.is_error);
        assert_eq!(res.content[0]["text"], "file-content");
        server.join().unwrap();
    }
}
