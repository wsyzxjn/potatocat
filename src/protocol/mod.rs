pub mod anthropic;
pub mod chat;
mod options;
pub mod responses;
pub mod responses_ws;

use std::convert::Infallible;
use std::io::{self, BufReader, Read};

use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use flate2::read::GzDecoder;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::error::GatewayError;
use crate::ir::{ContentBlock, Message, Role};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Anthropic,
    Chat,
    Responses,
}

fn push_instruction(
    system: &mut Vec<String>,
    messages: &mut Vec<Message>,
    role: &str,
    blocks: Vec<ContentBlock>,
    replied: bool,
) {
    if replied {
        if !blocks.is_empty() {
            let role = if role == "developer" {
                Role::Developer
            } else {
                Role::System
            };
            messages.push(Message {
                role,
                content: blocks,
            });
        }
    } else {
        for block in blocks {
            if let ContentBlock::Text { text } = block
                && !text.trim().is_empty()
            {
                system.push(text);
            }
        }
    }
}

fn openai_tool_output(value: Option<Value>) -> Vec<ContentBlock> {
    match value {
        Some(other) if !other.is_array() && !other.is_string() && !other.is_null() => {
            vec![ContentBlock::Text {
                text: other.to_string(),
            }]
        }
        _ => openai_content(value),
    }
}

fn openai_content(value: Option<Value>) -> Vec<ContentBlock> {
    match value {
        Some(Value::String(text)) => vec![ContentBlock::Text { text }],
        Some(Value::Array(parts)) => parts
            .into_iter()
            .filter_map(|mut part| match part.get("type").and_then(Value::as_str) {
                Some("input_text" | "output_text" | "text") | None => {
                    let Value::String(text) = part.get_mut("text")?.take() else {
                        return None;
                    };
                    Some(ContentBlock::Text { text })
                }
                Some("input_image" | "image_url") => {
                    let image = part.get_mut("image_url")?;
                    let url = if image.is_object() {
                        image.get_mut("url")?
                    } else {
                        image
                    };
                    let Value::String(url) = url.take() else {
                        return None;
                    };
                    let (media_type, data) = parse_data_uri(url)?;
                    Some(ContentBlock::Image {
                        media_type,
                        data: data.into(),
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_data_uri(mut uri: String) -> Option<(String, String)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    let media_type = meta.trim_end_matches(";base64").trim();
    if media_type.is_empty() || data.is_empty() {
        return None;
    }
    let media_type = media_type.to_owned();
    // Keep the large base64 allocation when removing the short data URL header.
    uri.drain(..uri.len() - data.len());
    Some((media_type, uri))
}

// Stop polling the backend even if it is silent when the HTTP body is dropped.
fn render_sse<F>(render: impl FnOnce(mpsc::Sender<Result<Event, Infallible>>) -> F) -> Response
where
    F: Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::channel(64);
    let task = render(tx.clone());
    tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = tx.closed() => {}
            _ = task => {}
        }
    });
    Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
pub fn decode_body(
    headers: &HeaderMap,
    raw: Bytes,
    max_body_bytes: usize,
) -> Result<Vec<u8>, GatewayError> {
    crate::metrics::INPUT_WIRE_BYTES.add(raw.len() as u64);
    let encoding = headers
        .get("content-encoding")
        .and_then(|val| val.to_str().ok())
        .map(|val| val.trim().to_ascii_lowercase())
        .unwrap_or_default();

    match encoding.as_str() {
        "" | "identity" => {
            if raw.len() > max_body_bytes {
                return Err(GatewayError::PayloadTooLarge(format!(
                    "request body exceeds {max_body_bytes} bytes"
                )));
            }
            Ok(raw.to_vec())
        }
        "zstd" => {
            let decoder = zstd::stream::read::Decoder::new(raw.as_ref())
                .map_err(|err| GatewayError::BadRequest(format!("invalid zstd body: {err}")))?;
            read_bounded(decoder, max_body_bytes, "zstd")
        }
        "gzip" | "x-gzip" => {
            let decoder = GzDecoder::new(raw.as_ref());
            read_bounded(decoder, max_body_bytes, "gzip")
        }
        other => Err(GatewayError::BadRequest(format!(
            "unsupported content-encoding: {other}"
        ))),
    }
}

struct BoundedReader<R> {
    inner: R,
    remaining: usize,
    exceeded: bool,
}

impl<R: Read> BoundedReader<R> {
    fn new(inner: R, max_bytes: usize) -> Self {
        Self {
            inner,
            remaining: max_bytes,
            exceeded: false,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            let mut probe = [0u8; 1];
            match self.inner.read(&mut probe)? {
                0 => return Ok(0),
                _ => {
                    self.exceeded = true;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "decompressed body exceeds limit",
                    ));
                }
            }
        }
        let cap = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..cap])?;
        self.remaining -= n;
        Ok(n)
    }
}

fn decode_json_reader<R: Read>(
    reader: R,
    max_body_bytes: usize,
    label: &str,
) -> Result<Value, GatewayError> {
    let mut limited =
        BufReader::with_capacity(16 * 1024, BoundedReader::new(reader, max_body_bytes));
    match serde_json::from_reader(&mut limited) {
        Ok(val) => {
            crate::metrics::INPUT_BYTES.add((max_body_bytes - limited.get_ref().remaining) as u64);
            if limited.get_ref().exceeded {
                return Err(GatewayError::PayloadTooLarge(format!(
                    "decompressed {label} body exceeds {max_body_bytes} bytes"
                )));
            }
            Ok(val)
        }
        Err(err) => {
            if limited.get_ref().exceeded {
                return Err(GatewayError::PayloadTooLarge(format!(
                    "decompressed {label} body exceeds {max_body_bytes} bytes"
                )));
            }
            Err(GatewayError::BadRequest(format!(
                "invalid {label} JSON body: {err}"
            )))
        }
    }
}

pub fn decode_zstd_json(raw: &[u8], max_body_bytes: usize) -> Result<Value, GatewayError> {
    let decoder = zstd::stream::read::Decoder::new(raw)
        .map_err(|err| GatewayError::BadRequest(format!("invalid zstd frame: {err}")))?;
    decode_json_reader(decoder, max_body_bytes, "zstd")
}

pub fn decode_json_body(
    headers: &HeaderMap,
    raw: Bytes,
    max_body_bytes: usize,
) -> Result<Value, GatewayError> {
    crate::metrics::INPUT_WIRE_BYTES.add(raw.len() as u64);
    let encoding = headers
        .get("content-encoding")
        .and_then(|val| val.to_str().ok())
        .map(|val| val.trim().to_ascii_lowercase())
        .unwrap_or_default();

    match encoding.as_str() {
        "" | "identity" => {
            if raw.len() > max_body_bytes {
                return Err(GatewayError::PayloadTooLarge(format!(
                    "request body exceeds {max_body_bytes} bytes"
                )));
            }
            crate::metrics::INPUT_BYTES.add(raw.len() as u64);
            serde_json::from_slice(&raw)
                .map_err(|err| GatewayError::BadRequest(format!("invalid JSON body: {err}")))
        }
        "zstd" => {
            let decoder = zstd::stream::read::Decoder::new(raw.as_ref())
                .map_err(|err| GatewayError::BadRequest(format!("invalid zstd body: {err}")))?;
            decode_json_reader(decoder, max_body_bytes, "zstd")
        }
        "gzip" | "x-gzip" => {
            let decoder = GzDecoder::new(raw.as_ref());
            decode_json_reader(decoder, max_body_bytes, "gzip")
        }
        other => Err(GatewayError::BadRequest(format!(
            "unsupported content-encoding: {other}"
        ))),
    }
}

#[cfg(test)]
fn read_bounded<R: Read>(
    reader: R,
    max_body_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, GatewayError> {
    let limit = (max_body_bytes as u64).saturating_add(1);
    let mut out = Vec::new();
    reader
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|err| GatewayError::BadRequest(format!("failed to decode {label} body: {err}")))?;
    if out.len() > max_body_bytes {
        return Err(GatewayError::PayloadTooLarge(format!(
            "decompressed {label} body exceeds {max_body_bytes} bytes"
        )));
    }
    Ok(out)
}

pub fn extract_session_header(headers: &HeaderMap) -> Option<String> {
    for name in [
        "x-potatocat-session",
        "x-magpie-session",
        "x-session-id",
        "session_id",
    ] {
        if let Some(val) = headers.get(name).and_then(|hdr| hdr.to_str().ok()) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn chat_and_messages_keep_mid_turn_instructions_out_of_the_startup_prompt() {
        let tail = serde_json::json!([
            {"role":"user","content":"request"},
            {"role":"assistant","content":"answer"},
            {"role":"developer","content":"context changed"},
            {"role":"system","content":"new notice"},
            {"role":"user","content":"continue"}
        ]);
        let mut chat_messages = tail.clone();
        chat_messages.as_array_mut().unwrap().insert(
            0,
            serde_json::json!({"role":"developer","content":"initial"}),
        );
        let chat = chat::parse_request_value(
            serde_json::json!({"model":"claude-test", "messages":chat_messages}),
            "key".into(),
            None,
        )
        .unwrap();
        let messages = anthropic::parse_request_value(
            serde_json::json!({"model":"claude-test", "system":"initial","messages":tail}),
            "key".into(),
            None,
        )
        .unwrap();
        for req in [chat, messages] {
            assert_eq!(req.system, ["initial"]);
            assert_eq!(
                req.messages.iter().map(|m| m.role).collect::<Vec<_>>(),
                [
                    Role::User,
                    Role::Assistant,
                    Role::Developer,
                    Role::System,
                    Role::User
                ]
            );
        }
    }

    #[test]
    fn chat_tool_outputs_retain_interleaved_images() {
        let req = chat::parse_request_value(
            serde_json::json!({
                "model": "claude-test", "messages": [{"role":"tool","tool_call_id":"t","content":[
                    {"type":"text","text":"first"},
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,YWJj"}},
                    {"type":"text","text":"last"}
                ]}]
            }),
            "key".into(),
            None,
        )
        .unwrap();
        let ContentBlock::ToolResult { content, .. } = &req.messages[0].content[0] else {
            panic!("expected tool output")
        };
        assert!(matches!(&content[..], [
            ContentBlock::Text {text: first}, ContentBlock::Image {data, ..}, ContentBlock::Text {text: last}
        ] if first == "first" && data.as_str() == "YWJj" && last == "last" ));
    }

    #[test]
    fn decodes_zstd_and_gzip() {
        let payload =
            br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"hello"}]}"#;

        let zstd_bytes = zstd::stream::encode_all(payload.as_slice(), 3).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("content-encoding", HeaderValue::from_static("zstd"));
        let decoded = decode_body(&headers, Bytes::from(zstd_bytes), 1024 * 1024).unwrap();
        assert_eq!(decoded, payload);

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(payload).unwrap();
        let gz_bytes = gz.finish().unwrap();
        headers.insert("content-encoding", HeaderValue::from_static("gzip"));
        let decoded_gz = decode_body(&headers, Bytes::from(gz_bytes), 1024 * 1024).unwrap();
        assert_eq!(decoded_gz, payload);
    }

    #[test]
    fn rejects_zstd_bomb_over_limit() {
        let big = vec![b'a'; 4096];
        let zstd_bytes = zstd::stream::encode_all(big.as_slice(), 3).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("content-encoding", HeaderValue::from_static("zstd"));
        let err = decode_body(&headers, Bytes::from(zstd_bytes), 512).unwrap_err();
        assert!(matches!(err, GatewayError::PayloadTooLarge(_)));

        let big_json = format!("{{\"input\":\"{}\"}}", "a".repeat(4096));
        let zstd_json = zstd::stream::encode_all(big_json.as_bytes(), 3).unwrap();
        let err2 = decode_json_body(&headers, Bytes::from(zstd_json), 512).unwrap_err();
        assert!(matches!(err2, GatewayError::PayloadTooLarge(_)));

        let small_json = br#"{"type":"response.create","model":"claude-opus-4-6","input":"hi"}"#;
        let zstd_small = zstd::stream::encode_all(small_json.as_slice(), 3).unwrap();
        let val = decode_zstd_json(&zstd_small, 1024).unwrap();
        assert_eq!(val["type"], "response.create");
        assert_eq!(val["input"], "hi");
    }
}
