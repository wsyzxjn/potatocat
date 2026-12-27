// Flush each SSE chunk immediately. Buffered whole-body compression holds back
// short deltas until the next block fills, which defeats token streaming.
use axum::{body::Body, extract::Request, middleware::Next, response::Response};
use flate2::write::GzEncoder;
use futures_util::StreamExt;
use http::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, VARY};
use std::io::{self, Write};

use crate::metrics;

enum Encoder {
    Gzip(GzEncoder<Vec<u8>>),
    Zstd(zstd::stream::write::Encoder<'static, Vec<u8>>),
}

impl Encoder {
    fn push(&mut self, chunk: &[u8]) -> io::Result<Vec<u8>> {
        macro_rules! flush {
            ($enc:expr) => {{
                $enc.write_all(chunk)?;
                $enc.flush()?;
                Ok(std::mem::take($enc.get_mut()))
            }};
        }
        match self {
            Self::Gzip(gz) => flush!(gz),
            Self::Zstd(z) => flush!(z),
        }
    }
    fn finish(self) -> io::Result<Vec<u8>> {
        match self {
            Self::Gzip(gz) => gz.finish(),
            Self::Zstd(z) => z.finish(),
        }
    }
}

pub async fn encode(req: Request, next: Next) -> Response {
    let accepts = req
        .headers()
        .get_all(ACCEPT_ENCODING)
        .iter()
        .filter_map(|h| h.to_str().ok())
        .flat_map(|s| s.split(','))
        .filter_map(|entry| {
            let mut parts = entry.trim().split(';');
            let codec = parts.next()?.trim();
            let weight = parts
                .next()
                .map_or(Some(1.0f32), |q| q.trim().strip_prefix("q=")?.parse().ok())?;
            (weight > 0.0 && weight <= 1.0 && matches!(codec, "gzip" | "zstd"))
                .then_some(((weight * 1000.0) as u16, codec == "zstd"))
        })
        .max();
    let mut res = next.run(req).await;
    if res.headers().contains_key(CONTENT_ENCODING)
        || !res.headers().get(CONTENT_TYPE).is_some_and(|v| {
            v.as_bytes().starts_with(b"text/event-stream")
                || v.as_bytes().starts_with(b"application/json")
        })
    {
        return res;
    }
    res.headers_mut()
        .append(VARY, "Accept-Encoding".parse().unwrap());
    if res
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|h| h.to_str().ok()?.parse::<usize>().ok())
        .is_some_and(|n| n < 512)
    {
        return res;
    }
    let Some((_, zstd)) = accepts else { return res };
    let mut encoder = if zstd {
        let Ok(enc) = zstd::stream::write::Encoder::new(Vec::new(), 1) else {
            return res;
        };
        Encoder::Zstd(enc)
    } else {
        Encoder::Gzip(GzEncoder::new(Vec::new(), flate2::Compression::fast()))
    };
    let (mut parts, body) = res.into_parts();
    parts.headers.remove(CONTENT_LENGTH);
    parts.headers.insert(
        CONTENT_ENCODING,
        if zstd { "zstd" } else { "gzip" }.parse().unwrap(),
    );
    let mut data = body.into_data_stream();
    let stream = async_stream::stream! {
        while let Some(item)=data.next().await{
            let buf=match item{Ok(buf)=>buf,Err(err)=>{yield Err(io::Error::other(err));return}};
            metrics::OUTPUT_BYTES.add(buf.len() as u64);
            let result=encoder.push(&buf);
            if let Ok(bytes)=&result {metrics::OUTPUT_WIRE_BYTES.add(bytes.len() as u64);}
            yield result;
        }
        let tail=encoder.finish();
        if let Ok(bytes)=&tail {metrics::OUTPUT_WIRE_BYTES.add(bytes.len() as u64);}
        yield tail;
    };
    Response::from_parts(parts, Body::from_stream(stream))
}
