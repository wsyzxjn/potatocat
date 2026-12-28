use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use crate::metrics;
use base64::Engine;
use brotli_decompressor::DecompressorWriter;
use bytes::Bytes;
use flate2::write::GzDecoder;
use http::header::{CONTENT_ENCODING, CONTENT_TYPE, HOST, HeaderName};
use http::{Method, Request, Response, StatusCode, Uri};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::client::legacy::{
    Client,
    connect::{Connected, Connection},
};
use hyper_util::rt::TokioTimer;
use hyper_util::rt::{TokioExecutor, TokioIo};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    KeyPair, KeyUsagePurpose,
};
use rustls::ServerConfig;
use rustls::pki_types::PrivateKeyDer;
#[cfg(not(feature = "boring-tls"))]
use rustls::pki_types::ServerName;
#[cfg(not(feature = "boring-tls"))]
use rustls::{ClientConfig, RootCertStore};
use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;
#[cfg(not(feature = "boring-tls"))]
use tokio_rustls::TlsConnector;
use tracing::{debug, warn};

use crate::backend::claude_code::usage::UsageTracker;

#[cfg(feature = "boring-tls")]
const CLAUDE_TLS12_CIPHERS: &str = concat!(
    "ECDHE-RSA-AES128-GCM-SHA256:",
    "ECDHE-ECDSA-AES128-GCM-SHA256:",
    "ECDHE-RSA-AES256-GCM-SHA384:",
    "ECDHE-ECDSA-AES256-GCM-SHA384:",
    "ECDHE-RSA-AES128-SHA256:",
    "ECDHE-ECDSA-CHACHA20-POLY1305:",
    "ECDHE-RSA-CHACHA20-POLY1305:",
    "ECDHE-ECDSA-AES128-SHA:",
    "ECDHE-RSA-AES128-SHA:",
    "ECDHE-ECDSA-AES256-SHA:",
    "ECDHE-RSA-AES256-SHA:",
    "AES128-GCM-SHA256:",
    "AES256-GCM-SHA384:",
    "AES128-SHA:",
    "AES256-SHA"
);

#[cfg(feature = "boring-tls")]
const CLAUDE_CURVES: &str = "X25519MLKEM768:X25519:P-256:P-384";

#[cfg(feature = "boring-tls")]
const CLAUDE_SIGALGS: &str = concat!(
    "mldsa65:mldsa87:mldsa44:",
    "ecdsa_secp256r1_sha256:rsa_pss_rsae_sha256:rsa_pkcs1_sha256:",
    "ecdsa_secp384r1_sha384:rsa_pss_rsae_sha384:rsa_pkcs1_sha384:",
    "rsa_pss_rsae_sha512:rsa_pkcs1_sha512:",
    "ed25519:ecdsa_secp521r1_sha512:rsa_pkcs1_sha1"
);

#[cfg(feature = "boring-tls")]
#[derive(Clone)]
pub(crate) struct OutboundTlsClient {
    connector: Arc<boring::ssl::SslConnector>,
}

#[cfg(feature = "boring-tls")]
pub(crate) type OutboundTlsStream = tokio_boring::SslStream<TcpStream>;

#[cfg(not(feature = "boring-tls"))]
#[derive(Clone)]
pub(crate) struct OutboundTlsClient {
    config: Arc<ClientConfig>,
}

#[cfg(not(feature = "boring-tls"))]
pub(crate) type OutboundTlsStream = tokio_rustls::client::TlsStream<TcpStream>;

impl OutboundTlsClient {
    #[cfg(feature = "boring-tls")]
    pub(crate) async fn connect(
        &self,
        host: &str,
        tcp: TcpStream,
    ) -> Result<(OutboundTlsStream, bool), String> {
        let cfg = self
            .connector
            .configure()
            .map_err(|err| format!("boring configure: {err}"))?;
        let tls = tokio_boring::connect(cfg, host, tcp)
            .await
            .map_err(|err| format!("upstream boring TLS connect {host}: {err}"))?;
        let is_h2 = tls
            .ssl()
            .selected_alpn_protocol()
            .map(|proto| proto == b"h2")
            .unwrap_or(false);
        Ok((tls, is_h2))
    }

    #[cfg(not(feature = "boring-tls"))]
    pub(crate) async fn connect(
        &self,
        host: &str,
        tcp: TcpStream,
    ) -> Result<(OutboundTlsStream, bool), String> {
        let server_name = ServerName::try_from(host.to_string())
            .map_err(|err| format!("invalid SNI {host}: {err}"))?;
        let tls = TlsConnector::from(self.config.clone())
            .connect(server_name, tcp)
            .await
            .map_err(|err| format!("upstream rustls connect {host}: {err}"))?;
        let is_h2 = tls
            .get_ref()
            .1
            .alpn_protocol()
            .map(|proto| proto == b"h2")
            .unwrap_or(false);
        Ok((tls, is_h2))
    }
}

pub const PROXY_CA_DIR_PREFIX: &str = "potatocat-proxy-ca-";
const DEFAULT_INTERCEPT_HOST: &str = "api.anthropic.com";
const DEFAULT_INTERCEPT_PORT: u16 = 443;
const MAX_CONNECT_HEADER_BYTES: usize = 16 * 1024;
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
pub enum TapMessage {
    Open { stream_id: i64 },
    Event { stream_id: i64, event: Value },
    End { stream_id: i64 },
}

struct SessionEntry {
    nonce: String,
    tx: mpsc::Sender<TapMessage>,
}

pub struct TapRegistration {
    session_id: String,
    sessions: Arc<Mutex<HashMap<String, SessionEntry>>>,
}

impl Drop for TapRegistration {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.sessions.lock() {
            guard.remove(&self.session_id);
        }
    }
}

#[derive(Clone)]
struct ProxyShared {
    intercept_host: String,
    intercept_port: u16,
    upstream_proxy: Option<UpstreamProxy>,
    server_tls: Arc<ServerConfig>,
    client: Client<Connector, Incoming>,
    sessions: Arc<Mutex<HashMap<String, SessionEntry>>>,
    next_stream_id: Arc<AtomicI64>,
    usage: Arc<UsageTracker>,
}

#[derive(Clone)]
pub(crate) struct UpstreamProxy {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) auth_header: Option<String>,
}

// Hyper owns connection lifetime, HTTP/1 idle reuse and HTTP/2 multiplexing.
// The connector keeps the configured CONNECT hop and TLS implementation intact.
#[derive(Clone)]
struct Connector {
    tls: OutboundTlsClient,
    proxy: Option<UpstreamProxy>,
    upstream: Option<SocketAddr>,
}
struct Transport(OutboundTlsStream, bool);
impl Connection for Transport {
    fn connected(&self) -> Connected {
        let conn = Connected::new();
        if self.1 { conn.negotiated_h2() } else { conn }
    }
}
impl AsyncRead for Transport {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}
impl AsyncWrite for Transport {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}
impl tower::Service<Uri> for Connector {
    type Response = TokioIo<Transport>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<Self::Response>> + Send>>;
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn call(&mut self, uri: Uri) -> Self::Future {
        let config = self.clone();
        Box::pin(async move {
            let host = uri
                .host()
                .ok_or_else(|| io::Error::other("missing upstream host"))?;
            let start = Instant::now();
            let tcp = connect_upstream(
                host,
                uri.port_u16().unwrap_or(443),
                config.upstream,
                config.proxy.as_ref(),
            )
            .await
            .map_err(io::Error::other)?;
            let (stream, h2) = config
                .tls
                .connect(host, tcp)
                .await
                .map_err(io::Error::other)?;
            metrics::TLS_CONNECTS.inc();
            metrics::TLS_CONNECT_US.elapsed(start);
            Ok(TokioIo::new(Transport(stream, h2)))
        })
    }
}

pub struct TapProxy {
    addr: SocketAddr,
    ca_dir: PathBuf,
    ca_pem_path: PathBuf,
    sessions: Arc<Mutex<HashMap<String, SessionEntry>>>,
    accept_task: JoinHandle<()>,
}

impl TapProxy {
    pub async fn start(usage: Arc<UsageTracker>) -> Result<Arc<Self>, String> {
        let client_tls = build_default_client_tls()?;
        let upstream_proxy = detect_host_https_proxy();
        Self::start_inner(
            DEFAULT_INTERCEPT_HOST.to_string(),
            DEFAULT_INTERCEPT_PORT,
            None,
            upstream_proxy,
            client_tls,
            usage,
        )
        .await
    }

    async fn start_inner(
        intercept_host: String,
        intercept_port: u16,
        upstream_override: Option<SocketAddr>,
        upstream_proxy: Option<UpstreamProxy>,
        client_tls: OutboundTlsClient,
        usage: Arc<UsageTracker>,
    ) -> Result<Arc<Self>, String> {
        let (ca_pem, server_tls) = generate_ephemeral_tls(&intercept_host)?;

        let ca_dir = std::env::temp_dir().join(format!(
            "{}{}-{}",
            PROXY_CA_DIR_PREFIX,
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&ca_dir)
            .map_err(|err| format!("create proxy CA dir {}: {err}", ca_dir.display()))?;
        let _ = fs::set_permissions(&ca_dir, fs::Permissions::from_mode(0o700));

        let ca_pem_path = ca_dir.join("ca.pem");
        fs::write(&ca_pem_path, ca_pem.as_bytes())
            .map_err(|err| format!("write proxy CA cert {}: {err}", ca_pem_path.display()))?;
        let _ = fs::set_permissions(&ca_pem_path, fs::Permissions::from_mode(0o600));

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|err| format!("bind tap proxy: {err}"))?;
        let addr = listener
            .local_addr()
            .map_err(|err| format!("proxy local_addr: {err}"))?;

        let sessions: Arc<Mutex<HashMap<String, SessionEntry>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let client = Client::builder(TokioExecutor::new())
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(2)
            .http1_preserve_header_case(true)
            .build(Connector {
                tls: client_tls,
                proxy: upstream_proxy.clone(),
                upstream: upstream_override,
            });
        let shared = ProxyShared {
            intercept_host,
            intercept_port,
            upstream_proxy,
            server_tls,
            client,
            sessions: sessions.clone(),
            next_stream_id: Arc::new(AtomicI64::new(1)),
            usage,
        };

        let accept_task = tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let shared_ref = shared.clone();
                        tokio::spawn(async move {
                            if let Err(err) = handle_client(stream, shared_ref).await {
                                debug!("tap proxy connection ended: {err}");
                            }
                        });
                    }
                    Err(err) => {
                        warn!("tap proxy accept error: {err}");
                        break;
                    }
                }
            }
        });

        Ok(Arc::new(Self {
            addr,
            ca_dir,
            ca_pem_path,
            sessions,
            accept_task,
        }))
    }

    pub fn register_session(
        &self,
        session_id: &str,
    ) -> (
        TapRegistration,
        mpsc::Receiver<TapMessage>,
        Vec<(String, String)>,
    ) {
        let nonce = uuid::Uuid::new_v4().simple().to_string();
        let (tx, rx) = mpsc::channel(64);
        if let Ok(mut guard) = self.sessions.lock() {
            guard.insert(
                session_id.to_string(),
                SessionEntry {
                    nonce: nonce.clone(),
                    tx,
                },
            );
        }
        let proxy_url = format!("http://{session_id}:{nonce}@127.0.0.1:{}", self.addr.port());
        let env = vec![
            ("HTTPS_PROXY".to_string(), proxy_url.clone()),
            ("HTTP_PROXY".to_string(), proxy_url),
            (
                "NO_PROXY".to_string(),
                "127.0.0.1,localhost,::1".to_string(),
            ),
            (
                "NODE_EXTRA_CA_CERTS".to_string(),
                self.ca_pem_path.to_string_lossy().into_owned(),
            ),
        ];
        let reg = TapRegistration {
            session_id: session_id.to_string(),
            sessions: self.sessions.clone(),
        };
        (reg, rx, env)
    }

    #[cfg(test)]
    pub(super) fn session_sender(&self, session_id: &str) -> mpsc::Sender<TapMessage> {
        self.sessions.lock().unwrap()[session_id].tx.clone()
    }

    #[cfg(test)]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    #[cfg(test)]
    pub fn ca_pem_path(&self) -> &Path {
        &self.ca_pem_path
    }
}

impl Drop for TapProxy {
    fn drop(&mut self) {
        self.accept_task.abort();
        let _ = fs::remove_dir_all(&self.ca_dir);
    }
}

#[allow(deprecated)]
fn tls_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn der_to_pem_cert(der: &[u8]) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(der);
    let mut out = String::from("-----BEGIN CERTIFICATE-----\n");
    for chunk in encoded.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(chunk).unwrap_or(""));
        out.push('\n');
    }
    out.push_str("-----END CERTIFICATE-----\n");
    out
}

#[cfg(feature = "boring-tls")]
fn configure_claude_boring_builder(
    builder: &mut boring::ssl::SslConnectorBuilder,
) -> Result<(), String> {
    use boring::ssl::SslVersion;
    builder
        .set_min_proto_version(Some(SslVersion::TLS1_2))
        .map_err(|err| format!("boring min_proto_version: {err}"))?;
    builder
        .set_max_proto_version(Some(SslVersion::TLS1_3))
        .map_err(|err| format!("boring max_proto_version: {err}"))?;
    builder.set_grease_enabled(false);
    builder
        .set_alpn_protos(b"\x02h2\x08http/1.1")
        .map_err(|err| format!("boring alpn: {err}"))?;
    builder
        .set_cipher_list(CLAUDE_TLS12_CIPHERS)
        .map_err(|err| format!("boring cipher_list: {err}"))?;
    builder
        .set_curves_list(CLAUDE_CURVES)
        .map_err(|err| format!("boring curves_list: {err}"))?;
    builder
        .set_sigalgs_list(CLAUDE_SIGALGS)
        .map_err(|err| format!("boring sigalgs_list: {err}"))?;
    Ok(())
}

#[cfg(feature = "boring-tls")]
pub(crate) fn build_default_client_tls() -> Result<OutboundTlsClient, String> {
    use boring::ssl::{SslConnector, SslMethod};
    use boring::x509::X509;

    let mut builder =
        SslConnector::builder(SslMethod::tls()).map_err(|err| format!("boring builder: {err}"))?;
    configure_claude_boring_builder(&mut builder)?;
    let store = builder.cert_store_mut();
    for der in webpki_root_certs::TLS_SERVER_ROOT_CERTS {
        if let Ok(cert) = X509::from_der(der.as_ref()) {
            let _ = store.add_cert(cert);
        }
    }
    Ok(OutboundTlsClient {
        connector: Arc::new(builder.build()),
    })
}

#[cfg(not(feature = "boring-tls"))]
pub(crate) fn build_default_client_tls() -> Result<OutboundTlsClient, String> {
    let provider = tls_provider();
    let roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let mut cfg = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| format!("client tls versions: {err}"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(OutboundTlsClient {
        config: Arc::new(cfg),
    })
}

fn generate_ephemeral_tls(leaf_host: &str) -> Result<(String, Arc<ServerConfig>), String> {
    let ca_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)
        .map_err(|err| format!("generate CA key: {err}"))?;
    let mut ca_params = CertificateParams::default();
    let mut ca_dn = DistinguishedName::new();
    ca_dn.push(DnType::CommonName, "Potatocat Local Tap CA");
    ca_params.distinguished_name = ca_dn;
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let ca_cert = ca_params
        .self_signed(&ca_key)
        .map_err(|err| format!("self-sign CA: {err}"))?;

    let leaf_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)
        .map_err(|err| format!("generate leaf key: {err}"))?;
    let mut leaf_params = CertificateParams::new(vec![leaf_host.to_string()])
        .map_err(|err| format!("leaf cert params: {err}"))?;
    let mut leaf_dn = DistinguishedName::new();
    leaf_dn.push(DnType::CommonName, leaf_host);
    leaf_params.distinguished_name = leaf_dn;
    leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let leaf_cert = leaf_params
        .signed_by(&leaf_key, &ca_cert, &ca_key)
        .map_err(|err| format!("sign leaf cert: {err}"))?;

    let provider = tls_provider();
    let mut server_cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| format!("server tls versions: {err}"))?
        .with_no_client_auth()
        .with_single_cert(
            vec![leaf_cert.der().clone(), ca_cert.der().clone()],
            PrivateKeyDer::Pkcs8(leaf_key.serialize_der().into()),
        )
        .map_err(|err| format!("server tls cert: {err}"))?;
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok((
        der_to_pem_cert(ca_cert.der().as_ref()),
        Arc::new(server_cfg),
    ))
}

pub(crate) fn detect_host_https_proxy() -> Option<UpstreamProxy> {
    let raw = std::env::var("HTTPS_PROXY")
        .or_else(|_| std::env::var("https_proxy"))
        .ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next().unwrap_or("");
    let (creds, host_port) = match authority.rsplit_once('@') {
        Some((user_pass, hp)) => (Some(user_pass), hp),
        None => (None, authority),
    };
    let (host, port) = split_host_port(host_port, 8080)?;
    let auth_header = creds.map(|val| {
        format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(val.as_bytes())
        )
    });
    Some(UpstreamProxy {
        host,
        port,
        auth_header,
    })
}

fn split_host_port(authority: &str, default_port: u16) -> Option<(String, u16)> {
    let trimmed = authority.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (host, after) = rest.split_once(']')?;
        let port = match after.strip_prefix(':') {
            Some(port_str) => port_str.parse::<u16>().ok()?,
            None => default_port,
        };
        return Some((host.to_string(), port));
    }
    match trimmed.rsplit_once(':') {
        Some((host, port_str)) if !host.is_empty() => {
            let port = port_str.parse::<u16>().ok()?;
            Some((host.to_string(), port))
        }
        _ => Some((trimmed.to_string(), default_port)),
    }
}

async fn handle_client(mut client: TcpStream, shared: ProxyShared) -> Result<(), String> {
    let mut header_buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        let count = client
            .read(&mut chunk)
            .await
            .map_err(|err| format!("read CONNECT: {err}"))?;
        if count == 0 {
            return Ok(());
        }
        header_buf.extend_from_slice(&chunk[..count]);
        if let Some(pos) = find_header_end(&header_buf) {
            break pos;
        }
        if header_buf.len() > MAX_CONNECT_HEADER_BYTES {
            let _ = client
                .write_all(
                    b"HTTP/1.1 431 Request Header Fields Too Large\r\nConnection: close\r\n\r\n",
                )
                .await;
            return Err("CONNECT header too large".to_string());
        }
    };

    let head_str = std::str::from_utf8(&header_buf[..header_end])
        .map_err(|_| "invalid UTF-8 in CONNECT header".to_string())?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    if !method.eq_ignore_ascii_case("CONNECT") {
        let _ = client
            .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n")
            .await;
        return Err(format!("unsupported proxy method: {method}"));
    }

    let mut proxy_auth: Option<&str> = None;
    for line in lines {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("proxy-authorization")
        {
            proxy_auth = Some(val.trim());
            break;
        }
    }

    let Some(session_tx) = verify_proxy_auth(proxy_auth, &shared.sessions) else {
        let _ = client
            .write_all(
                b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"potatocat\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await;
        return Err("proxy auth rejected".to_string());
    };

    let Some((host, port)) = split_host_port(target, 443) else {
        let _ = client
            .write_all(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
            .await;
        return Err(format!("invalid CONNECT target: {target}"));
    };

    let _ = client.set_nodelay(true);
    client
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .await
        .map_err(|err| format!("write 200 CONNECT: {err}"))?;

    let leftover = if header_buf.len() > header_end {
        header_buf[header_end..].to_vec()
    } else {
        Vec::new()
    };

    let should_intercept =
        host.eq_ignore_ascii_case(&shared.intercept_host) && port == shared.intercept_port;
    if !should_intercept {
        let mut upstream =
            connect_upstream(&host, port, None, shared.upstream_proxy.as_ref()).await?;
        if !leftover.is_empty() {
            upstream
                .write_all(&leftover)
                .await
                .map_err(|err| format!("write leftover passthrough: {err}"))?;
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
        return Ok(());
    }

    if !leftover.is_empty() {
        return Err("unexpected early bytes after CONNECT".to_string());
    }

    let acceptor = TlsAcceptor::from(shared.server_tls.clone());
    let tls_stream = acceptor
        .accept(client)
        .await
        .map_err(|err| format!("server TLS handshake failed: {err}"))?;

    let shared_for_svc = shared.clone();
    let host_owned = host.clone();
    let svc = service_fn(move |req: Request<Incoming>| {
        let shared_inner = shared_for_svc.clone();
        let tx_inner = session_tx.clone();
        let host_inner = host_owned.clone();
        async move {
            match forward_intercepted(req, &host_inner, port, &shared_inner, tx_inner).await {
                Ok(resp) => Ok::<Response<BoxBody<Bytes, hyper::Error>>, hyper::Error>(resp),
                Err(err) => {
                    warn!("tap proxy upstream forward error: {err}");
                    let body = Full::new(Bytes::from(format!("upstream error: {err}")))
                        .map_err(|never| match never {})
                        .boxed();
                    Ok(Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .body(body)
                        .unwrap())
                }
            }
        }
    });

    hyper::server::conn::http1::Builder::new()
        .preserve_header_case(true)
        .serve_connection(TokioIo::new(tls_stream), svc)
        .await
        .map_err(|err| format!("serve http1 over tls: {err}"))?;
    Ok(())
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

fn verify_proxy_auth(
    header: Option<&str>,
    sessions: &Arc<Mutex<HashMap<String, SessionEntry>>>,
) -> Option<mpsc::Sender<TapMessage>> {
    let raw = header?;
    let encoded = raw
        .strip_prefix("Basic ")
        .or_else(|| raw.strip_prefix("basic "))?
        .trim();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()?;
    let text = std::str::from_utf8(&decoded).ok()?;
    let (session_id, nonce) = text.split_once(':')?;
    let guard = sessions.lock().ok()?;
    let entry = guard.get(session_id)?;
    if entry.nonce == nonce {
        Some(entry.tx.clone())
    } else {
        None
    }
}

pub(crate) async fn connect_upstream(
    host: &str,
    port: u16,
    addr_override: Option<SocketAddr>,
    upstream_proxy: Option<&UpstreamProxy>,
) -> Result<TcpStream, String> {
    if let Some(addr) = addr_override {
        let stream = TcpStream::connect(addr)
            .await
            .map_err(|err| format!("connect override {addr}: {err}"))?;
        let _ = stream.set_nodelay(true);
        return Ok(stream);
    }
    if let Some(proxy) = upstream_proxy {
        let mut stream = TcpStream::connect((proxy.host.as_str(), proxy.port))
            .await
            .map_err(|err| format!("connect host proxy {}:{}: {err}", proxy.host, proxy.port))?;
        let _ = stream.set_nodelay(true);
        let mut req = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n");
        if let Some(ref auth) = proxy.auth_header {
            req.push_str(&format!("Proxy-Authorization: {auth}\r\n"));
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|err| format!("write host proxy CONNECT: {err}"))?;
        let mut resp_buf = Vec::with_capacity(512);
        let mut byte = [0u8; 256];
        loop {
            let n = stream
                .read(&mut byte)
                .await
                .map_err(|err| format!("read host proxy CONNECT: {err}"))?;
            if n == 0 {
                return Err("host proxy closed during CONNECT".to_string());
            }
            resp_buf.extend_from_slice(&byte[..n]);
            if find_header_end(&resp_buf).is_some() {
                break;
            }
            if resp_buf.len() > 8192 {
                return Err("host proxy CONNECT response too large".to_string());
            }
        }
        let status_line = std::str::from_utf8(&resp_buf)
            .ok()
            .and_then(|s| s.lines().next())
            .unwrap_or("");
        if !status_line.contains(" 200 ") {
            return Err(format!("host proxy CONNECT rejected: {status_line}"));
        }
        return Ok(stream);
    }
    let stream = TcpStream::connect((host, port))
        .await
        .map_err(|err| format!("connect upstream {host}:{port}: {err}"))?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

async fn forward_intercepted(
    req: Request<Incoming>,
    host: &str,
    port: u16,
    shared: &ProxyShared,
    session_tx: mpsc::Sender<TapMessage>,
) -> Result<Response<BoxBody<Bytes, hyper::Error>>, String> {
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let is_messages_path = req.uri().path() == "/v1/messages";
    let req_class = req
        .headers()
        .get("x-claude-code-request-class")
        .and_then(|val| val.to_str().ok());
    let is_main_messages = req.method() == Method::POST
        && is_messages_path
        && req_class.map(|cls| cls == "main").unwrap_or(true);

    let (mut parts, body) = req.into_parts();
    strip_hop_by_hop_headers(&mut parts.headers, true);
    let authority = if port == 443 {
        host.to_string()
    } else {
        format!("{host}:{port}")
    };
    parts.uri = Uri::builder()
        .scheme("https")
        .authority(authority)
        .path_and_query(path_and_query)
        .build()
        .map_err(|e| format!("upstream URI: {e}"))?;
    metrics::UPSTREAM_REQUESTS.inc();
    let upstream_res = shared
        .client
        .request(Request::from_parts(parts, body))
        .await
        .map_err(|e| format!("upstream request: {e}"))?;

    if is_messages_path {
        shared.usage.record_headers(upstream_res.headers());
    }

    let is_sse = is_main_messages
        && upstream_res
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|val| val.to_str().ok())
            .map(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"))
            .unwrap_or(false);

    let (mut res_parts, res_body) = upstream_res.into_parts();
    strip_hop_by_hop_headers(&mut res_parts.headers, false);
    if !is_sse {
        return Ok(Response::from_parts(res_parts, res_body.boxed()));
    }

    let encoding = res_parts
        .headers
        .get(CONTENT_ENCODING)
        .and_then(|val| val.to_str().ok())
        .map(|enc| enc.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let stream_id = shared.next_stream_id.fetch_add(1, Ordering::Relaxed);
    let _ = session_tx.send(TapMessage::Open { stream_id }).await;
    let (tx, mut rx) = mpsc::channel::<Bytes>(4);
    // The synchronous decompressors write to a bounded sink on a blocking worker.
    // A slow reader eventually pauses upstream reads without losing token deltas.
    let worker = tokio::task::spawn_blocking(move || {
        let mut decoder = SseTapDecoder::new(stream_id, &encoding, session_tx.clone());
        while let Some(bytes) = rx.blocking_recv() {
            decoder.push(&bytes);
        }
        decoder.finish();
        let _ = session_tx.blocking_send(TapMessage::End { stream_id });
    });
    let frames = async_stream::stream! {
        let mut body=res_body;
        while let Some(frame)=body.frame().await{
            if let Ok(f)=&frame && let Some(bytes)=f.data_ref(){let _=tx.send(bytes.clone()).await;}
            yield frame;
        }
        drop(tx);
        let _=worker.await;
    };
    Ok(Response::from_parts(
        res_parts,
        http_body_util::StreamBody::new(frames).boxed(),
    ))
}

fn strip_hop_by_hop_headers(headers: &mut http::HeaderMap, strip_host: bool) {
    for name in [
        HeaderName::from_static("connection"),
        HeaderName::from_static("proxy-connection"),
        HeaderName::from_static("keep-alive"),
        HeaderName::from_static("transfer-encoding"),
        HeaderName::from_static("upgrade"),
        HeaderName::from_static("proxy-authorization"),
    ] {
        headers.remove(&name);
    }
    if strip_host {
        headers.remove(HOST);
    }
}

struct SseLineSink {
    stream_id: i64,
    tx: mpsc::Sender<TapMessage>,
    buf: Vec<u8>,
    skipping_overlong: bool,
}

impl SseLineSink {
    fn new(stream_id: i64, tx: mpsc::Sender<TapMessage>) -> Self {
        Self {
            stream_id,
            tx,
            buf: Vec::with_capacity(4096),
            skipping_overlong: false,
        }
    }

    fn process_line(&mut self) {
        if self.skipping_overlong {
            self.buf.clear();
            self.skipping_overlong = false;
            return;
        }
        while self.buf.last() == Some(&b'\r') {
            self.buf.pop();
        }
        if let Some(rest) = self.buf.strip_prefix(b"data:") {
            let trimmed = trim_ascii_whitespace(rest);
            if !trimmed.is_empty()
                && trimmed != b"[DONE]"
                && let Ok(event) = serde_json::from_slice::<Value>(trimmed)
            {
                let _ = self.tx.blocking_send(TapMessage::Event {
                    stream_id: self.stream_id,
                    event,
                });
            }
        }
        self.buf.clear();
    }

    fn finish(&mut self) {
        if !self.buf.is_empty() {
            self.process_line();
        }
    }
}

impl Write for SseLineSink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut start = 0;
        while start < data.len() {
            match data[start..].iter().position(|&b| b == b'\n') {
                Some(rel) => {
                    let end = start + rel;
                    if !self.skipping_overlong {
                        if self.buf.len() + (end - start) > MAX_SSE_LINE_BYTES {
                            self.buf.clear();
                            self.skipping_overlong = true;
                        } else {
                            self.buf.extend_from_slice(&data[start..end]);
                        }
                    }
                    self.process_line();
                    start = end + 1;
                }
                None => {
                    if !self.skipping_overlong {
                        if self.buf.len() + (data.len() - start) > MAX_SSE_LINE_BYTES {
                            self.buf.clear();
                            self.skipping_overlong = true;
                        } else {
                            self.buf.extend_from_slice(&data[start..]);
                        }
                    }
                    break;
                }
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn trim_ascii_whitespace(mut slice: &[u8]) -> &[u8] {
    while let Some(&first) = slice.first() {
        if first.is_ascii_whitespace() {
            slice = &slice[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = slice.last() {
        if last.is_ascii_whitespace() {
            slice = &slice[..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

enum SseTapDecoder {
    Identity(SseLineSink),
    Gzip(GzDecoder<SseLineSink>),
    Zstd(zstd::stream::write::Decoder<'static, SseLineSink>),
    Brotli(Box<DecompressorWriter<SseLineSink>>),
    Done,
}

impl SseTapDecoder {
    fn new(stream_id: i64, encoding: &str, tx: mpsc::Sender<TapMessage>) -> Self {
        let sink = SseLineSink::new(stream_id, tx);
        match encoding {
            "gzip" | "x-gzip" => Self::Gzip(GzDecoder::new(sink)),
            "zstd" => match zstd::stream::write::Decoder::new(sink) {
                Ok(dec) => Self::Zstd(dec),
                Err(_) => Self::Done,
            },
            "br" => Self::Brotli(Box::new(DecompressorWriter::new(sink, 4096))),
            _ => Self::Identity(sink),
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        match self {
            Self::Identity(sink) => {
                let _ = sink.write_all(bytes);
            }
            Self::Gzip(dec) => {
                let _ = dec.write_all(bytes);
                let _ = dec.flush();
            }
            Self::Zstd(dec) => {
                let _ = dec.write_all(bytes);
                let _ = dec.flush();
            }
            Self::Brotli(dec) => {
                let _ = dec.write_all(bytes);
                let _ = dec.flush();
            }
            Self::Done => {}
        }
    }

    fn finish(&mut self) {
        let prev = std::mem::replace(self, Self::Done);
        match prev {
            Self::Identity(mut sink) => sink.finish(),
            Self::Gzip(dec) => {
                if let Ok(mut sink) = dec.finish() {
                    sink.finish();
                }
            }
            Self::Zstd(mut dec) => {
                let _ = dec.flush();
                dec.into_inner().finish();
            }
            Self::Brotli(mut dec) => {
                let _ = dec.flush();
                if let Ok(mut sink) = dec.into_inner() {
                    sink.finish();
                }
            }
            Self::Done => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use rustls::pki_types::CertificateDer;
    use rustls::pki_types::ServerName as TestServerName;
    use rustls::{ClientConfig as TestClientConfig, RootCertStore as TestRootCertStore};
    use tokio_rustls::TlsConnector as TestTlsConnector;

    #[tokio::test]
    async fn proxy_tees_gzip_sse_and_rejects_bad_auth() {
        proxy_roundtrip(false).await;
    }

    #[tokio::test]
    async fn proxy_negotiates_and_reuses_http2() {
        proxy_roundtrip(true).await;
    }

    async fn proxy_roundtrip(h2: bool) {
        // Start a mock HTTPS "api.anthropic.com" upstream server on 127.0.0.1:0
        let (upstream_ca_pem, mut upstream_tls) =
            generate_ephemeral_tls("api.anthropic.com").unwrap();
        if h2 {
            Arc::make_mut(&mut upstream_tls).alpn_protocols = vec![b"h2".to_vec()];
        }
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();

        let sse_plain = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_proxy_1\",\"model\":\"claude-haiku-4-5\",\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello proxy\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(sse_plain.as_bytes()).unwrap();
        let sse_gz = Bytes::from(gz.finish().unwrap());

        let upstream_task = tokio::spawn(async move {
            let (tcp, _) = upstream_listener.accept().await.unwrap();
            let tls = TlsAcceptor::from(upstream_tls).accept(tcp).await.unwrap();
            let body_bytes = sse_gz.clone();
            let svc = service_fn(move |_req: Request<Incoming>| {
                let b = body_bytes.clone();
                async move {
                    Ok::<_, hyper::Error>(
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_TYPE, "text/event-stream")
                            .header(CONTENT_ENCODING, "gzip")
                            .header("anthropic-ratelimit-unified-5h-utilization", "0.35")
                            .header("anthropic-ratelimit-unified-5h-reset", "4102444800")
                            .body(Full::new(b))
                            .unwrap(),
                    )
                }
            });
            if h2 {
                assert_eq!(tls.get_ref().1.alpn_protocol(), Some(&b"h2"[..]));
                let _ = hyper::server::conn::http2::Builder::new(TokioExecutor::new())
                    .serve_connection(TokioIo::new(tls), svc)
                    .await;
            } else {
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(tls), svc)
                    .await;
            }
        });

        let der = decode_pem_cert(&upstream_ca_pem).unwrap();
        #[cfg(feature = "boring-tls")]
        let client_tls = {
            use boring::ssl::{SslConnector, SslMethod};
            use boring::x509::X509;
            let mut builder = SslConnector::builder(SslMethod::tls()).unwrap();
            configure_claude_boring_builder(&mut builder).unwrap();
            builder
                .cert_store_mut()
                .add_cert(X509::from_der(der.as_ref()).unwrap())
                .unwrap();
            OutboundTlsClient {
                connector: Arc::new(builder.build()),
            }
        };
        #[cfg(not(feature = "boring-tls"))]
        let client_tls = {
            let mut roots = TestRootCertStore::empty();
            roots.add(der).unwrap();
            let mut cfg = TestClientConfig::builder_with_provider(tls_provider())
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth();
            cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            OutboundTlsClient {
                config: Arc::new(cfg),
            }
        };

        let usage = UsageTracker::in_memory();
        let proxy = TapProxy::start_inner(
            "api.anthropic.com".to_string(),
            443,
            Some(upstream_addr),
            None,
            client_tls,
            usage.clone(),
        )
        .await
        .unwrap();

        // 1. Verify unauthorized CONNECT gets 407
        {
            let mut bad = TcpStream::connect(proxy.addr()).await.unwrap();
            bad.write_all(
                b"CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com:443\r\n\r\n",
            )
            .await
            .unwrap();
            let mut resp = vec![0u8; 256];
            let n = bad.read(&mut resp).await.unwrap();
            assert!(String::from_utf8_lossy(&resp[..n]).starts_with("HTTP/1.1 407"));
        }

        // 2. Register session and send authenticated CONNECT + HTTPS POST /v1/messages
        let (_reg, mut rx, env) = proxy.register_session("sess-1");
        let proxy_url = env
            .iter()
            .find(|(k, _)| k == "HTTPS_PROXY")
            .unwrap()
            .1
            .clone();
        let creds = proxy_url
            .strip_prefix("http://")
            .unwrap()
            .split('@')
            .next()
            .unwrap();
        let auth_b64 = base64::engine::general_purpose::STANDARD.encode(creds.as_bytes());

        let mut client = TcpStream::connect(proxy.addr()).await.unwrap();
        let connect_req = format!(
            "CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com:443\r\nProxy-Authorization: Basic {auth_b64}\r\n\r\n"
        );
        client.write_all(connect_req.as_bytes()).await.unwrap();
        let mut connect_resp = vec![0u8; 128];
        let n = client.read(&mut connect_resp).await.unwrap();
        assert!(String::from_utf8_lossy(&connect_resp[..n]).starts_with("HTTP/1.1 200"));

        // Trust proxy's ephemeral CA
        let proxy_ca_pem = fs::read_to_string(proxy.ca_pem_path()).unwrap();
        let mut proxy_roots = TestRootCertStore::empty();
        proxy_roots
            .add(decode_pem_cert(&proxy_ca_pem).unwrap())
            .unwrap();
        let client_to_proxy_tls = TestClientConfig::builder_with_provider(tls_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(proxy_roots)
            .with_no_client_auth();
        let tls = TestTlsConnector::from(Arc::new(client_to_proxy_tls))
            .connect(
                TestServerName::try_from("api.anthropic.com".to_string()).unwrap(),
                client,
            )
            .await
            .unwrap();
        let (mut sender, conn) = hyper::client::conn::http1::Builder::new()
            .handshake(TokioIo::new(tls))
            .await
            .unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .header(HOST, "api.anthropic.com")
            .header("x-claude-code-request-class", "main")
            .body(Full::new(Bytes::from_static(b"{}")))
            .unwrap();
        let res = sender.send_request(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let raw_client_bytes = res.into_body().collect().await.unwrap().to_bytes();
        assert!(!raw_client_bytes.is_empty());

        let mut saw_text = String::new();
        let mut saw_end = false;
        while let Some(msg) = rx.recv().await {
            match msg {
                TapMessage::Event { event, .. } => {
                    if let Some(t) = event
                        .get("delta")
                        .and_then(|d| d.get("text"))
                        .and_then(Value::as_str)
                    {
                        saw_text.push_str(t);
                    }
                }
                TapMessage::End { .. } => {
                    saw_end = true;
                    break;
                }
                TapMessage::Open { .. } => {}
            }
        }
        assert_eq!(saw_text, "hello proxy");
        assert!(saw_end);
        let snap = usage.snapshot();
        assert_eq!(snap.windows.len(), 1);
        assert_eq!(snap.windows[0].kind, "five_hour");
        assert_eq!(snap.windows[0].used_percent, 35.0);
        assert_eq!(snap.windows[0].resets_at, Some(4_102_444_800));
        // This fixture accepts exactly one TCP connection. A second successful
        // exchange must reuse the existing upstream transport.
        let req = Request::builder()
            .uri("/v1/messages")
            .header(HOST, "api.anthropic.com")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let second = tokio::time::timeout(Duration::from_secs(3), sender.send_request(req))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.status(), StatusCode::OK);
        second.into_body().collect().await.unwrap();
        drop(sender);
        drop(proxy);
        upstream_task.abort();
    }

    fn decode_pem_cert(pem: &str) -> Option<CertificateDer<'static>> {
        let mut b64 = String::new();
        let mut in_body = false;
        for line in pem.lines() {
            let trimmed = line.trim();
            if trimmed == "-----BEGIN CERTIFICATE-----" {
                in_body = true;
                continue;
            }
            if trimmed == "-----END CERTIFICATE-----" {
                break;
            }
            if in_body {
                b64.push_str(trimmed);
            }
        }
        let der = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
        Some(CertificateDer::from(der))
    }
}
