# AGENTS.md

Guidance for coding agents working in the `potatocat` repository.

## Project Overview

`potatocat` is a lightweight multi-protocol AI gateway written in Rust, targeting low-memory Linux hosts (e.g. 512–1024 MiB RAM with ample disk space).

Core design goals:
- Keep gateway resident memory minimal (single static binary, 2 Tokio worker threads, no Web UI, no in-memory full catalog or usage history warmup).
- Support multiple ingress protocols via a shared internal IR (`src/ir.rs`):
  - OpenAI Responses API: `POST /v1/responses`, `POST /responses`, and WebSocket upgrades on the same paths.
  - OpenAI Chat Completions: `POST /v1/chat/completions`.
  - Anthropic Messages: `POST /v1/messages`.
  - Model listing & health: `GET /v1/models`, `GET /health`.
- Reduce cross-network uplink bandwidth with native `Content-Encoding: zstd` / `gzip` request decompression on all routes and disk-backed `zstd`-compressed Responses state (`previous_response_id`).
- Keep backends modular via the `Backend` trait (`src/backend/mod.rs`). Currently ships with the `claude_code` interactive PTY adapter (`src/backend/claude_code/`).

## Module Layout

- `src/main.rs`: CLI entry (`serve`, `check`, `mcp-helper`). `mcp-helper` runs synchronously without starting a Tokio runtime to keep subprocess memory tiny.
- `src/config.rs`: TOML config loading (`Config::load`) with `POTATOCAT_*` environment overrides.
- `src/ir.rs`: Protocol-agnostic `CanonicalRequest`, `CanonicalEvent`, `Message`, `ContentBlock`, `ToolDef`, `Usage`, `StopReason`.
- `src/error.rs`: `GatewayError` mapped to protocol-native error payloads (`Anthropic` vs `OpenAI` JSON shapes).
- `src/store/mod.rs`: `DiskResponseStore` — atomic write-and-rename `zstd` files keyed by caller scope + response ID, with TTL and disk quota pruning.
- `src/protocol/`:
  - `mod.rs`: Bounded request body decompression (`zstd` / `gzip`) and session header extraction.
  - `anthropic.rs`, `chat.rs`, `responses.rs`, `responses_ws.rs`: Request parsing and SSE/JSON/WebSocket rendering.
- `src/server/mod.rs`: Axum router, Bearer / `x-api-key` auth, background store pruner, graceful shutdown, and end-to-end tests.
- `src/backend/mod.rs`: `Backend` trait and `BackendRegistry`.
- `src/backend/claude_code/`:
  - `mod.rs`: Session pool, concurrency limit, idle/parked reaper, tool-call resume matching.
  - `session.rs`: Interactive PTY lifecycle, ready/trust handling, bracketed paste, image temp files, transcript + tap event loop, Unix socket MCP server.
  - `pty.rs`: Linux (`/dev/ptmx`) and macOS (`posix_openpt`) PTY allocation, `setsid` + `TIOCSCTTY`, and process-group termination.
  - `proxy.rs` / `tap.rs`: Loopback `HTTPS_PROXY` TLS tee for real-time SSE token deltas (works across AOT Claude Code binaries without `--preload`).
  - `catalog.rs`: Streaming `models.dev` + `.claude.json` model discovery and caching.
  - `usage.rs` / `warmup.rs`: Passive `anthropic-ratelimit-unified-*` quota collector (`GET /v1/usage`) and window auto warm-up loop.
  - `transcript.rs`: Incremental `.jsonl` transcript reader and fallback emitter.
  - `mcp_helper.rs`: Lightweight stdio MCP subprocess bridged to the parent via a `0600` Unix Domain Socket.

## Coding Conventions

- Rust 2024 edition; keep dependencies minimal and avoid heavy runtimes or embedded web assets.
- Preserve low-memory discipline: do not introduce unbounded in-memory caches or background full-history scans. Always bound decompression and file reads.
- Ensure any spawned subprocess or temp directory (`potatocat-run-*`, `potatocat-proxy-ca-*`) is cleaned up deterministically via `Drop` and process-group signaling.
- Keep `mcp-helper` free of async runtime startup and independent of `HTTP_PROXY` / `HTTPS_PROXY` environment variables.
- Never log secrets (`api_keys`, `oauth_token`, `Authorization`, `x-api-key`).
- For Responses incremental state, persist the completed turn atomically to disk *before* emitting `response.completed` so immediate follow-up turns never race.

## Adding a New Backend Adapter

1. Create `src/backend/<name>/mod.rs` implementing `Backend` (`name`, `models`, `supports_model`, `invoke`).
2. Add a corresponding config section in `src/config.rs` and `config.example.toml`.
3. Register the backend in `src/main.rs` when enabled.
4. Add unit and router-level tests verifying translation across `/v1/responses`, `/v1/messages`, and `/v1/chat/completions`.

## Verification Commands

- Run all unit and integration tests: `cargo test`
- Validate a config file without starting the server: `cargo run -- check --config config.toml`
- Build optimized release binary: `cargo build --release`
- CI (`.github/workflows/ci.yml`) runs `cargo test --locked` and cross-compiles static `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` binaries.
