# potatocat

Lightweight multi-protocol AI gateway written in Rust, built for low-RAM Linux hosts with ample disk space.

## Features

- **Multi-protocol ingress**:
  - OpenAI Responses API (`POST /v1/responses`, `POST /responses`, plus WebSocket upgrade on both paths)
  - OpenAI Chat Completions (`POST /v1/chat/completions`)
  - Anthropic Messages (`POST /v1/messages`)
  - Discovery, quota usage & health (`GET /v1/models`, `GET /v1/usage`, `GET /health`)
- **Low-bandwidth transport**:
  - Bounded `Content-Encoding: zstd` and `gzip` request decompression across all endpoints
  - Disk-backed `zstd`-compressed `previous_response_id` store (atomic writes, per-key scope isolation, TTL & disk cap pruning, survives restarts with near-zero RAM usage)
- **Modular backend architecture**:
  - Shared canonical IR (`src/ir.rs`) and `Backend` trait (`src/backend/mod.rs`)
  - Ships with an interactive **Claude Code PTY** adapter (`src/backend/claude_code/`): embedded PTY driver, session pooling & reuse, tool-call parking/resume over a `0600` Unix Domain Socket (`potatocat mcp-helper`), built-in loopback `HTTPS_PROXY` TLS tee (`proxy.rs`) for real-time SSE streaming across AOT Claude Code binaries (`2.1.339+` / `2.1.358+`) with transcript fallback, and process-group cleanup on drop
- **Tiny footprint**:
  - Single ~4 MiB stripped release binary, no Docker required, 2-thread Tokio runtime, zero-Tokio `mcp-helper` subprocess

## Endpoints & Authentication

When `server.api_keys` is non-empty, all endpoints except `GET /health` require either:
- `Authorization: Bearer <key>`
- `x-api-key: <key>`

Optional session affinity headers: `x-potatocat-session`, `x-magpie-session`, `x-session-id`, or `session_id`.

Send the full conversation or use `previous_response_id` for Responses requests. The gateway checks the caller, model, system prompt and history before reusing a PTY. Editing an earlier message starts a fresh PTY with the revised history. Tool results can interleave text and inline images.

Initial instructions belong to the Claude Code startup prompt. After the first reply or tool call, new `developer` and `system` messages stay in the conversation as reminders. When tool results arrive alongside reminders or user messages, the gateway queues the new input before releasing the waiting MCP callbacks. Without a session header or `prompt_cache_key`, Responses uses the root response ID for session affinity.

Each WebSocket accepts one active `response.create` at a time. An overlapping create receives an error with status `409` and code `response_in_progress`. To cancel, send `{"type":"response.interrupt"}` as JSON text or a zstd-compressed binary frame. Wait for `response.interrupted` before starting another turn. Disconnecting a streaming HTTP or WebSocket client also cancels its active turn.

## Configuration

From the repository root, copy the example configuration.

```bash
cp config.example.toml config.toml
```

Edit `config.toml` before starting the gateway. Replace the example API key and set `store.state_dir`, `claude_code.binary` and `claude_code.config_dir` for your host.

```bash
cargo run -- check --config config.toml
cargo run -- serve --config config.toml
```

Key sections:
- `[server]`: `listen`, `api_keys`, `max_body_mb`
- `[store]`: `state_dir`, `response_ttl_hours`, `max_disk_mb`, `store_when_false` (keep disk incremental state even when clients send `store: false`)
- `[claude_code]`: `enabled`, `binary`, `config_dir`, `oauth_token`, `workdir`, `max_concurrent`, `idle_ttl_secs`, `park_timeout_secs`, `ready_timeout_secs`, `turn_timeout_secs`, `auto_trust`, `enable_tap`, `auto_discover_models`, `builtin_tools`, `models`, `[claude_code.model_aliases]`

On Linux, `max_session_rss_mb` retires idle Claude processes above the configured RSS threshold (384 MiB by default, `0` disables the check). Sessions waiting for tool results retain their slots until resumed or expired.

`GET /v1/usage` returns the latest quota windows observed by the tap proxy. Reading the endpoint never sends a model request. Automatic warm-up **does** send real requests using `warmup_model` and consumes quota. Set `warmup_mode` to `off` (default), `week` (weekly window), or `all` (weekly and five-hour windows). The scheduler waits at least 45 seconds after an observed reset and skips checks when no slot is free. Without a fresh reset timestamp it limits attempts to one per seven days in `week` mode or one per five hours in `all` mode. Only a normal end of turn counts as success.

Supported environment overrides:
- `POTATOCAT_LISTEN`
- `POTATOCAT_API_KEY`
- `POTATOCAT_CLAUDE_BIN`
- `POTATOCAT_CLAUDE_CONFIG_DIR`
- `POTATOCAT_CLAUDE_OAUTH_TOKEN`
- `POTATOCAT_STATE_DIR`
- `RUST_LOG` (default `potatocat=info`)

## Deployment (Linux systemd)

The [CI workflow](.github/workflows/ci.yml) builds static musl binaries for Linux. Download the `potatocat-linux-amd64` or `potatocat-linux-arm64` artifact for your host architecture from GitHub Actions and extract it.

Run the commands below from the repository root. Set these shell variables to the locations on your host.

| Variable | Location |
| --- | --- |
| `ARTIFACT` | Path to the extracted binary |
| `BIN_PATH` | Full path to the installed `potatocat` executable |
| `CONFIG_PATH` | Full path to the installed `config.toml` |
| `STATE_DIR` | Directory specified by `store.state_dir` in `config.toml` |
| `UNIT_DIR` | Directory for local systemd system units |

Check that `ExecStart` in [the service unit](deploy/potatocat.service) uses the actual paths you chose for `BIN_PATH` and `CONFIG_PATH`.

```bash
sudo install -D -m 0755 "$ARTIFACT" "$BIN_PATH"
sudo install -D -m 0600 config.toml "$CONFIG_PATH"
sudo mkdir -p "$STATE_DIR"
sudo install -D -m 0644 -t "$UNIT_DIR" deploy/potatocat.service
sudo systemctl daemon-reload
sudo systemctl enable --now potatocat
```

## Development

```bash
cargo test
cargo build --release
```

### Offline continuation tests

The integration suite uses Node.js 24+, Python 3 and the AI service from [Vercel Emulate](https://github.com/vercel-labs/emulate/tree/main/packages/%40emulators/ai). Run it from the repository root after installing the Rust toolchain.

```bash
npm ci --prefix tests/emulate --ignore-scripts --no-audit --no-fund
npm test --prefix tests/emulate
```

The suite starts the real gateway and Magpie plugin on loopback. A simulated Claude Code process handles PTY input and serial MCP callbacks, then sends Anthropic Messages to Emulate. Model discovery, warm-up and the TLS tap are disabled. No provider credentials are required.

The long test reproduces 22 tool-calling rounds from an anonymized size profile, plus one final acknowledgement. It checks the WebSocket deltas, startup prompt, PTY count, tool IDs, results and delivery of each new reminder. A separate full-history test omits reasoning on alternate turns. These tests detect history replay and lost input. They do not measure subscription usage or vendor cache hits.

## Magpie Provider Plugin (`magpie-plugin/`)

A zero-dependency provider plugin for local `magpie` is included under `magpie-plugin/`. It connects to `potatocat` over persistent WebSocket (`/v1/responses`) with `zstd` binary frame compression and local `previous_response_id` prefix diffing (automatically falling back to HTTP + `zstd` if WebSocket is unavailable, and transparently retrying full context on `previous_response_not_found`).

Install the plugin from the repository root.

```bash
magpie plugin add ./magpie-plugin
```

Then sign in to the `Potatocat` provider in `magpie` with your gateway URL (e.g. `http://<tailscale-ip>:3426`) and API key. Plugin switches (`transport_ws`, `compress_zstd`, `incremental`) can be toggled in `magpie` without restarting.

See `AGENTS.md` for architecture notes and contributor/agent conventions.
