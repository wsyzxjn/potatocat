# potatocat

Lightweight multi-protocol AI gateway written in Rust, built for low-RAM Linux hosts with ample disk space.

## Features

- **Multi-protocol ingress**:
  - OpenAI Responses API (`POST /v1/responses`, `POST /responses`, plus WebSocket upgrade on both paths)
  - OpenAI Chat Completions (`POST /v1/chat/completions`)
  - Anthropic Messages (`POST /v1/messages`)
  - Discovery and operations (`GET /v1/models`, `GET /v1/usage`, `GET /health`, `GET /readyz`, `GET /metrics`)
- **Low-bandwidth transport**:
  - Bounded `Content-Encoding: zstd` and `gzip` request decompression, gzip and zstd response compression for JSON and SSE, and negotiated zstd WebSocket frames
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

### Continuation and storage

Use `GET /v1/responses/{id}` to read a stored result and `DELETE /v1/responses/{id}` to remove it. Both also work under `/responses/{id}`. IDs are scoped to the gateway API key. With authentication off, all clients share one scope. Deletion removes the gateway record only. Descendants that need that ancestor can no longer reconstruct their history. Claude Code manages its own transcripts separately.

On a matching live PTY the latest committed ID skips history loading. The gateway holds up to 64 recent routing entries with at most 16 KiB of instructions each. Larger instructions, cold sessions, edits, settings changes and branches use the normal history checks. Rebuilding a chain is limited to 4096 nodes and `store.max_history_mb` of decoded records. A budget violation returns HTTP 413. A storage failure returns an error or a terminal `response.failed` event. The client must only use a successfully stored ID for subsequent turns.

Send a WebSocket `response.create` with `generate: false` to store input, instructions and tools without generating. It can extend an existing chain. This operation requires storage, so `store: false` with `store_when_false = false` is rejected. Ordinary requests can omit unchanged tools by sending `potatocat_reuse_tools: true` with a parent ID. The plugin handles that extension automatically.

Use `Accept-Encoding: gzip` or `Accept-Encoding: zstd` for HTTP. SSE flushes each event. WebSocket clients may send `x-potatocat-accept-encoding: zstd` during the upgrade. They must then accept both ordinary JSON text frames and individual zstd-compressed JSON binary frames.

### Generation controls

The gateway translates output limits, `stop` or `stop_sequences`, automatic, disabled, required and named tool choice, `parallel_tool_calls: false`, Chat `response_format`, Responses `text.format` and Messages `output_config.format`. Use function tools with JSON Schema. Named selection requires a matching declared function. Chat streaming only emits the extra usage chunk with `stream_options.include_usage: true`. Output truncation reported by the upstream produces `response.incomplete`, Chat `length` or Messages `max_tokens`.

Limits and schema constraints are applied by Claude Code and the selected model through [Claude Code environment variables](https://code.claude.com/docs/en/env-vars). The CLI can cap or adjust token limits and passes extra request fields to some auxiliary calls as well. Schema support and combinations such as forced tools with thinking depend on the upstream. The gateway does not synthesize missing tool calls, validate generated JSON locally or count tokens locally. Changing CLI generation settings may require replay on a fresh PTY.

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
- `[server]`: `listen`, `api_keys`, `max_body_mb`, `max_parsing`
- `[store]`: `state_dir`, `response_ttl_hours`, `max_disk_mb`, `max_history_mb`, `store_when_false` (keep disk incremental state even when clients send `store: false`)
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

### Runtime and capacity

- `GET /health` reports process liveness. Authenticated `GET /readyz` returns 200 or 503 using store writability, CLI availability, configured directories and session capacity. It does not check the remote login or send a model request. A parked callback may still resume when all slots are occupied.
- `GET /metrics` returns JSON with current capacity, Linux RSS and process-lifetime counters. Divide `first_delta_us` by `first_deltas` for mean backend time to first text, thinking or tool event. `pty_start_us` and `tls_connect_us` are cumulative. `history_bytes` measures decoded records. `saved_input_bytes` is an estimate reported by the plugin. Output byte counters cover WebSocket response frames and negotiated HTTP compression.
- `server.max_parsing` bounds concurrent request processing before PTY acquisition. `claude_code.min_available_mb` checks Linux MemAvailable before launching a child. Under pressure the gateway can release an idle PTY and return 503. Set it to 0 to disable this check. These controls do not impose a hard RSS cap on running children.
- `claude_code.native_resume = true` requires a stable, dedicated `workdir`. The gateway persists up to 64 verified session checkpoints per account in `claude-sessions.json` under `state_dir`, covering completed turns, parked tool calls, and upstream API errors after delivery. After verifying the history, initial prompt, and transcript file on disk, it tries [Claude Code --resume](https://code.claude.com/docs/en/cli-reference) even across gateway restarts. Failed startup removes the stale checkpoint and falls back to history replay. Use `paste_delay_ms` to add a settling interval if a CLI misses pasted input. The default is zero.
- Optional `[[claude_code.accounts]]` entries each set a unique `name`, separate `config_dir` and optional `oauth_token`. The list replaces the single account. Keep all accounts under the same trust boundary. The router prioritizes pending callbacks, then available sessions and lower observed utilization. Ties rotate. All accounts share the PTY limit. Each account has independent state and warm-up, so enabling warm-up may spend quota on each account. See [config.example.toml](config.example.toml).
- The MCP helper caps concurrent calls at 16. Transcript and MCP request lines have a 16 MiB limit. Tap and MCP channels use bounded queues. The upstream proxy pools connections per account and negotiates HTTP/2 or HTTP/1.1.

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

The unit creates a private temporary directory at `/var/lib/potatocat/tmp`. Keep it on disk when `/tmp` is a tmpfs. Each PTY sets `CLAUDE_CODE_TMPDIR` and `TMPDIR` to its own session directory so Claude Code's image copies are removed with the session. For other launch methods, set the gateway's `TMPDIR` to a short, writable path on disk.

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

The suite starts the real gateway and Magpie plugin on loopback. It also checks scoped reads and deletes, warm-up input, compressed output, incremental tool schemas, account selection, error propagation, and full-history replay. A simulated Claude Code process handles PTY input and serial MCP callbacks, then sends Anthropic Messages to Emulate. Model discovery, warm-up and the TLS tap are disabled. No provider credentials are required.

The long test reproduces 22 tool-calling rounds from an anonymized size profile, plus one final acknowledgement. It checks the WebSocket deltas, startup prompt, PTY count, tool IDs, results and delivery of each new reminder. A separate full-history test omits reasoning on alternate turns. These tests detect history replay and lost input. They do not measure subscription usage or vendor cache hits.

## Magpie Provider Plugin (`magpie-plugin/`)

A zero-dependency provider plugin for local `magpie` is included under `magpie-plugin/`. It connects to `potatocat` over persistent WebSocket (`/v1/responses`) with `zstd` binary frame compression and local `previous_response_id` prefix diffing (automatically falling back to HTTP + `zstd` if WebSocket is unavailable, and transparently retrying full context on `previous_response_not_found`).

Install the plugin from the repository root.

```bash
magpie plugin add ./magpie-plugin
```

Then sign in to the `Potatocat` provider in `magpie` with your gateway URL (e.g. `http://<tailscale-ip>:3426`) and API key. Plugin switches (`transport_ws`, `compress_zstd`, `incremental`) can be toggled in `magpie` without restarting.

See `AGENTS.md` for architecture notes and contributor/agent conventions.
