import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { once } from "node:events"
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises"
import { createServer as tcpServer } from "node:net"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import { setTimeout as delay } from "node:timers/promises"
import { test } from "node:test"
import { zstdDecompressSync } from "node:zlib"
import { aiPlugin, seedFromConfig } from "@emulators/ai"
import { createServer, serve } from "@emulators/core"
import { PotatocatPlugin } from "../../magpie-plugin/index.js"

const profile = JSON.parse(await readFile(new URL("tool-loop-sizes.json", import.meta.url)))
const model = "claude-test"
const tool = { type: "function", name: "read", parameters: { type: "object" } }
const sized = (label, bytes) => label.padEnd(bytes, ".")
const pathOverhead = JSON.stringify({ path: "" }).length
const message = (role, content) => ({ type: "message", role, content })

// Same role sequence, block sizes and serial callbacks as the long session.
// Only the sizes are retained. All text, arguments and results are synthetic.
function rules(turns) {
  return turns.map(({ thinking, text, calls }, i) => ({
    id: "step-" + i,
    times: 1,
    match: { format: "anthropic-messages", hasToolResult: i > 0 },
    reply: [
      { type: "reasoning", text: sized("plan-" + i, thinking) },
      { type: "text", text: sized("step-" + i, text) },
      ...calls.map((bytes, j) => ({
        type: "tool_call",
        name: "mcp__tools__" + tool.name,
        arguments: { path: sized("path-" + i + "-" + j, bytes - pathOverhead) },
      })),
    ],
  })).concat({ id: "finish", match: { hasToolResult: true }, reply: [{ type: "text", text: "done" }] })
}

async function gateway(t, dir, apiPort, opts = {}) {
  const listener = tcpServer().listen(0, "127.0.0.1")
  await once(listener, "listening")
  const addr = "127.0.0.1:" + listener.address().port
  await new Promise(resolve => listener.close(resolve))
  const binary = resolve(import.meta.dirname, "../fixtures/claude.py")
  const config = join(dir, "gateway.toml")
  if (opts.accounts) {
    opts.claude = []
    for (const [name, used] of opts.accounts) {
      const accountDir = join(dir, name)
      const state = join(dir, "accounts", name)
      await mkdir(accountDir)
      await mkdir(state, { recursive: true })
      await writeFile(join(state, "claude-usage.json"), JSON.stringify({
        provider: "claude-code", updated_at: Math.floor(Date.now() / 1000),
        windows: [{ name: "5h", kind: "five_hour", span_secs: 18000, used_percent: used, resets_at: Math.floor(Date.now() / 1000) + 3600 }],
      }))
      opts.claude.push("[[claude_code.accounts]]", "name=" + JSON.stringify(name), "config_dir=" + JSON.stringify(accountDir))
    }
  }
  if (apiPort) await writeFile(join(dir, "emulate-port"), String(apiPort))
  await writeFile(config, [
    "[server]", "listen=" + JSON.stringify(addr), "api_keys=" + JSON.stringify(opts.keys ?? []),
    "[store]", "state_dir=" + JSON.stringify(dir),
    "[claude_code]", "config_dir=" + JSON.stringify(dir), "binary=" + JSON.stringify(binary),
    "max_concurrent=1", "ready_timeout_secs=5", "turn_timeout_secs=10",
    "enable_tap=false", "auto_discover_models=false", 'warmup_mode="off"', ...(opts.claude ?? []),
  ].join("\n"))
  const meta = JSON.parse(execFileSync("cargo", ["metadata", "--offline", "--locked", "--no-deps", "--format-version=1"]))
  const child = spawn(join(meta.target_directory, "debug/potatocat"), ["serve", "--config", config], {
    env: { HOME: dir, TMPDIR: dir, PATH: process.env.PATH, RUST_LOG: "warn" },
    stdio: ["ignore", "inherit", "inherit"],
  })
  const exited = once(child, "exit")
  t.after(async () => { child.kill(); await exited })
  const baseUrl = "http://" + addr
  for (let i = 0; i < 100 && child.exitCode === null; i++) {
    if (await fetch(baseUrl + "/health").then(r => r.ok, () => false)) return baseUrl
    await delay(50)
  }
  throw Error("test gateway failed to start")
}

test("incremental tools and changing instructions stay on one PTY", { timeout: 90000 }, t =>
  replay(t, profile.turns, true))

test("full resends can omit earlier reasoning without losing the PTY", { timeout: 30000 }, t =>
  replay(t, profile.turns.slice(0, 3), false))

async function replay(t, turns, incremental) {
  const dir = await mkdtemp(join(tmpdir(), "pc-"))
  const { app, store, baseUrl } = createServer(aiPlugin)
  seedFromConfig(store, baseUrl, { strict: true, rules: rules(turns) })
  const received = []
  const api = serve({ port: 0, hostname: "127.0.0.1", fetch: async req => {
    const body = await req.clone().json()
    received.push({ system: body.system, count: body.messages.length, last: body.messages.at(-1) })
    return app.fetch(req)
  } })
  await once(api, "listening")
  const sockets = new Set()
  t.after(() => {
    for (const socket of sockets) socket.close()
    api.close()
  })
  const url = await gateway(t, dir, api.address().port).finally(() =>
    t.after(() => rm(dir, { recursive: true, force: true })))
  const plugin = await PotatocatPlugin({ magpie: { option: (_, key) =>
    key === "incremental" ? incremental : undefined } })
  const loader = await plugin.auth.loader(async () => ({ type: "api", metadata: { baseUrl: url } }))
  const frames = []
  const completed = []
  let compressedDownlink = 0
  const send = WebSocket.prototype.send
  t.mock.method(WebSocket.prototype, "send", function (data) {
    if (!sockets.has(this)) {
      sockets.add(this)
      this.addEventListener("message", ({ data }) => {
        if (typeof data !== "string") compressedDownlink++
        const event = JSON.parse(typeof data === "string" ? data : zstdDecompressSync(Buffer.from(data)))
        if (event.type === "response.completed") completed.push(event.response)
      })
    }
    const frame = JSON.parse(typeof data === "string" ? data : zstdDecompressSync(data))
    frames.push({ reused: frame.potatocat_reuse_tools, tools: frame.tools, parent: frame.previous_response_id, count: frame.input.length, compressed: typeof data !== "string" })
    return send.call(this, data)
  })
  const instructions = profile.initialInstructions.map((size, i) => sized("initial-" + i, size))
  const input = [
    ...instructions.map(text => message("developer", text)),
    ...profile.users.map((parts, i) => message("user", parts.map((n, j) =>
      ({ type: "input_text", text: sized("user-" + i + "-" + j, n) })))),
  ]
  let parent
  let calls = []
  let callCount = 0
  // One final acknowledgement answers the last tool call after the recorded turns.
  for (let i = 0; i <= turns.length; i++) {
    const prompt = sized("updated context " + i, profile.reminder)
    const outputs = calls.map((c, j) => ({
      type: "function_call_output", call_id: c.call_id,
      output: sized("result-" + i + "-" + j, turns[i]?.outputs[j] ?? 32),
    }))
    if (i) input.push(...outputs, message(i % 2 ? "developer" : "system", prompt))
    const history = !incremental && i % 2 === 0 ? input.filter(item => item.type !== "reasoning") : input
    const res = await loader.fetch(url + "/v1/responses", {
      method: "POST", headers: { "x-potatocat-session": "local-test" },
      body: JSON.stringify({ model, input: history, tools: [tool], stream: true }),
      signal: AbortSignal.timeout(20000),
    })
    assert.equal(res.status, 200, "gateway status on turn " + (i + 1))
    assert.match(res.headers.get("content-type"), /text\/event-stream/)
    const stream = await res.text()
    assert.ok(stream.includes("event: response.completed"), "missing SSE completion on turn " + (i + 1))
    assert.equal(completed.length, i + 1)
    const result = completed[i]
    assert.equal(result.status, "completed")
    assert.equal(frames.length, i + 1, "unexpected fallback or retry")
    assert.equal(frames[i].parent, incremental ? parent : undefined)
    if (i && incremental) {
      assert.equal(frames[i].reused, true)
      assert.equal(frames[i].tools, undefined)
    } else {
      assert.deepEqual(frames[i].tools, [tool])
    }
    assert.equal(frames[i].count, incremental && i ? outputs.length + 1 : history.length)
    assert.equal(received.length, i + 1)
    const request = received[i]
    assert.equal(request.count, 2 * i + 1, "Claude history was restarted")
    assert.ok(request.system === instructions.join("\n\n"), "startup prompt changed")
    if (i) {
      const parts = request.last.content
      assert.equal(parts.length, outputs.length + 1)
      for (const [j, output] of outputs.entries()) {
        assert.equal(parts[j].tool_use_id, output.call_id)
        assert.ok(parts[j].content[0].text === output.output, "tool result changed")
      }
      assert.equal(parts.at(-1).text, "<system-reminder>\n" + prompt + "\n</system-reminder>")
    }
    input.push(...result.output)
    calls = result.output.filter(item => item.type === "function_call")
    assert.equal(calls.length, turns[i]?.calls.length ?? 0, "tool count on turn " + (i + 1))
    callCount += calls.length
    parent = result.id
  }
  const transcripts = await readdir(join(dir, "projects/fake"))
  assert.equal(transcripts.length, 1, "more than one Claude session")
  assert.equal(sockets.size, 1)
  assert.ok(compressedDownlink > 0)
  const { counters } = await fetch(url + "/metrics").then(r => r.json())
  assert.equal(counters.delta_hits, incremental ? turns.length : 0)
  assert.equal(counters.history_loads, 0)
  assert.equal(counters.pty_starts, 1)
  assert.equal(counters.pty_reuses, turns.length)
  if (incremental) assert.ok(counters.saved_input_bytes > 0)
  assert.ok(frames.some(frame => frame.compressed), "zstd was never used")
  assert.equal(completed.at(-1).output.at(-1).content[0].text, "done")
  t.diagnostic(received.length + " requests, " + callCount + " calls, one PTY, one WebSocket")
}

async function fixture(t, opts = {}) {
  const dir = await mkdtemp(join(tmpdir(), "pc-"))
  const url = await gateway(t, dir, undefined, opts).finally(() =>
    t.after(() => rm(dir, { recursive: true, force: true })))
  const post = (body, headers = {}) => fetch(url + "/v1/responses", {
    method: "POST", headers, body: JSON.stringify({ model, ...body }),
    signal: AbortSignal.timeout(10000),
  })
  return { dir, url, post }
}

test("explicit missing parent preserves errors on HTTP and WS", async t => {
  const { url } = await fixture(t)
  for (const ws of [true, false]) {
    const plugin = await PotatocatPlugin({ magpie: { option: (_, k) => k === "transport_ws" ? ws : undefined } })
    const loader = await plugin.auth.loader(async () => ({ type: "api", metadata: { baseUrl: url } }))
    const r = await loader.fetch(url + "/v1/responses", {
      method: "POST", body: JSON.stringify({ model, previous_response_id: "resp_missing", input: "next" }),
      signal: AbortSignal.timeout(5000),
    })
    assert.equal(r.status, 400)
    assert.equal((await r.json()).error.code, "previous_response_not_found")
  }
})

test("separate auth scopes, headers and cache eviction", async t => {
  const { url } = await fixture(t, { keys: ["left", "right"] })
  const plugin = await PotatocatPlugin({})
  let key = "left"
  const loader = await plugin.auth.loader(async () => ({ type: "api", key, metadata: { baseUrl: url } }))
  const endpoint = url + "/v1/responses"
  const call = async (input, session) => {
    const r = await loader.fetch(endpoint, {
      method: "POST", headers: { "x-magpie-session": session },
      body: JSON.stringify({ model, stream: false, input }), signal: AbortSignal.timeout(10000),
    })
    assert.equal(r.status, 200)
    return r.json()
  }
  const stored = (id, method) => fetch(endpoint + "/" + id, { method, headers: { "x-api-key": key } })
  const input = [message("user", "begin")]
  const first = await call(input, "one")
  assert.deepEqual(await (await stored(first.id, "GET")).json(), first)
  key = "right"
  assert.equal((await stored(first.id, "GET")).status, 404)
  assert.equal((await stored(first.id, "DELETE")).status, 404)
  input.push(...first.output, message("user", "continue"))
  const right = await call(input, "one")
  assert.equal(right.previous_response_id, null)
  assert.equal((await stored(right.id, "GET")).status, 200)
  const next = [...input, ...right.output, message("user", "next")]
  assert.equal((await call(next, "two")).previous_response_id, null)
  assert.equal((await (await stored(right.id, "DELETE")).json()).deleted, true)
  assert.equal((await stored(right.id, "GET")).status, 404)
  // Only an automatically synthesized parent may fall back to the original input.
  assert.equal((await call(next, "one")).previous_response_id, null)
})

test("warmup stores parent and input before a subsequent turn", async t => {
  const { url, post } = await fixture(t)
  const first = await (await post({ input: "original" })).json()
  const ws = new WebSocket(url.replace("http:", "ws:") + "/v1/responses")
  t.after(() => ws.close())
  await once(ws, "open")
  const done = new Promise((resolve, reject) => {
    ws.onmessage = ({ data }) => {
      const event = JSON.parse(data)
      if (event.type === "error" || event.type === "response.failed") reject(Error(data))
      if (event.type === "response.completed") resolve(event.response)
    }
  })
  ws.send(JSON.stringify({ type: "response.create", generate: false, model,
    previous_response_id: first.id, input: "queued" }))
  const warm = await done
  assert.equal(warm.previous_response_id, first.id)
  assert.deepEqual(warm.output, [])
  const result = await (await post({ previous_response_id: warm.id, input: "last", instructions: "restart" })).json()
  assert.match(result.output[0].content[0].text, /original[\s\S]*queued[\s\S]*last/)
})

test("hot delta, full history verification, branch, tool disabling and gzip stream", async t => {
  const { url, post } = await fixture(t)
  const first = await (await post({ input: "start", tools: [tool], tool_choice: "none" })).json()
  assert.equal(first.output[0].type, "message")
  const second = await (await post({ input: "new", previous_response_id: first.id, tool_choice: "none" })).json()
  const full = [message("user", "start"), ...first.output, message("user", "new"), ...second.output, message("user", "third")]
  const third = await (await post({ input: full, tool_choice: "none" }, { "x-session-id": first.id })).json()
  assert.match(third.output[0].content[0].text, /^reply-3:third$/)
  const branch = await post({ input: "branch", previous_response_id: first.id, stream: true }, { "accept-encoding": "gzip" })
  assert.equal(branch.headers.get("content-encoding"), "gzip")
  const stream = await branch.text()
  assert.match(stream, /event: response.completed/)
  assert.match(stream, /branch/)
  assert.doesNotMatch(stream, /third/)
  const { counters } = await fetch(url + "/metrics").then(r => r.json())
  assert.equal(counters.delta_hits, 1)
  assert.equal(counters.history_loads, 1)
})

test("a delayed tool transcript never leaks into final SSE items or stored output", async t => {
  const { dir, url, post } = await fixture(t)
  const call = { type: "tool_use", id: "read_1", name: "mcp__tools__read", input: {} }
  await writeFile(join(dir, "tool-reply.json"), JSON.stringify({
    delayed: true, message: { id: "msg_read", model, content: [call] },
  }))
  const first = await (await post({ input: "start", tools: [tool] })).json()
  assert.deepEqual(first.output.map(item => item.call_id), [call.id])

  const response = await post({
    stream: true, previous_response_id: first.id, potatocat_reuse_tools: true,
    input: [{ type: "function_call_output", call_id: call.id, output: "ok" }],
  })
  assert.equal(response.status, 200)
  const events = (await response.text()).split("\n").filter(line => line.startsWith("data: "))
    .map(line => JSON.parse(line.slice(6)))
  for (const type of ["response.output_item.added", "response.output_item.done"]) {
    assert.deepEqual(events.filter(e => e.type === type).map(e => e.item.type), ["message"])
  }
  assert.equal(events.at(-1).type, "response.completed")
  const final = events.at(-1).response
  assert.deepEqual(final.output.map(item => item.type), ["message"])
  assert.equal(final.output[0].content[0].text, "reply-1:start")
  const stored = await fetch(url + "/v1/responses/" + final.id).then(r => r.json())
  assert.deepEqual(stored.output, final.output)
})

test("account routing honors quota, shared capacity and parked tools", async t => {
  const { url, post, dir } = await fixture(t, { accounts: [["high", 95], ["low", 10], ["zero", 100]] })
  const usage = await fetch(url + "/v1/usage").then(r => r.json())
  assert.deepEqual(usage.providers.map(p => p.windows[0].used_percent), [95, 10, 100])
  assert.equal((await fetch(url + "/readyz")).status, 200)
  const turn = await (await post({ input: "begin", tools: [tool] })).json()
  assert.equal(turn.output[0].type, "function_call")
  assert.equal((await fetch(url + "/readyz")).status, 503)
  assert.equal((await post({ input: "side" })).status, 503)
  const resumed = await post({
    previous_response_id: turn.id, potatocat_reuse_tools: true,
    input: [{ type: "function_call_output", call_id: turn.output[0].call_id, output: "result" }],
  })
  assert.equal(resumed.status, 200)
  assert.equal((await resumed.json()).status, "completed")
  assert.equal((await readdir(join(dir, "low", "projects/fake"))).length, 1)
  assert.deepEqual(await readdir(join(dir, "high")), [])
  assert.equal((await fetch(url + "/readyz")).status, 200)
})

test("equally available accounts rotate within the single global slot", async t => {
  const { dir, post } = await fixture(t, { accounts: [["first", 10], ["second", 10]] })
  for (const input of ["one", "two"]) {
    assert.equal((await (await post({ input })).json()).status, "completed")
  }
  for (const name of ["first", "second"]) {
    assert.equal((await readdir(join(dir, name, "projects/fake"))).length, 1)
  }
})
