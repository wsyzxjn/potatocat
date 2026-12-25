import assert from "node:assert/strict"
import { execFileSync, spawn } from "node:child_process"
import { once } from "node:events"
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises"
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

async function gateway(t, dir, apiPort) {
  const listener = tcpServer().listen(0, "127.0.0.1")
  await once(listener, "listening")
  const addr = "127.0.0.1:" + listener.address().port
  await new Promise(resolve => listener.close(resolve))
  const binary = resolve(import.meta.dirname, "../fixtures/claude.py")
  const config = join(dir, "gateway.toml")
  await writeFile(join(dir, "emulate-port"), String(apiPort))
  await writeFile(config, [
    "[server]", "listen=" + JSON.stringify(addr),
    "[store]", "state_dir=" + JSON.stringify(dir),
    "[claude_code]", "config_dir=" + JSON.stringify(dir), "binary=" + JSON.stringify(binary),
    "max_concurrent=1", "ready_timeout_secs=5", "turn_timeout_secs=10",
    "enable_tap=false", "auto_discover_models=false", 'warmup_mode="off"',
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
  const send = WebSocket.prototype.send
  t.mock.method(WebSocket.prototype, "send", function (data) {
    if (!sockets.has(this)) {
      sockets.add(this)
      this.addEventListener("message", ({ data }) => {
        const event = JSON.parse(data)
        if (event.type === "response.completed") completed.push(event.response)
      })
    }
    const frame = JSON.parse(typeof data === "string" ? data : zstdDecompressSync(data))
    frames.push({ parent: frame.previous_response_id, count: frame.input.length, compressed: typeof data !== "string" })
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
  assert.ok(frames.some(frame => frame.compressed), "zstd was never used")
  assert.equal(completed.at(-1).output.at(-1).content[0].text, "done")
  t.diagnostic(received.length + " requests, " + callCount + " calls, one PTY, one WebSocket")
}
