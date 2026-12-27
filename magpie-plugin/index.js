import { createHash } from "node:crypto"
import { gzipSync, zstdCompressSync as nodeZstdCompressSync, zstdDecompressSync } from "node:zlib"

const PROVIDER_ID = "potatocat"
const DEFAULT_BASE_URL = "http://127.0.0.1:3426"
const COMPRESS_MIN_BYTES = 512
const MAX_SESSIONS = 64
const SESSION_TTL_MS = 24 * 60 * 60 * 1000
const MAX_WS_SOCKETS = 8
const WS_IDLE_MS = 5 * 60 * 1000
const WS_CONNECT_TIMEOUT_MS = 5000
const WS_FAIL_COOLDOWN_MS = 60 * 1000

const EFFORT_VARIANTS = Object.fromEntries(
  ["low", "medium", "high", "max"].map((effort) => [effort, { reasoningEffort: effort }]),
)

function modelSpecFromServer(item) {
  const id = String(item?.id || "").trim()
  const name = String(item?.name || "").trim() || DEFAULT_MODELS[id]?.name || id
  const efforts = Array.isArray(item?.reasoning_efforts) && item.reasoning_efforts.length
    ? item.reasoning_efforts.filter((e) => typeof e === "string" && e.trim())
    : null
  const variants = efforts
    ? Object.fromEntries(efforts.map((effort) => [effort, { reasoningEffort: effort }]))
    : (item?.reasoning === false ? {} : EFFORT_VARIANTS)
  const inputMods = Array.isArray(item?.input_modalities) && item.input_modalities.length
    ? item.input_modalities
    : ["text", "image"]
  const outputMods = Array.isArray(item?.output_modalities) && item.output_modalities.length
    ? item.output_modalities
    : ["text"]
  const context = Number(item?.context_length) > 0 ? Number(item.context_length) : 1000000
  const output = Number(item?.max_output_tokens) > 0 ? Number(item.max_output_tokens) : 128000
  return {
    id,
    name,
    provider: { npm: "@ai-sdk/openai" },
    reasoning: item?.reasoning !== false,
    tool_call: true,
    attachment: inputMods.includes("image"),
    modalities: { input: inputMods, output: outputMods },
    limit: { context, output },
    variants,
    ...(typeof item?.release_date === "string" && item.release_date ? { release_date: item.release_date } : {}),
  }
}

function defaultModelSpec(id, name) {
  return {
    id,
    name: name || id,
    provider: { npm: "@ai-sdk/openai" },
    reasoning: true,
    tool_call: true,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text"] },
    limit: { context: 1000000, output: 128000 },
    variants: EFFORT_VARIANTS,
  }
}

const DEFAULT_MODELS = {
  "claude-opus-4-6": defaultModelSpec("claude-opus-4-6", "Claude Opus 4.6"),
  "claude-sonnet-4-6": defaultModelSpec("claude-sonnet-4-6", "Claude Sonnet 4.6"),
  "claude-haiku-4-5": defaultModelSpec("claude-haiku-4-5", "Claude Haiku 4.5"),
}

function normalizeBaseUrl(raw) {
  let url = String(raw || "").trim()
  if (!url) return DEFAULT_BASE_URL
  if (!/^https?:\/\//i.test(url)) url = "http://" + url
  url = url.replace(/\/+$/, "")
  for (const suffix of ["/v1/responses", "/v1/messages", "/v1/chat/completions", "/v1/models", "/responses", "/v1"]) {
    if (url.endsWith(suffix)) {
      url = url.slice(0, -suffix.length)
      break
    }
  }
  return url || DEFAULT_BASE_URL
}

function toWsUrl(baseUrl) {
  const normalized = normalizeBaseUrl(baseUrl)
  if (normalized.startsWith("https://")) return "wss://" + normalized.slice("https://".length) + "/v1/responses"
  if (normalized.startsWith("http://")) return "ws://" + normalized.slice("http://".length) + "/v1/responses"
  return "ws://" + normalized + "/v1/responses"
}

function getAccountCredentials(auth) {
  const key = auth?.type === "oauth" ? auth.access : auth?.key
  const baseUrl = normalizeBaseUrl(auth?.metadata?.baseUrl || process.env.POTATOCAT_BASE_URL || DEFAULT_BASE_URL)
  return { key: String(key || "").trim(), baseUrl }
}

function compressZstd(bytes) {
  if (typeof globalThis.Bun?.zstdCompressSync === "function") {
    return globalThis.Bun.zstdCompressSync(bytes, { level: 3 })
  }
  if (typeof nodeZstdCompressSync === "function") {
    return nodeZstdCompressSync(bytes)
  }
  return null
}

function compressBody(jsonText, enableZstd) {
  const raw = Buffer.from(jsonText, "utf8")
  if (!enableZstd || raw.byteLength < COMPRESS_MIN_BYTES) {
    return { body: raw, encoding: null }
  }
  const zstd = compressZstd(raw)
  if (zstd && zstd.byteLength < raw.byteLength) {
    return { body: zstd, encoding: "zstd" }
  }
  const gz = gzipSync(raw)
  if (gz.byteLength < raw.byteLength) {
    return { body: gz, encoding: "gzip" }
  }
  return { body: raw, encoding: null }
}

function sha256(text) {
  return createHash("sha256").update(text).digest("hex")
}

function stableJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value)
  if (Array.isArray(value)) return "[" + value.map(stableJson).join(",") + "]"
  const keys = Object.keys(value).sort()
  return "{" + keys.map((k) => JSON.stringify(k) + ":" + stableJson(value[k])).join(",") + "}"
}

function normalizeInputItems(raw) {
  if (raw == null) return []
  if (typeof raw === "string") {
    return [{ type: "message", role: "user", content: [{ type: "input_text", text: raw }] }]
  }
  if (Array.isArray(raw)) return raw
  return [raw]
}

function normalizeContentParts(content) {
  if (content == null) return []
  if (typeof content === "string") return [{ t: "text", v: content }]
  if (!Array.isArray(content)) return [{ t: "other", v: stableJson(content) }]
  const parts = []
  for (const part of content) {
    if (!part || typeof part !== "object") continue
    const ptype = part.type || ""
    if (ptype === "input_text" || ptype === "output_text" || ptype === "text") {
      parts.push({ t: "text", v: String(part.text ?? "") })
    } else if (ptype === "input_image") {
      const url = typeof part.image_url === "string" ? part.image_url : String(part.image_url?.url ?? "")
      parts.push({ t: "image", v: sha256(url) })
    } else {
      parts.push({ t: ptype, v: stableJson(part) })
    }
  }
  return parts
}

function fingerprintItem(item) {
  if (!item || typeof item !== "object") return sha256(stableJson(item))
  const type = item.type || ""
  if (type === "function_call") {
    let args = item.arguments ?? "{}"
    if (typeof args === "string") {
      try {
        args = stableJson(JSON.parse(args))
      } catch {
        // keep raw string
      }
    } else {
      args = stableJson(args)
    }
    return sha256(`fc:${item.call_id || item.id || ""}:${item.name || ""}:${args}`)
  }
  if (type === "function_call_output") {
    const out = typeof item.output === "string" ? item.output : stableJson(item.output ?? "")
    return sha256(`fco:${item.call_id || ""}:${out}`)
  }
  if (type === "reasoning") {
    const summary = Array.isArray(item.summary)
      ? item.summary.map((part) => String(part?.text ?? "")).join("\n")
      : ""
    return sha256(`r:${summary}`)
  }
  const role = item.role || "user"
  return sha256(`m:${role}:${stableJson(normalizeContentParts(item.content))}`)
}

function normalizeFingerprintList(items) {
  const hashes = []
  const indices = []
  for (let i = 0; i < items.length; i++) {
    if (items[i] && typeof items[i] === "object" && items[i].type === "reasoning") continue
    hashes.push(fingerprintItem(items[i]))
    indices.push(i)
  }
  return { hashes, indices }
}

class IncrementalStateStore {
  constructor() {
    this.entries = new Map()
  }

  get(key) {
    const entry = this.entries.get(key)
    if (!entry) return null
    if (Date.now() - entry.updatedAt > SESSION_TTL_MS) {
      this.entries.delete(key)
      return null
    }
    this.entries.delete(key)
    this.entries.set(key, entry)
    return entry
  }

  set(key, value) {
    this.entries.delete(key)
    this.entries.set(key, { ...value, updatedAt: Date.now() })
    while (this.entries.size > MAX_SESSIONS) {
      const oldest = this.entries.keys().next().value
      this.entries.delete(oldest)
    }
  }

  delete(key) {
    this.entries.delete(key)
  }
}

class SessionWsPool {
  constructor() {
    this.sockets = new Map()
    this.wsDisabledUntil = new Map()
  }

  isTemporarilyDisabled(baseUrl) {
    const until = this.wsDisabledUntil.get(baseUrl) || 0
    return Date.now() < until
  }

  markFailed(baseUrl) {
    this.wsDisabledUntil.set(baseUrl, Date.now() + WS_FAIL_COOLDOWN_MS)
  }

  closeEntry(poolKey) {
    const entry = this.sockets.get(poolKey)
    if (!entry) return
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    this.sockets.delete(poolKey)
    try {
      if (entry.ws && (entry.ws.readyState === WebSocket.OPEN || entry.ws.readyState === WebSocket.CONNECTING)) {
        entry.ws.close()
      }
    } catch {
      // ignore close errors
    }
  }

  touchIdle(poolKey, entry) {
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    entry.idleTimer = setTimeout(() => {
      if (this.sockets.get(poolKey) === entry && !entry.busy) {
        this.closeEntry(poolKey)
      }
    }, WS_IDLE_MS)
    entry.idleTimer.unref?.()
  }

  async acquire(poolKey, wsUrl, headers) {
    let entry = this.sockets.get(poolKey)
    if (entry && entry.ws.readyState === WebSocket.OPEN) {
      if (entry.idleTimer) clearTimeout(entry.idleTimer)
      this.sockets.delete(poolKey)
      this.sockets.set(poolKey, entry)
      return entry
    }
    if (entry) {
      this.closeEntry(poolKey)
    }
    while (this.sockets.size >= MAX_WS_SOCKETS) {
      let evicted = false
      for (const [candidateKey, candidate] of this.sockets) {
        if (!candidate.busy) {
          this.closeEntry(candidateKey)
          evicted = true
          break
        }
      }
      if (!evicted) break
    }

    const ws = await this.openSocket(wsUrl, headers)
    entry = {
      ws,
      busy: false,
      queue: Promise.resolve(),
      idleTimer: null,
    }
    ws.addEventListener("close", () => {
      if (this.sockets.get(poolKey) === entry) {
        if (entry.idleTimer) clearTimeout(entry.idleTimer)
        this.sockets.delete(poolKey)
      }
    })
    this.sockets.set(poolKey, entry)
    return entry
  }

  openSocket(wsUrl, headers) {
    return new Promise((resolve, reject) => {
      if (typeof WebSocket !== "function") {
        reject(new Error("WebSocket unavailable in runtime"))
        return
      }
      let settled = false
      let ws
      try {
        ws = new WebSocket(wsUrl, { headers })
        ws.binaryType = "arraybuffer"
      } catch (err) {
        reject(err)
        return
      }
      const timer = setTimeout(() => {
        if (settled) return
        settled = true
        try {
          ws.close()
        } catch {}
        reject(new Error("WebSocket connect timeout"))
      }, WS_CONNECT_TIMEOUT_MS)
      timer.unref?.()

      const onOpen = () => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        cleanup()
        resolve(ws)
      }
      const onError = (ev) => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        cleanup()
        reject(new Error(ev?.message || "WebSocket handshake failed"))
      }
      const onClose = () => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        cleanup()
        reject(new Error("WebSocket closed during handshake"))
      }
      const cleanup = () => {
        ws.removeEventListener("open", onOpen)
        ws.removeEventListener("error", onError)
        ws.removeEventListener("close", onClose)
      }
      ws.addEventListener("open", onOpen)
      ws.addEventListener("error", onError)
      ws.addEventListener("close", onClose)
    })
  }
}

function sseChunk(eventName, dataText) {
  return `event: ${eventName}\ndata: ${dataText}\n\n`
}

function buildTurnPayload(parsedBody, sessionState, enableIncremental) {
  const instructions = String(parsedBody.instructions ?? "").trim()
  const instructionsHash = sha256(instructions)
  const toolsHash = sha256(stableJson(parsedBody.tools ?? []))
  const inputItems = normalizeInputItems(parsedBody.input)
  const { hashes: incomingHashes, indices } = normalizeFingerprintList(inputItems)

  if (
    enableIncremental &&
    !parsedBody.previous_response_id &&
    sessionState &&
    sessionState.instructionsHash === instructionsHash &&
    incomingHashes.length > sessionState.itemHashes.length
  ) {
    let matched = true
    for (let i = 0; i < sessionState.itemHashes.length; i++) {
      if (incomingHashes[i] !== sessionState.itemHashes[i]) {
        matched = false
        break
      }
    }
    if (matched) {
      const startOriginalIndex = indices[sessionState.itemHashes.length]
      const deltaItems = inputItems.slice(startOriginalIndex)
      const payload = {
        ...parsedBody,
        previous_response_id: sessionState.responseId,
        input: deltaItems,
      }
      if (parsedBody.tools?.length && toolsHash === sessionState.toolsHash) {
        delete payload.tools
        payload.potatocat_reuse_tools = true
      }
      return { payload, usedIncremental: true, instructionsHash, incomingHashes, toolsHash }
    }
  }

  return {
    payload: parsedBody,
    usedIncremental: false,
    toolsHash,
    instructionsHash,
    incomingHashes,
  }
}

function recordCompletedTurn(stateStore, stateKey, instructionsHash, incomingHashes, toolsHash, completedResponse) {
  if (!completedResponse || typeof completedResponse.id !== "string" || !completedResponse.id) return
  const outputItems = Array.isArray(completedResponse.output) ? completedResponse.output : []
  const { hashes: outputHashes } = normalizeFingerprintList(outputItems)
  stateStore.set(stateKey, {
    responseId: completedResponse.id,
    toolsHash,
    instructionsHash,
    itemHashes: [...incomingHashes, ...outputHashes],
  })
}

function runWsTurn(pool, poolKey, entry, payloadObj, opts) {
  const { enableZstd, streamMode, signal, onCompleted } = opts
  const wsFrameObj = { type: "response.create", ...payloadObj }
  const frameText = JSON.stringify(wsFrameObj)
  const frameBytes = Buffer.from(frameText, "utf8")

  return new Promise((resolve, reject) => {
    const ws = entry.ws
    if (ws.readyState !== WebSocket.OPEN) {
      reject(new Error("WebSocket not open"))
      return
    }

    let started = false
    let finished = false
    let controller = null
    let releaseTurn = null
    const encoder = new TextEncoder()

    const turnDone = new Promise((res) => {
      releaseTurn = res
    })
    entry.busy = true

    const finishTurn = (closeSocket) => {
      if (finished) return
      finished = true
      ws.removeEventListener("message", onMessage)
      ws.removeEventListener("close", onClose)
      ws.removeEventListener("error", onError)
      signal?.removeEventListener("abort", onAbort)
      entry.busy = false
      if (closeSocket) {
        pool.closeEntry(poolKey)
      } else {
        pool.touchIdle(poolKey, entry)
      }
      releaseTurn?.()
    }

    const onAbort = () => {
      try {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "response.interrupt" }))
        }
      } catch {}
      if (controller) {
        try {
          controller.error(new DOMException("Aborted", "AbortError"))
        } catch {}
      } else if (!started) {
        reject(new DOMException("Aborted", "AbortError"))
      }
      finishTurn(true)
    }

    const onError = () => {
      const err = new Error("WebSocket error during turn")
      if (controller) {
        try {
          controller.error(err)
        } catch {}
      } else if (!started) {
        reject(err)
      }
      finishTurn(true)
    }

    const onClose = () => {
      const err = new Error("WebSocket closed mid-turn")
      if (controller) {
        try {
          controller.error(err)
        } catch {}
      } else if (!started) {
        reject(err)
      }
      finishTurn(true)
    }

    const onMessage = (ev) => {
      if (finished) return
      let raw, parsed
      try {
        raw = typeof ev.data === "string" ? ev.data : zstdDecompressSync(Buffer.from(ev.data), { maxOutputLength: 128 * 1024 * 1024 }).toString("utf8")
        parsed = JSON.parse(raw)
      } catch {
        onError()
        return
      }
      const evType = parsed?.type || ""

      const completed = evType === "response.completed" || evType === "response.incomplete"
      if (!started && evType === "error") {
        const code = parsed?.error?.code || ""
        const status = Number(parsed?.status) || 400
        finishTurn(false)
        resolve({
          retryFull: code === "previous_response_not_found",
          turnDone,
          response: new Response(JSON.stringify({ error: parsed.error || { message: "gateway error" } }), {
            status,
            headers: { "content-type": "application/json" },
          }),
        })
        return
      }

      if (streamMode) {
        if (!started) {
          started = true
          const readable = new ReadableStream({
            start(ctrl) {
              controller = ctrl
              ctrl.enqueue(encoder.encode(sseChunk(evType, raw)))
              if (completed || evType === "response.failed" || evType === "error") {
                if (completed) onCompleted(parsed.response)
                ctrl.close()
                finishTurn(false)
              }
            },
            cancel() {
              onAbort()
            },
          })
          resolve({
            retryFull: false,
            turnDone,
            response: new Response(readable, {
              status: 200,
              headers: {
                "content-type": "text/event-stream",
                "cache-control": "no-cache",
              },
            }),
          })
          return
        }
        try {
          controller?.enqueue(encoder.encode(sseChunk(evType, raw)))
        } catch {}
        if (completed || evType === "response.failed" || evType === "error") {
          if (completed) onCompleted(parsed.response)
          try {
            controller?.close()
          } catch {}
          finishTurn(false)
        }
        return
      }

      if (completed) {
        started = true
        onCompleted(parsed.response)
        finishTurn(false)
        resolve({
          retryFull: false,
          turnDone,
          response: new Response(JSON.stringify(parsed.response), {
            status: 200,
            headers: { "content-type": "application/json" },
          }),
        })
      } else if (evType === "response.failed" || evType === "error") {
        started = true
        finishTurn(false)
        const errPayload = parsed.error || parsed.response?.error || { message: "upstream failed" }
        resolve({
          retryFull: false,
          turnDone,
          response: new Response(JSON.stringify({ error: errPayload }), {
            status: Number(parsed.status) || 502,
            headers: { "content-type": "application/json" },
          }),
        })
      }
    }

    ws.addEventListener("message", onMessage)
    ws.addEventListener("close", onClose)
    ws.addEventListener("error", onError)
    if (signal) {
      if (signal.aborted) {
        onAbort()
        return
      }
      signal.addEventListener("abort", onAbort, { once: true })
    }

    try {
      if (enableZstd && frameBytes.byteLength >= COMPRESS_MIN_BYTES) {
        const compressed = compressZstd(frameBytes)
        if (compressed && compressed.byteLength < frameBytes.byteLength) {
          ws.send(compressed)
          return
        }
      }
      ws.send(frameText)
    } catch (err) {
      finishTurn(true)
      reject(err)
    }
  })
}

function tapSseResponse(res, onCompleted, responseHeaders) {
  if (!res.body) return res
  const decoder = new TextDecoder()
  let buffer = ""
  const transform = new TransformStream({
    transform(chunk, ctrl) {
      ctrl.enqueue(chunk)
      buffer += decoder.decode(chunk, { stream: true })
      let idx
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, idx)
        buffer = buffer.slice(idx + 2)
        if (!block.includes("response.completed") && !block.includes("response.incomplete")) continue
        for (const line of block.split("\n")) {
          if (!line.startsWith("data:")) continue
          const dataText = line.slice(5).trim()
          try {
            const parsed = JSON.parse(dataText)
            if (["response.completed", "response.incomplete"].includes(parsed?.type) && parsed.response) {
              onCompleted(parsed.response)
            }
          } catch {}
        }
      }
    },
    flush() {
      if (!buffer.includes("response.completed") && !buffer.includes("response.incomplete")) return
      for (const line of buffer.split("\n")) {
        if (!line.startsWith("data:")) continue
        try {
          const parsed = JSON.parse(line.slice(5).trim())
          if (["response.completed", "response.incomplete"].includes(parsed?.type) && parsed.response) {
            onCompleted(parsed.response)
          }
        } catch {}
      }
    },
  })
  return new Response(res.body.pipeThrough(transform), {
    status: res.status,
    statusText: res.statusText,
    headers: responseHeaders,
  })
}

async function sendHttpTurn(url, headers, payloadObj, opts) {
  const { enableZstd, signal, onCompleted } = opts
  const jsonText = JSON.stringify(payloadObj)
  const { body, encoding } = compressBody(jsonText, enableZstd)
  const reqHeaders = new Headers(headers)
  reqHeaders.set("content-type", "application/json")
  reqHeaders.delete("content-length")
  if (encoding) {
    reqHeaders.set("content-encoding", encoding)
  } else {
    reqHeaders.delete("content-encoding")
  }

  const res = await fetch(url, {
    method: "POST",
    headers: reqHeaders,
    body,
    signal,
  })

  // fetch has already decoded the body. Do not advertise the wire encoding again.
  const responseHeaders = new Headers(res.headers)
  responseHeaders.delete("content-encoding")
  responseHeaders.delete("content-length")
  const ctype = (res.headers.get("content-type") || "").toLowerCase()
  if (res.ok && ctype.includes("text/event-stream")) {
    return { retryFull: false, response: tapSseResponse(res, onCompleted, responseHeaders) }
  }

  const text = await res.text()
  if (!res.ok) {
    let retryFull = false
    try {
      retryFull = JSON.parse(text)?.error?.code === "previous_response_not_found"
    } catch {}
    return {
      retryFull,
      response: new Response(text, { status: res.status, statusText: res.statusText, headers: responseHeaders }),
    }
  }

  try {
    const json = JSON.parse(text)
    if (json?.id) onCompleted(json)
  } catch {}
  return {
    retryFull: false,
    response: new Response(text, { status: res.status, statusText: res.statusText, headers: responseHeaders }),
  }
}

export const PotatocatPlugin = async (input) => {
  const stateStore = new IncrementalStateStore()
  const wsPool = new SessionWsPool()
  const optionOf = (key, fallback) => {
    const val = input?.magpie?.option?.(PROVIDER_ID, key)
    return typeof val === "boolean" ? val : fallback
  }

  return {
    config: async (cfg) => {
      cfg.provider = cfg.provider ?? {}
      cfg.provider[PROVIDER_ID] = {
        name: "Potatocat",
        npm: "@ai-sdk/openai",
        api: DEFAULT_BASE_URL + "/v1",
        searches: true,
        models: { ...DEFAULT_MODELS },
      }
    },

    provider: {
      id: PROVIDER_ID,
      async models(provider, ctx) {
        const { key, baseUrl } = getAccountCredentials(ctx?.auth)
        if (!baseUrl) return provider.models
        try {
          const headers = new Headers()
          if (key) headers.set("authorization", "Bearer " + key)
          const res = await fetch(baseUrl + "/v1/models", { headers })
          if (!res.ok) return provider.models
          const data = await res.json()
          const items = Array.isArray(data?.data) ? data.data : []
          if (!items.length) return provider.models
          const out = {}
          for (const item of items) {
            const id = String(item?.id || "").trim()
            if (!id) continue
            out[id] = modelSpecFromServer(item)
          }
          return Object.keys(out).length ? out : provider.models
        } catch {
          return provider.models
        }
      },
    },

    "chat.headers": async (hookInput, output) => {
      if (hookInput?.sessionID) {
        output.headers["x-potatocat-session"] = String(hookInput.sessionID)
      }
    },

    auth: {
      provider: PROVIDER_ID,
      usage: async (getAuth) => {
        const auth = await getAuth()
        const { key, baseUrl } = getAccountCredentials(auth)
        if (!baseUrl) return { error: "Potatocat gateway URL not configured" }
        const headers = new Headers()
        if (key) headers.set("authorization", "Bearer " + key)
        const res = await fetch(baseUrl + "/v1/usage", { headers })
        if (!res.ok) return { error: `HTTP ${res.status}` }
        const data = await res.json()
        const allWindows = data?.providers?.length > 1
          ? data.providers.flatMap(p => p.windows.map(w => ({ ...w, name: p.provider + " · " + w.name })))
          : data?.windows
        const windows = Array.isArray(allWindows)
          ? allWindows.map((w) => ({
              name: String(w?.name || w?.kind || "Usage"),
              used: typeof w?.used_percent === "number" && Number.isFinite(w.used_percent) ? w.used_percent : null,
              ...(typeof w?.resets_at === "number" && w.resets_at > 0 ? { resetsAt: w.resets_at } : {}),
              ...(typeof w?.span_secs === "number" && w.span_secs > 0 ? { span: w.span_secs } : {}),
              ...(typeof w?.model === "string" && w.model ? { model: w.model } : {}),
            }))
          : []
        let host = baseUrl
        try {
          host = new URL(baseUrl).host
        } catch {}
        return {
          plan: "Claude Code",
          user: host,
          windows,
        }
      },
      options: [
        {
          key: "transport_ws",
          label: "WebSocket transport",
          description: "Prefer persistent WebSocket to Potatocat (auto-falls back to HTTP + zstd)",
          labels: { zh: "WebSocket 长连接传输" },
          descriptions: { zh: "优先复用 WebSocket 长连接发往土豆喵（不可用时自动降级 HTTP + zstd）" },
          default: true,
        },
        {
          key: "compress_zstd",
          label: "zstd compression",
          description: "Compress requests and negotiate compressed WebSocket responses",
          labels: { zh: "zstd 双向压缩" },
          descriptions: { zh: "压缩上行请求，并协商 WebSocket 下行压缩" },
          default: true,
        },
        {
          key: "incremental",
          label: "Incremental previous_response_id",
          description: "Diff conversation history locally and send only new turn items",
          labels: { zh: "previous_response_id 增量发送" },
          descriptions: { zh: "本地做历史前缀比对，仅发送本轮新增输入，省跨境上行流量" },
          default: true,
        },
      ],
      methods: [
        {
          type: "api",
          label: "Potatocat Gateway",
          prompts: [
            {
              type: "text",
              key: "baseUrl",
              message: "Potatocat Gateway URL (e.g. http://100.x.x.x:3426)",
              placeholder: "http://100.x.x.x:3426",
              validate: (value) => {
                const trimmed = String(value || "").trim()
                if (!trimmed) return "Gateway URL is required"
                try {
                  new URL(/^https?:\/\//i.test(trimmed) ? trimmed : "http://" + trimmed)
                  return undefined
                } catch {
                  return "Invalid URL"
                }
              },
            },
          ],
        },
      ],
      loader: async (getAuth) => {
        const initialAuth = await getAuth()
        const initialCreds = getAccountCredentials(initialAuth)
        return {
          apiKey: initialCreds.key || "potatocat",
          baseURL: initialCreds.baseUrl + "/v1",
          async fetch(rawUrl, init = {}) {
            const auth = await getAuth()
            const { key, baseUrl } = getAccountCredentials(auth)
            const targetUrl = new URL(String(rawUrl))
            const pathname = targetUrl.pathname
            const isResponsesPost =
              String(init.method || "GET").toUpperCase() === "POST" &&
              (pathname.endsWith("/responses") || pathname.endsWith("/v1/responses"))

            const reqHeaders = new Headers(init.headers || {})
            if (key) {
              reqHeaders.set("authorization", "Bearer " + key)
            }

            if (!isResponsesPost || !init.body) {
              const rewritten = baseUrl + pathname + targetUrl.search
              return fetch(rewritten, { ...init, headers: reqHeaders })
            }

            const bodyText =
              typeof init.body === "string"
                ? init.body
                : init.body instanceof Uint8Array
                  ? Buffer.from(init.body).toString("utf8")
                  : String(init.body)

            let parsedBody
            try {
              parsedBody = JSON.parse(bodyText)
            } catch {
              return fetch(baseUrl + "/v1/responses", { ...init, headers: reqHeaders })
            }

            const sessionKey =
              ["x-potatocat-session", "x-magpie-session", "x-session-id", "session_id"]
                .map(name => reqHeaders.get(name)?.trim()).find(Boolean) ||
              String(parsedBody.prompt_cache_key || "").trim() ||
              "default"
            const model = String(parsedBody.model || "claude-opus-4-6")
            const authorization = reqHeaders.get("authorization") || ""
            const apiKey = reqHeaders.get("x-api-key") || ""
            const identity = sha256(JSON.stringify([authorization, apiKey]))
            const stateKey = JSON.stringify([baseUrl, identity, sessionKey, model])

            const enableWs = optionOf("transport_ws", true)
            const enableZstd = optionOf("compress_zstd", true)
            const enableIncremental = optionOf("incremental", true)
            const streamMode = parsedBody.stream !== false

            const plan = buildTurnPayload(parsedBody, stateStore.get(stateKey), enableIncremental)
            if (plan.usedIncremental) {
              const saved = Buffer.byteLength(bodyText) - Buffer.byteLength(JSON.stringify(plan.payload))
              if (saved > 0) plan.payload.potatocat_saved_bytes = saved
            }
            const onCompleted = (completedResponse) => {
              if (parsedBody.previous_response_id || !enableIncremental) return
              recordCompletedTurn(stateStore, stateKey, plan.instructionsHash, plan.incomingHashes, plan.toolsHash, completedResponse)
            }

            const tryWs = enableWs && !wsPool.isTemporarilyDisabled(baseUrl)
            if (tryWs) {
              const wsUrl = toWsUrl(baseUrl)
              const wsHeaders = {}
              if (authorization) wsHeaders.authorization = authorization
              if (apiKey) wsHeaders["x-api-key"] = apiKey
              if (enableZstd) wsHeaders["x-potatocat-accept-encoding"] = "zstd"
              if (sessionKey) wsHeaders["x-potatocat-session"] = sessionKey
              const poolKey = JSON.stringify([wsUrl, identity, sessionKey, enableZstd])
              try {
                const entry = await wsPool.acquire(poolKey, wsUrl, wsHeaders)
                let outcome
                const prevQueue = entry.queue
                let releaseQueue
                entry.queue = new Promise((r) => {
                  releaseQueue = r
                })
                await prevQueue
                try {
                  const activeEntry =
                    entry.ws.readyState === WebSocket.OPEN
                      ? entry
                      : await wsPool.acquire(poolKey, wsUrl, wsHeaders)
                  outcome = await runWsTurn(wsPool, poolKey, activeEntry, plan.payload, {
                    enableZstd,
                    streamMode,
                    signal: init.signal,
                    onCompleted,
                  })
                  if (outcome.retryFull && plan.usedIncremental) {
                    stateStore.delete(stateKey)
                    const retryEntry = await wsPool.acquire(poolKey, wsUrl, wsHeaders)
                    outcome = await runWsTurn(wsPool, poolKey, retryEntry, parsedBody, {
                      enableZstd,
                      streamMode,
                      signal: init.signal,
                      onCompleted,
                    })
                  }
                  outcome.turnDone.finally(() => releaseQueue())
                } catch (err) {
                  releaseQueue()
                  throw err
                }
                return outcome.response
              } catch (err) {
                if (err?.name === "AbortError") throw err
                wsPool.markFailed(baseUrl)
              }
            }

            const httpUrl = baseUrl + "/v1/responses"
            const first = await sendHttpTurn(httpUrl, reqHeaders, plan.payload, {
              enableZstd,
              signal: init.signal,
              onCompleted,
            })
            if (first.retryFull && plan.usedIncremental) {
              stateStore.delete(stateKey)
              const retry = await sendHttpTurn(httpUrl, reqHeaders, parsedBody, {
                enableZstd,
                signal: init.signal,
                onCompleted,
              })
              return retry.response
            }
            return first.response
          },
        }
      },
    },
  }
}

export default PotatocatPlugin
