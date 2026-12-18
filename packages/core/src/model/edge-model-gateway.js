import http from 'node:http'
import https from 'node:https'
import { randomBytes, timingSafeEqual } from 'node:crypto'
import { pipeline } from 'node:stream/promises'
import { CHECK_EVERY, loopStart, runawayVerdict } from '../policy/repetition.js'

// A local OpenAI-compatible relay between the kernel and the edge model service.
// Decoding-level help for small models lives here instead of inside the kernel, because the kernel's ctx.abort()
// ends the whole run while this relay can shape one response:
//   - think, then act: when the thinking loops, runs past its budget, or ends without a reply or
//     a tool call, the relay stops it and asks the model once more for the same response with
//     its thinking so far closed and thinking turned off, and streams that reply into the same
//     message. This is budget forcing (s1; Qwen3's thinking budget ends the thought with a fixed
//     sentence and lets the model answer from it). In the ten-case run four tasks ended with a
//     cut thought and no reply: discarding the thought and asking again only produced another
//     long thought;
//   - earlier thinking stays out of the request: only the latest assistant steps keep their
//     reasoning (Qwen3 and DeepSeek-R1 send no earlier thinking back), so an hour of thought is
//     not replayed to a 1.7B model on every step; the kernel's own session is unchanged;
//   - a reply that loops is cut and closed with finish_reason "stop"; the stream guard extension
//     cleans the stored message;
//   - sampling settings configured on the model (temperature, top_p, top_k, presence_penalty)
//     are applied to every chat request. Nothing is assumed for models that configure none.
const MAX_BODY_BYTES = 32 * 1024 * 1024
const TEXT_TAIL_CHARS = 8192
const hopHeaders = ['connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade', 'content-length', 'host', 'authorization']
const REASONING_FIELDS = ['reasoning_content', 'reasoning', 'reasoning_text']
const SAMPLING = { temperature: 'temperature', topP: 'top_p', topK: 'top_k', presencePenalty: 'presence_penalty' }
// Only the latest assistant step keeps its reasoning upstream. With 3, the peak requests of the
// 20261118 ten-case run carried 3-4 thoughts of 8K-16K characters each (PC-02: 49K characters,
// 30% of an 89K-token prompt), and the steps that think longest are the ones writing deliverables.
export const KEEP_REASONING = 0
// Output tokens of one response, thinking included. Ollama sends a tool call only when it is
// complete, so a call that loops is invisible to the stream checks, and with the kernel's 128K it runs
// until the 10-minute response timeout stops the whole run. Of 1,680 steps in the 20261117-18
// runs, p99 was 9.3K output tokens and two complete, successful calls took 17.6K and 21.5K, so
// the cap sits above those: about 4 minutes at the eval server's 130 tokens per second.
export const RESPONSE_TOKENS = 32768
// The OpenAI-compatible way to turn thinking off for one request; Spark-X2.6 reads the GGUF template
// kwarg, other OpenAI-compatible servers read reasoning_effort.
const ACT_OVERRIDES = { reasoning_effort: 'none', chat_template_kwargs: { thinking_effort: 'none' } }
// A short text preamble before a long thought is not the answer: only this much text (or a tool call)
// means the model replied, so a one-line preamble cannot disable budget forcing.
export const PREAMBLE_CHARS = 200
const ACT_NOTE = '\n\nStop thinking. Act on the reasoning above now: call the next tool or give the answer.'
const equal = (a, b) => typeof a === 'string' && Buffer.byteLength(a) === Buffer.byteLength(b) && timingSafeEqual(Buffer.from(a), Buffer.from(b))

export function samplingOverrides(sampling = {}) {
  return Object.fromEntries(Object.entries(SAMPLING).filter(([key]) => typeof sampling[key] === 'number').map(([key, field]) => [field, sampling[key]]))
}

/** The request sent upstream: configured sampling, thinking effort, and earlier reasoning stripped before it is cached. */
export function upstreamRequest(request, overrides = {}, { thinkingEffort } = {}) {
  const effort = thinkingEffort === undefined ? {} : { chat_template_kwargs: { ...(request.chat_template_kwargs || {}), thinking_effort: thinkingEffort } }
  if (!Array.isArray(request.messages)) return { ...request, ...overrides, ...effort }
  const lastUser = request.messages.findLastIndex(message => message.role === 'user')
  const steps = request.messages.flatMap((message, index) => message.role === 'assistant' && index > lastUser ? [index] : [])
  const keep = new Set(KEEP_REASONING > 0 ? steps.slice(-KEEP_REASONING) : [])
  const messages = request.messages.map((message, index) => {
    if (message.role !== 'assistant' || keep.has(index) || !REASONING_FIELDS.some(field => field in message)) return message
    return Object.fromEntries(Object.entries(message).filter(([field]) => !REASONING_FIELDS.includes(field)))
  })
  return { ...request, ...overrides, ...effort, messages, ...outputLimit(request) }
}

function outputLimit(request) {
  const field = 'max_completion_tokens' in request ? 'max_completion_tokens' : 'max_tokens'
  const asked = Number(request[field])
  return { [field]: Number.isFinite(asked) && asked > 0 ? Math.min(asked, RESPONSE_TOKENS) : RESPONSE_TOKENS }
}

/** The follow-up that turns a thought into an action: the thought so far, closed, and thinking off. */
export function actRequest(request, thinking, field = 'reasoning') {
  return { ...request, ...ACT_OVERRIDES, messages: [...request.messages, { role: 'assistant', content: '', [field]: `${thinking.trimEnd()}${ACT_NOTE}` }] }
}

/**
 * Watches an OpenAI chat-completions SSE stream. `push(line)` returns the verdict once the
 * response runs away; `state()` tells what the response holds so far.
 */
export function streamWatcher() {
  let thinking = '', text = '', field = null, toolCalls = false, checked = 0, verdict = null
  return {
    push(line) {
      if (verdict || !line.startsWith('data:')) return verdict
      const data = line.slice(5).trim()
      if (!data || data === '[DONE]') return null
      let delta
      try { delta = JSON.parse(data).choices?.[0]?.delta } catch { return null }
      if (!delta) return null
      for (const name of REASONING_FIELDS) if (typeof delta[name] === 'string' && delta[name]) { thinking += delta[name]; field ||= name }
      if (typeof delta.content === 'string') {
        text += delta.content
        // The reply text is only inspected for trailing loops and a preamble: an 8 KB rolling tail is enough.
        if (text.length > TEXT_TAIL_CHARS) text = text.slice(-TEXT_TAIL_CHARS)
      }
      if (Array.isArray(delta.tool_calls) && delta.tool_calls.length) toolCalls = true
      if (thinking.length + text.length - checked < CHECK_EVERY) return null
      checked = thinking.length + text.length
      verdict = runawayVerdict({ thinking, text })
      return verdict
    },
    state: () => ({ thinking, text, field, answered: toolCalls || text.trim().length >= PREAMBLE_CHARS }),
  }
}

const finishReason = line => {
  if (!line.startsWith('data:')) return null
  const data = line.slice(5).trim()
  if (data === '[DONE]') return 'done'
  try { return JSON.parse(data).choices?.[0]?.finish_reason || null } catch { return null }
}

/** Ends a relayed response the way a model does, so the kernel stores a finished message (no run abort). */
function closeStream(res, meta) {
  if (!res.writableEnded) res.end(`\ndata: ${JSON.stringify({ ...meta.value, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`)
}

export async function createEdgeModelGateway({ profile, key, providerHeaders, sampling, thinkingEffort, onRunaway, signal }) {
  const upstream = new URL(profile.baseUrl), token = randomBytes(32).toString('hex')
  if (!['http:', 'https:'].includes(upstream.protocol)) throw new Error('端侧模型网关地址无效')
  signal?.throwIfAborted()
  const overrides = samplingOverrides(sampling)
  const active = new Set()
  let closed = false
  const server = http.createServer((req, res) => { void handle(req, res).catch(() => res.destroy()) })

  function send(target, headers, body, controller) {
    return new Promise((resolve, reject) => {
      const transport = target.protocol === 'https:' ? https : http
      const request = transport.request(target, { method: 'POST', headers: { ...headers, 'content-length': Buffer.byteLength(body) }, signal: controller.signal }, resolve)
      request.once('error', reject)
      request.end(body)
    })
  }

  /**
   * Relays one upstream SSE response. With `hold`, a response whose thinking runs away or that
   * ends without a reply or tool call is not finished here: the result asks for the action step.
   */
  function relay(response, res, { hold, meta }) {
    const watcher = streamWatcher()
    return new Promise((resolve, reject) => {
      let pending = '', held = false, done = false, paused = false
      const finish = outcome => { if (!done) { done = true; response.removeListener('data', onData); resolve(outcome) } }
      const take = line => {
        if (held || done) return
        if (line.startsWith('data:') && !meta.value) { try { const parsed = JSON.parse(line.slice(5)); meta.value = { id: parsed.id, object: parsed.object, created: parsed.created, model: parsed.model } } catch { /* keep looking */ } }
        // The kernel stores exactly what the watcher judged, so the stream guard reaches the same verdict.
        const verdict = watcher.push(line), state = watcher.state()
        if (!verdict && hold && finishReason(line) && !state.answered && state.thinking.trim()) { held = true; return }
        if (!res.write(line + '\n') && !paused) { paused = true; response.pause(); res.once('drain', () => { paused = false; response.resume() }) }
        if (!verdict) return
        response.destroy()
        onRunaway?.(verdict)
        if (hold && !state.answered && (verdict.kind === 'thinking-budget' || verdict.field === 'thinking')) {
          finish({ act: verdict.kind === 'repetition' ? state.thinking.slice(0, loopStart(state.thinking, verdict.unit)) : state.thinking, field: state.field })
        } else { closeStream(res, meta); finish({}) }
      }
      const onData = chunk => {
        pending += chunk
        const lines = pending.split('\n')
        pending = lines.pop()
        for (const line of lines) take(line)
      }
      response.setEncoding('utf8')
      response.on('data', onData)
      response.once('end', () => {
        if (pending) take(pending)
        if (done) return
        if (held) { const state = watcher.state(); finish({ act: state.thinking, field: state.field }); return }
        if (!res.writableEnded) res.end()
        finish({})
      })
      response.once('error', error => { if (done || res.writableEnded) finish({}); else reject(error) })
    })
  }

  async function handle(req, res) {
    const route = new URL(req.url, 'http://localhost'), prefix = upstream.pathname.replace(/\/+$/, '')
    const credential = req.headers.authorization?.replace(/^Bearer /, '')
    if (closed || !equal(credential, token)) { res.writeHead(401); res.end(); return }
    if (req.method !== 'POST' || !route.pathname.startsWith(`${prefix}/`)) { res.writeHead(404); res.end(); return }
    // Buffer chunks (split UTF-8 sequences stay intact) and cap the request body.
    const chunks = []
    let size = 0
    for await (const chunk of req) {
      size += chunk.length
      if (size > MAX_BODY_BYTES) { res.writeHead(413, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ error: { message: 'Edge model gateway request too large' } })); return }
      chunks.push(chunk)
    }
    let body = Buffer.concat(chunks).toString('utf8')
    const chat = route.pathname.endsWith('/chat/completions')
    let request = null
    if (chat) {
      try { request = upstreamRequest(JSON.parse(body), overrides, { thinkingEffort }); body = JSON.stringify(request) } catch { /* forwarded unchanged; upstream reports it */ }
    }
    const target = new URL(upstream.origin); target.pathname = route.pathname; target.search = route.search
    const headers = Object.fromEntries(Object.entries(req.headers).filter(([name]) => !hopHeaders.includes(name)))
    Object.assign(headers, Object.fromEntries(new Headers(providerHeaders)), { host: upstream.host })
    if (key) headers.authorization = `Bearer ${key}`
    const controller = new AbortController(); active.add(controller)
    res.once('close', () => { if (!res.writableEnded) controller.abort() })
    try {
      const response = await send(target, headers, body, controller)
      const forwarded = Object.fromEntries(Object.entries(response.headers).filter(([name]) => !['connection', 'keep-alive', 'transfer-encoding', 'content-length'].includes(name)))
      res.writeHead(response.statusCode, forwarded)
      const streaming = chat && response.statusCode === 200 && String(response.headers['content-type']).includes('text/event-stream')
      if (!streaming) { await pipeline(response, res); return }
      const meta = { value: null }
      const first = await relay(response, res, { hold: Boolean(request?.messages), meta })
      if (first.act === undefined) return
      // The action step: same request, the thought so far closed, thinking off; one attempt.
      let follow
      // A failed action step is a failed response, not a finished one: dropping the connection lets
      // The kernel report it and retry, where a normal stop would end the run with only a thought.
      try { follow = await send(target, headers, JSON.stringify(actRequest(request, first.act, first.field || 'reasoning')), controller) } catch { res.destroy(); return }
      if (follow.statusCode !== 200 || !String(follow.headers['content-type']).includes('text/event-stream')) { follow.resume(); res.destroy(); return }
      res.write('\n')   // ends the event the thought stopped in; the action step's events follow
      await relay(follow, res, { hold: false, meta })
    } catch {
      if (!res.headersSent && !res.destroyed) { res.writeHead(502, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ error: { message: 'Edge model gateway request failed' } })) }
      else res.destroy()
    } finally { controller.abort(); active.delete(controller) }
  }

  const stop = () => {
    closed = true
    for (const controller of active) controller.abort()
    server.closeAllConnections(); server.close()
    return new Promise(resolve => { if (server.listening) server.close(() => resolve()); else resolve() })
  }
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', () => { server.removeListener('error', reject); resolve() }) })
    signal?.addEventListener('abort', stop, { once: true })
    return {
      profile: { ...profile, baseUrl: `http://127.0.0.1:${server.address().port}${upstream.pathname.replace(/\/+$/, '')}`, credentialRef: null },
      providerKey: token,
      async close() { signal?.removeEventListener('abort', stop); await stop() },
    }
  } catch (error) { void stop(); throw error }
}
