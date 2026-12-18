import crypto from 'node:crypto'
import http from 'node:http'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

const MAX_BODY_BYTES = 64 * 1024 * 1024

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let size = 0, settled = false
    const done = (error, value) => {
      if (settled) return
      settled = true
      req.off('data', onData); req.off('end', onEnd); req.off('close', onClose); req.off('aborted', onClose); req.off('error', done)
      if (error) reject(error)
      else resolve(value)
    }
    const onData = chunk => {
      size += chunk.length
      if (size > MAX_BODY_BYTES) {
        done(Object.assign(new Error('请求内容过大'), { status: 413 }))
        req.destroy()
        return
      }
      chunks.push(chunk)
    }
    const onEnd = () => done(null, Buffer.concat(chunks))
    // A client that disconnects mid-upload never sends 'end': reject instead of hanging the handler.
    const onClose = () => { if (!req.complete) done(Object.assign(new Error('请求已中断'), { status: 400, aborted: true })) }
    req.on('data', onData)
    req.on('end', onEnd)
    req.on('close', onClose)
    req.on('aborted', onClose)
    req.on('error', done)
  })
}

function sendError(res, status, message) {
  if (res.headersSent) {
    res.destroy()
    return
  }
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' })
  res.end(JSON.stringify({ error: { message } }))
}

/**
 * 本机按需启动入口：请求和流式响应原样交给 llama-server。
 * 模型休眠与唤醒由 llama-server 原生 sleep-idle-seconds 管理。
 */
export class LocalModelGateway {
  /** @param {{ acquire: (modelId: string, signal: AbortSignal) => Promise<{ runtime: { baseURL: string, token: string }, release: () => void, retry?: () => Promise<boolean> }>, fetchImpl?: typeof fetch }} options */
  constructor({ acquire, fetchImpl = fetch }) {
    this.acquire = acquire
    this.fetchImpl = fetchImpl
    this.server = null
    this.endpoint = null
    this.starting = null
  }

  async start() {
    if (this.endpoint) return this.endpoint
    this.starting ??= new Promise((resolve, reject) => {
      const token = crypto.randomBytes(24).toString('hex')
      const server = http.createServer((req, res) => { void this.handle(req, res, token) })
      server.once('error', reject)
      server.listen(0, '127.0.0.1', () => {
        server.off('error', reject)
        server.unref()
        this.server = server
        this.endpoint = { baseURL: `http://127.0.0.1:${server.address().port}/v1`, token }
        resolve(this.endpoint)
      })
    }).finally(() => { this.starting = null })
    return this.starting
  }

  async handle(req, res, token) {
    const expected = Buffer.from(`Bearer ${token}`)
    const provided = Buffer.from(String(req.headers.authorization || ''))
    if (provided.length !== expected.length || !crypto.timingSafeEqual(provided, expected)) {
      sendError(res, 401, '未授权')
      return
    }
    if (req.method !== 'POST' || req.url !== '/v1/chat/completions') {
      sendError(res, 404, '不支持的接口')
      return
    }
    const controller = new AbortController()
    res.on('close', () => { if (!res.writableFinished) controller.abort() })
    // Aborting must end a pending upstream read: race reads against the abort signal and cancel the reader.
    let onAbort
    const aborted = new Promise((_, reject) => {
      onAbort = () => reject(Object.assign(new Error('请求已取消'), { aborted: true }))
      if (controller.signal.aborted) onAbort()
      else controller.signal.addEventListener('abort', onAbort, { once: true })
    })
    aborted.catch(() => {})
    let lease = null
    try {
      const body = await readBody(req)
      let request
      try { request = JSON.parse(body.toString('utf8')) } catch { /* 交给下面的校验 */ }
      const modelId = String(request?.model || '')
      if (!modelId) throw Object.assign(new Error('请求缺少模型'), { status: 400 })
      lease = await this.acquire(modelId, controller.signal)
      const forward = () => this.fetchImpl(lease.runtime.baseURL + req.url.slice('/v1'.length), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: String(req.headers.accept || '*/*'),
          Authorization: `Bearer ${lease.runtime.token}`,
        },
        body,
        signal: controller.signal,
      })
      let upstream, reader, first
      while (!controller.signal.aborted) {
        try {
          upstream = await forward()
          reader = upstream.body?.getReader()
          first = reader ? await Promise.race([reader.read(), aborted]) : undefined
          if (first?.done && upstream.ok) throw new Error('本地模型在开始输出前关闭了响应流')
        } catch (error) {
          // Always cancel before releasing: releasing the lock alone leaves the llama-server slot pinned.
          if (reader) { await reader.cancel().catch(() => {}); reader.releaseLock(); reader = null }
          if (controller.signal.aborted) return
          if (!await lease.retry?.()) throw error
          continue
        }
        if (upstream.status < 500 || !await lease.retry?.()) break
        await reader?.cancel().catch(() => {})
        reader?.releaseLock()
        reader = null
      }
      if (controller.signal.aborted) {
        if (reader) { await reader.cancel().catch(() => {}); reader.releaseLock() }
        return
      }
      res.writeHead(upstream.status, {
        'Content-Type': upstream.headers.get('content-type') || 'application/json',
        'Cache-Control': 'no-cache',
      })
      if (reader) {
        async function* chunks() {
          try {
            for (let chunk = first; !chunk.done; chunk = await reader.read()) yield chunk.value
          } finally {
            await reader.cancel().catch(() => {})
            reader.releaseLock()
          }
        }
        await pipeline(Readable.from(chunks()), res)
      } else res.end()
    } catch (error) {
      if (controller.signal.aborted) return
      // The edge kernel sees only a failed model call; the status and network cause say where it broke.
      console.error('[local-model] 网关请求失败', error?.status || 503, error?.cause?.code || '', error?.message)
      sendError(res, error?.status || 503, error?.message || String(error))
    } finally {
      controller.signal.removeEventListener('abort', onAbort)
      lease?.release()
    }
  }

  async stop() {
    const server = this.server
    this.server = null
    this.endpoint = null
    if (!server) return
    server.closeAllConnections?.()
    await new Promise((resolve) => server.close(() => resolve()))
  }
}
