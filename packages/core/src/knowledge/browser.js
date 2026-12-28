import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'
import { extractHtmlMarkdown } from './ingest.js'

const SENSITIVE_QUERY_KEY = /(token|password|ticket|signature|secret|session|auth|^code$|^key$)/i

export function safeBrowserUrl(value) {
  let url
  try {
    url = new URL(String(value || '').trim())
  } catch {
    throw new Error('请输入有效的 HTTP(S) 网页地址')
  }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
    throw new Error('浏览器网页地址仅支持不含账号凭据的 HTTP(S) 链接')
  }
  if ([...url.searchParams.keys()].some(key => SENSITIVE_QUERY_KEY.test(key))) {
    throw new Error('网页地址包含临时令牌或敏感参数，请去掉查询凭据后再添加')
  }
  url.hash = ''
  return url
}

export function sameDocumentUrl(original, current) {
  try {
    const a = new URL(original)
    const b = new URL(current)
    return a.origin === b.origin && a.pathname.replace(/\/+$/, '') === b.pathname.replace(/\/+$/, '')
  } catch {
    return false
  }
}

async function fileExists(filePath) {
  try {
    return (await fs.stat(filePath)).isFile()
  } catch {
    return false
  }
}

/** Locates an already-installed Chromium-family browser (Edge / Chrome / Chromium) with zero npm deps. */
export async function findSystemBrowser() {
  const envOverride = process.env.SPARKACEHARNESS_BROWSER_PATH
  if (envOverride && await fileExists(envOverride)) return envOverride

  const candidates = []
  if (process.platform === 'darwin') {
    candidates.push(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
    )
  } else if (process.platform === 'win32') {
    const roots = [process.env.PROGRAMFILES, process.env['PROGRAMFILES(X86)'], process.env.LOCALAPPDATA].filter(Boolean)
    for (const root of roots) {
      candidates.push(
        path.join(root, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
        path.join(root, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      )
    }
  } else {
    candidates.push(
      '/usr/bin/google-chrome',
      '/usr/bin/google-chrome-stable',
      '/usr/bin/microsoft-edge',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
    )
  }

  for (const candidate of candidates) {
    if (await fileExists(candidate)) return candidate
  }
  throw new Error('未找到本机 Chrome 或 Edge 浏览器，请先安装或通过 SPARKACEHARNESS_BROWSER_PATH 指定路径')
}

function allocateLoopbackPort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address()
      server.close(err => (err ? reject(err) : resolve(port)))
    })
  })
}

async function fetchJson(url, timeoutMs = 5000) {
  const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) })
  if (!res.ok) throw new Error(`CDP HTTP ${res.status}`)
  return res.json()
}

async function waitForCdpReady(port, child, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`本机浏览器提前退出（exit ${child.exitCode}）`)
    }
    try {
      await fetchJson(`http://127.0.0.1:${port}/json/version`, 1000)
      return
    } catch {
      await new Promise(r => setTimeout(r, 200))
    }
  }
  throw new Error('等待本机浏览器调试端口超时')
}

/** Sends a single JSON-RPC command over Node 24's built-in WebSocket to a Chrome DevTools target. */
export function cdpSend(wsUrl, method, params = {}, timeoutMs = 20_000) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl)
    const id = 1
    let settled = false
    const finish = (err, value) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      try { ws.close() } catch {}
      if (err) reject(err)
      else resolve(value)
    }
    const timer = setTimeout(() => finish(new Error(`浏览器页面通信超时（${method}）`)), timeoutMs)
    timer.unref?.()

    ws.addEventListener('open', () => {
      ws.send(JSON.stringify({ id, method, params }))
    })
    ws.addEventListener('message', event => {
      try {
        const msg = JSON.parse(String(event.data))
        if (msg.id !== id) return
        if (msg.error) finish(new Error(msg.error.message || 'CDP 调用失败'))
        else finish(null, msg.result)
      } catch (err) {
        finish(err)
      }
    })
    ws.addEventListener('error', () => finish(new Error('无法连接到浏览器页面调试通道')))
    ws.addEventListener('close', () => finish(new Error('浏览器页面已关闭')))
  })
}

/**
 * Zero-dependency authenticated web page capture using the user's own Chrome/Edge over loopback CDP.
 * Keeps persistent per-origin login profiles in <dataDir>/knowledge-browser/<hash>,
 * never bypasses background SSRF checks, and cleans captured DOM via defuddle.
 */
export class BrowserLibrary {
  constructor(dataDir, { findBrowser = findSystemBrowser } = {}) {
    this.root = path.join(dataDir, 'knowledge-browser')
    this.findBrowser = findBrowser
    this.sessions = new Map()
    this.opening = new Map()
  }

  async #ensureSession(origin, initialUrl) {
    const existing = this.sessions.get(origin)
    if (existing && existing.child.exitCode === null) {
      try {
        await fetchJson(`http://127.0.0.1:${existing.port}/json/version`, 1500)
        return existing
      } catch {
        this.sessions.delete(origin)
      }
    }
    if (!this.opening.has(origin)) {
      const promise = (async () => {
        const executable = await this.findBrowser()
        const port = await allocateLoopbackPort()
        const profileDir = path.join(this.root, createHash('sha256').update(origin).digest('hex').slice(0, 24))
        await fs.mkdir(profileDir, { recursive: true, mode: 0o700 })
        const args = [
          `--remote-debugging-port=${port}`,
          '--remote-debugging-address=127.0.0.1',
          `--user-data-dir=${profileDir}`,
          '--no-first-run',
          '--no-default-browser-check',
          '--disable-sync',
          '--disable-background-networking',
          '--disable-save-password-bubble',
          initialUrl,
        ]
        const child = spawn(executable, args, { stdio: 'ignore', windowsHide: false })
        child.once('exit', () => {
          if (this.sessions.get(origin)?.child === child) this.sessions.delete(origin)
        })
        try {
          await waitForCdpReady(port, child)
        } catch (err) {
          try { child.kill() } catch {}
          throw err
        }
        const session = { origin, port, child, profileDir }
        this.sessions.set(origin, session)
        return session
      })().finally(() => this.opening.delete(origin))
      this.opening.set(origin, promise)
    }
    return this.opening.get(origin)
  }

  async #listPages(port) {
    const targets = await fetchJson(`http://127.0.0.1:${port}/json/list`, 4000)
    return (Array.isArray(targets) ? targets : []).filter(t => t.type === 'page' && t.webSocketDebuggerUrl)
  }

  async #findOrOpenPage(session, urlHref) {
    let pages = await this.#listPages(session.port)
    let target = pages.find(p => sameDocumentUrl(urlHref, p.url))
    if (!target) {
      const res = await fetch(`http://127.0.0.1:${session.port}/json/new?${encodeURIComponent(urlHref)}`, {
        method: 'PUT',
        signal: AbortSignal.timeout(5000),
      }).catch(() => fetch(`http://127.0.0.1:${session.port}/json/new?${encodeURIComponent(urlHref)}`, {
        signal: AbortSignal.timeout(5000),
      }))
      if (res?.ok) {
        const created = await res.json().catch(() => null)
        if (created?.webSocketDebuggerUrl) target = created
      }
      if (!target) {
        pages = await this.#listPages(session.port)
        target = pages.find(p => sameDocumentUrl(urlHref, p.url)) || pages[0]
      }
    }
    if (!target?.webSocketDebuggerUrl) throw new Error('未能打开浏览器标签页，请重试')
    return target
  }

  /** Opens the page in the user's browser window so they can complete login / SSO interactively. */
  async login(rawUrl) {
    const url = safeBrowserUrl(rawUrl)
    const session = await this.#ensureSession(url.origin, url.href)
    const target = await this.#findOrOpenPage(session, url.href)
    await cdpSend(target.webSocketDebuggerUrl, 'Page.bringToFront').catch(() => {})
    if (!sameDocumentUrl(url.href, target.url)) {
      await cdpSend(target.webSocketDebuggerUrl, 'Page.navigate', { url: url.href }).catch(() => {})
    }
    return { origin: url.origin, url: url.href }
  }

  /** Captures the live rendered DOM of an authenticated page via CDP and extracts clean Markdown via defuddle. */
  async read(rawUrl, { maxWaitSeconds = 30 } = {}) {
    const url = safeBrowserUrl(rawUrl)
    const session = await this.#ensureSession(url.origin, url.href)
    let target = await this.#findOrOpenPage(session, url.href)
    await cdpSend(target.webSocketDebuggerUrl, 'Page.bringToFront').catch(() => {})

    let snapshot = null
    for (let attempt = 0; attempt < maxWaitSeconds; attempt += 1) {
      await new Promise(r => setTimeout(r, attempt ? 1000 : 800))
      const pages = await this.#listPages(session.port)
      const current = pages.find(p => p.id === target.id) || pages.find(p => sameDocumentUrl(url.href, p.url))
      if (!current) throw new Error('浏览器标签页已关闭，请重新打开页面后再采集')
      target = current

      const evalRes = await cdpSend(target.webSocketDebuggerUrl, 'Runtime.evaluate', {
        expression: `(() => ({
          href: location.href,
          title: document.title || '',
          ready: document.readyState,
          hasPassword: !!document.querySelector('input[type="password"]'),
          textLen: (document.body?.innerText || '').trim().length,
          html: document.documentElement?.outerHTML || '',
          text: (document.body?.innerText || '').trim(),
        }))()`,
        returnByValue: true,
      })
      const val = evalRes?.result?.value
      if (!val) continue
      if (!sameDocumentUrl(url.href, val.href)) {
        if (val.hasPassword) continue
        throw new Error(`页面已跳转至其他地址（${val.href}），请确认登录后停留在目标文档页再刷新`)
      }
      if (!val.hasPassword && val.ready === 'complete' && val.textLen >= 20) {
        snapshot = val
        break
      }
    }

    if (!snapshot) {
      throw new Error('页面尚未完成登录或正文不足，请先在浏览器窗口中完成登录并等待文档加载完成后再采集')
    }

    let title = snapshot.title || (url.hostname + url.pathname)
    let markdown = ''
    try {
      const parsed = await extractHtmlMarkdown(snapshot.html, url.href)
      if (parsed.title) title = parsed.title
      markdown = parsed.content
    } catch {}
    if (!markdown || markdown.length < 20) {
      markdown = snapshot.text
    }
    markdown = markdown.trim().slice(0, 499_999)
    if (!markdown || markdown.length < 12) {
      throw new Error('未能从该页面提取到有效正文内容')
    }
    return {
      url: url.href,
      title: title.slice(0, 120),
      markdown,
      browser: true,
      sizeBytes: Buffer.byteLength(markdown, 'utf8'),
      sha256: createHash('sha256').update(markdown).digest('hex'),
    }
  }

  async close() {
    await Promise.allSettled([...this.opening.values()])
    for (const session of this.sessions.values()) {
      try { session.child.kill() } catch {}
    }
    this.sessions.clear()
  }
}
