import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import { lookup } from 'node:dns/promises'
import fs from 'node:fs/promises'
import https from 'node:https'
import { BlockList, isIPv4, isIPv6 } from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseHTML } from 'linkedom'
import { Defuddle } from 'defuddle/node'

export const TEXT_EXTS = new Set(['.md', '.markdown', '.txt', '.csv', '.tsv', '.json', '.yaml', '.yml', '.sql', '.log'])
export const HTML_EXTS = new Set(['.html', '.htm'])
export const MHTML_EXTS = new Set(['.mhtml', '.mht'])
export const MAIL_EXTS = new Set(['.eml', '.emlx'])
export const MBOX_EXTS = new Set(['.mbox'])
export const BINARY_EXTS = new Set(['.pdf', '.docx', '.xlsx', '.pptx'])
export const ALL_SUPPORTED_EXTS = new Set([...TEXT_EXTS, ...HTML_EXTS, ...MHTML_EXTS, ...MAIL_EXTS, ...MBOX_EXTS, ...BINARY_EXTS])

const SKIP_DIRS = new Set(['node_modules', '__pycache__', '.git', '.venv', 'venv', 'dist', 'build', '.next', '.cache'])
const MAX_FILES_PER_SOURCE = 2000
const MAX_TEXT_FILE_BYTES = 8 * 1024 * 1024
const MAX_BINARY_FILE_BYTES = 24 * 1024 * 1024
const CHUNK_SIZE = 900
const CHUNK_OVERLAP = 120

const EXTRACTOR_SCRIPT = fileURLToPath(new URL('../../../../resources/python/knowledge_extract.py', import.meta.url))

const PRIVATE_NETS = new BlockList()
for (const [net, bits] of [
  ['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8],
  ['169.254.0.0', 16], ['172.16.0.0', 12], ['192.0.0.0', 24], ['192.0.2.0', 24],
  ['192.88.99.0', 24], ['192.168.0.0', 16], ['198.18.0.0', 15], ['198.51.100.0', 24],
  ['203.0.113.0', 24], ['224.0.0.0', 4], ['240.0.0.0', 4],
]) PRIVATE_NETS.addSubnet(net, bits)

export function isPublicIp(address) {
  if (isIPv4(address)) return !PRIVATE_NETS.check(address, 'ipv4')
  if (isIPv6(address)) return false
  return false
}

/**
 * Resolves a directory path once so macOS system aliases (/var -> /private/var, /tmp -> /private/tmp)
 * work seamlessly, while forbidding filesystem roots, home roots, and network UNC shares.
 */
export async function canonicalRoot(folderPath, { allowInsideHome = true } = {}) {
  if (typeof folderPath !== 'string' || !folderPath.trim()) throw new Error('请指定有效的本地文件夹路径')
  if (folderPath.startsWith('\\\\') || folderPath.startsWith('//')) throw new Error('仅支持本机磁盘目录，不支持网络共享路径')
  const resolved = await fs.realpath(path.resolve(folderPath))
  const stat = await fs.stat(resolved)
  if (!stat.isDirectory()) throw new Error('指定路径不是文件夹')
  const root = path.parse(resolved).root
  const home = await fs.realpath(os.homedir()).catch(() => path.resolve(os.homedir()))
  if (resolved === root || (!allowInsideHome && resolved === home) || resolved === home) {
    throw new Error('请选择具体的资料子文件夹，不能直接索引磁盘根目录或用户主目录')
  }
  return resolved
}

/** Splits extracted document sections into overlapping chunks preserving section provenance. */
export function chunkSections(sections) {
  const chunks = []
  for (const section of sections) {
    const text = String(section.text || '').replace(/\r\n/g, '\n').trim()
    if (!text) continue
    if (text.length <= CHUNK_SIZE) {
      chunks.push({ location: section.location, text })
      continue
    }
    const step = CHUNK_SIZE - CHUNK_OVERLAP
    for (let offset = 0; offset < text.length; offset += step) {
      const slice = text.slice(offset, offset + CHUNK_SIZE).trim()
      if (slice) {
        chunks.push({
          location: offset === 0 ? section.location : `${section.location} +${offset}`,
          text: slice,
        })
      }
      if (offset + CHUNK_SIZE >= text.length) break
    }
  }
  return chunks
}

/** Extracts clean Markdown from HTML using defuddle + linkedom. */
export async function extractHtmlMarkdown(html, url = 'https://local.invalid/document.html') {
  const { document } = parseHTML(html)
  const result = await Defuddle(document, url, { markdown: true })
  const title = (result.title || document.title || '').trim()
  const content = (result.content || document.body?.textContent || '').trim()
  return { title, content, author: result.author || '', published: result.published || '' }
}

/**
 * Safely scans a canonicalized local directory for supported files.
 * Rejects nested symlinks, junctions, and hard-linked files so scans never escape the root.
 */
export async function scanLocalFolder(rootDir, { exts = ALL_SUPPORTED_EXTS } = {}) {
  const files = []
  const stack = [rootDir]
  const visitedDirs = new Set()

  while (stack.length && files.length < MAX_FILES_PER_SOURCE) {
    const current = stack.pop()
    const real = await fs.realpath(current).catch(() => null)
    if (!real || (real !== rootDir && !real.startsWith(rootDir + path.sep)) || visitedDirs.has(real)) continue
    visitedDirs.add(real)

    let entries
    try {
      entries = await fs.readdir(current, { withFileTypes: true })
    } catch {
      continue
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name.startsWith('~$')) continue
      if (entry.isSymbolicLink()) continue
      const fullPath = path.join(current, entry.name)
      let lstat
      try {
        lstat = await fs.lstat(fullPath)
      } catch {
        continue
      }
      if (lstat.isSymbolicLink()) continue

      if (lstat.isDirectory()) {
        if (!SKIP_DIRS.has(entry.name)) stack.push(fullPath)
      } else if (lstat.isFile()) {
        if (lstat.nlink > 1) continue
        const ext = path.extname(entry.name).toLowerCase()
        if (!exts.has(ext)) continue
        const maxSize = (BINARY_EXTS.has(ext) || MBOX_EXTS.has(ext)) ? MAX_BINARY_FILE_BYTES : MAX_TEXT_FILE_BYTES
        if (lstat.size === 0 || lstat.size > maxSize) continue
        const relPath = path.relative(rootDir, fullPath).split(path.sep).join('/')
        files.push({
          fullPath,
          relPath,
          title: entry.name,
          ext,
          sizeBytes: lstat.size,
          mtimeMs: Math.floor(lstat.mtimeMs),
        })
        if (files.length >= MAX_FILES_PER_SOURCE) break
      }
    }
  }
  return files
}

export async function sha256File(filePath) {
  const buf = await fs.readFile(filePath)
  return { buf, sha256: createHash('sha256').update(buf).digest('hex') }
}

/** Runs the managed Python helper for binary Office/PDF/EML extraction or Office export. */
export function runPythonHelper(pythonExecutable, op, params, { timeoutMs = 180_000 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonExecutable, ['-I', '-B', EXTRACTOR_SCRIPT], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    let stdout = ''
    let stderr = ''
    const timer = setTimeout(() => {
      child.kill()
      reject(new Error(`Python 文档处理超时 (${Math.round(timeoutMs / 1000)}s)`))
    }, timeoutMs)
    timer.unref()

    child.stdout.setEncoding('utf8')
    child.stderr.setEncoding('utf8')
    child.stdout.on('data', chunk => { stdout += chunk })
    child.stderr.on('data', chunk => { if (stderr.length < 4000) stderr += chunk })
    child.on('error', err => { clearTimeout(timer); reject(new Error(`无法启动 Python 文档解析器：${err.message}`)) })
    child.on('close', code => {
      clearTimeout(timer)
      if (code !== 0) {
        const detail = stderr.trim().split('\n').slice(-3).join(' | ')
        reject(new Error(`文档解析失败 (exit ${code})${detail ? `: ${detail}` : ''}`))
        return
      }
      try {
        resolve(JSON.parse(stdout))
      } catch {
        reject(new Error('Python 文档解析器返回了无效 JSON'))
      }
    })
    child.stdin.on('error', () => {})
    child.stdin.end(JSON.stringify({ op, params }))
  })
}

export function validatePublicWebUrl(rawUrl) {
  if (typeof rawUrl !== 'string' || rawUrl.length > 1500) throw new Error('请输入有效的公开 HTTPS 网页地址')
  let url
  try { url = new URL(rawUrl.trim()) } catch { throw new Error('网页地址格式无效') }
  const host = url.hostname.toLowerCase().replace(/\.$/, '')
  if (url.protocol !== 'https:' || url.username || url.password || url.port ||
      !host.includes('.') || /(?:^|\.)(?:localhost|local|internal|lan|home|test|invalid)$/.test(host) ||
      (isIPv4(host) && !isPublicIp(host))) {
    throw new Error('仅支持公开可访问的 HTTPS 链接（不支持内网地址、自定义端口或含凭据的链接）')
  }
  url.hash = ''
  return url
}

/** Fetches a public HTTPS page with DNS-level SSRF protection and extracts clean Markdown via defuddle. */
export async function fetchPublicWebDocument(rawUrl) {
  const url = validatePublicWebUrl(rawUrl)
  const signal = AbortSignal.timeout(25_000)
  const addresses = await Promise.race([
    lookup(url.hostname, { all: true, family: 4 }),
    new Promise((_, reject) => signal.addEventListener('abort', () => reject(new Error('DNS 解析超时')), { once: true })),
  ])
  if (!addresses.length || !addresses.every(a => isPublicIp(a.address))) {
    throw new Error('目标域名解析到了受限私网地址，已拒绝抓取')
  }

  const res = await new Promise((resolve, reject) => {
    const req = https.get(url, {
      agent: false,
      signal,
      family: 4,
      autoSelectFamily: false,
      rejectUnauthorized: true,
      lookup: (_host, _opts, cb) => cb(null, addresses[0].address, 4),
      headers: {
        'Accept': 'text/html, text/markdown, text/plain;q=0.9',
        'Accept-Encoding': 'identity',
        'User-Agent': 'SparkACEHarness-Knowledge/1.0',
      },
    }, resolve)
    req.once('error', reject)
  })

  if (res.statusCode !== 200) {
    res.destroy()
    throw new Error(`抓取网页失败（HTTP ${res.statusCode}）`)
  }
  const maxBytes = 6 * 1024 * 1024
  const chunks = []
  let bytes = 0
  for await (const chunk of res) {
    bytes += chunk.length
    if (bytes > maxBytes) {
      res.destroy()
      throw new Error('网页内容超过 6 MiB 上限')
    }
    chunks.push(chunk)
  }
  const raw = Buffer.concat(chunks)
  const contentType = String(res.headers['content-type'] || '').toLowerCase()
  const htmlText = raw.toString('utf8')

  let title = url.hostname + url.pathname
  let markdown = ''
  if (contentType.includes('text/html') || contentType.includes('application/xhtml+xml') || htmlText.trimStart().startsWith('<')) {
    const parsed = await extractHtmlMarkdown(htmlText, url.href)
    title = parsed.title || title
    markdown = parsed.content
  } else if (contentType.includes('text/plain') || contentType.includes('text/markdown')) {
    markdown = htmlText.trim()
  } else {
    throw new Error(`不支持的网页响应类型：${contentType || '未知'}`)
  }

  if (!markdown || markdown.length < 20) {
    throw new Error('未能从该网页提取到有效正文内容')
  }
  return {
    url: url.href,
    title: title.slice(0, 120),
    markdown,
    sha256: createHash('sha256').update(markdown).digest('hex'),
    sizeBytes: Buffer.byteLength(markdown, 'utf8'),
  }
}
