import { createHash } from 'node:crypto'
import { extractHtmlMarkdown } from './ingest.js'

const HEADER_NAME = /^[A-Za-z0-9-]+$/
const SUBJECT_PREFIX = /^(?:\s*(?:re|fwd|fw|回复|答复|转发)\s*[:：]\s*)+/i

function decodeCharset(bytes, charset = 'utf-8') {
  const clean = String(charset || 'utf-8').trim().replace(/^["']|["']$/g, '').toLowerCase()
  const mapped = clean === 'gb2312' || clean === 'gbk' ? 'gb18030' : clean
  try {
    return new TextDecoder(mapped, { fatal: false }).decode(bytes)
  } catch {
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes)
  }
}

export function decodeQuotedPrintable(text, charset = 'utf-8') {
  const cleaned = String(text || '').replace(/=\r?\n/g, '')
  const bytes = []
  for (let i = 0; i < cleaned.length; i += 1) {
    if (cleaned[i] === '=' && /^[0-9A-Fa-f]{2}$/.test(cleaned.slice(i + 1, i + 3))) {
      bytes.push(parseInt(cleaned.slice(i + 1, i + 3), 16))
      i += 2
    } else {
      bytes.push(cleaned.charCodeAt(i) & 0xff)
    }
  }
  return decodeCharset(Uint8Array.from(bytes), charset)
}

export function decodeMimeWords(value) {
  const raw = String(value || '').replace(/\?=\s+=\?/g, '?==?')
  return raw.replace(/=\?([^?]+)\?([bBqQ])\?([^?]*)\?=/g, (_m, charset, encoding, data) => {
    try {
      if (encoding.toLowerCase() === 'b') {
        return decodeCharset(Buffer.from(data, 'base64'), charset)
      }
      return decodeQuotedPrintable(data.replace(/_/g, ' '), charset)
    } catch {
      return data
    }
  }).trim()
}

export function splitRawHeadersAndBody(rawText) {
  const normalized = String(rawText || '').replace(/\r\n/g, '\n')
  const sep = normalized.indexOf('\n\n')
  if (sep < 0) return { headerText: normalized, bodyText: '' }
  return { headerText: normalized.slice(0, sep), bodyText: normalized.slice(sep + 2) }
}

export function parseMailHeaders(headerText) {
  const unfolded = String(headerText || '').replace(/\r?\n[ \t]+/g, ' ')
  const headers = new Map()
  for (const line of unfolded.split(/\r?\n/)) {
    const idx = line.indexOf(':')
    if (idx <= 0) continue
    const key = line.slice(0, idx).trim()
    if (!HEADER_NAME.test(key)) continue
    const lower = key.toLowerCase()
    const val = decodeMimeWords(line.slice(idx + 1).trim())
    const list = headers.get(lower) || []
    list.push(val)
    headers.set(lower, list)
  }
  return headers
}

function headerFirst(headers, key) {
  return headers.get(key.toLowerCase())?.[0] || ''
}

function parseContentType(raw) {
  const value = String(raw || 'text/plain; charset=utf-8')
  const [mimePart, ...params] = value.split(';')
  const mime = mimePart.trim().toLowerCase() || 'text/plain'
  const out = { mime, charset: 'utf-8', boundary: '', name: '' }
  for (const param of params) {
    const eq = param.indexOf('=')
    if (eq <= 0) continue
    const k = param.slice(0, eq).trim().toLowerCase()
    const v = decodeMimeWords(param.slice(eq + 1).trim().replace(/^["']|["']$/g, ''))
    if (k === 'charset') out.charset = v
    else if (k === 'boundary') out.boundary = v
    else if (k === 'name') out.name = v
  }
  return out
}

function decodeBodyPart(bodyText, transferEncoding, charset) {
  const enc = String(transferEncoding || '').trim().toLowerCase()
  if (enc === 'base64') {
    const clean = bodyText.replace(/\s+/g, '')
    return decodeCharset(Buffer.from(clean, 'base64'), charset)
  }
  if (enc === 'quoted-printable') {
    return decodeQuotedPrintable(bodyText, charset)
  }
  return decodeCharset(Buffer.from(bodyText, 'latin1'), charset)
}

function extractMessageIds(raw) {
  const matches = [...String(raw || '').matchAll(/<([^<>\s]+@[^<>\s]+)>/g)].map(m => m[1].trim().toLowerCase())
  if (matches.length) return matches
  const trimmed = String(raw || '').trim().replace(/^<|>$/g, '').toLowerCase()
  return trimmed ? [trimmed] : []
}

export function normalizeSubject(subject) {
  return String(subject || '').replace(SUBJECT_PREFIX, '').replace(/\s+/g, ' ').trim()
}

export function computeThreadKey({ subject, messageId, inReplyTo, references }) {
  const refs = extractMessageIds(references)
  if (refs.length) return `msg:${refs[0]}`
  const reply = extractMessageIds(inReplyTo)
  if (reply.length) return `msg:${reply[0]}`
  const selfIds = extractMessageIds(messageId)
  if (selfIds.length) return `msg:${selfIds[0]}`
  const norm = normalizeSubject(subject).toLowerCase()
  if (norm) return `subj:${createHash('sha1').update(norm).digest('hex').slice(0, 16)}`
  return `misc:${createHash('sha1').update(String(subject || '')).digest('hex').slice(0, 16)}`
}

async function collectParts(rawText, out, depth = 0) {
  if (depth > 8) return
  const { headerText, bodyText } = splitRawHeadersAndBody(rawText)
  const headers = parseMailHeaders(headerText)
  const ct = parseContentType(headerFirst(headers, 'content-type'))
  const disp = headerFirst(headers, 'content-disposition').toLowerCase()
  const transfer = headerFirst(headers, 'content-transfer-encoding')

  if (ct.mime.startsWith('multipart/') && ct.boundary) {
    const marker = `--${ct.boundary}`
    const chunks = bodyText.split(marker)
    for (let i = 1; i < chunks.length; i += 1) {
      const chunk = chunks[i]
      if (chunk.startsWith('--')) break
      const trimmed = chunk.replace(/^\r?\n/, '').replace(/\r?\n$/, '')
      if (trimmed) await collectParts(trimmed, out, depth + 1)
    }
    return
  }

  if (disp.includes('attachment')) {
    const fnMatch = /filename\*?=(?:UTF-8''|")?([^";\r\n]+)/i.exec(headerFirst(headers, 'content-disposition'))
    const fname = decodeMimeWords(fnMatch?.[1]?.replace(/^["']|["']$/g, '') || ct.name || '')
    if (fname) out.attachments.push(fname)
    return
  }

  if (ct.mime === 'text/plain') {
    const text = decodeBodyPart(bodyText, transfer, ct.charset).trim()
    if (text) out.plain.push(text)
  } else if (ct.mime === 'text/html') {
    const html = decodeBodyPart(bodyText, transfer, ct.charset).trim()
    if (html) out.html.push(html)
  }
}

/**
 * Pure-Node RFC 5322 email extractor for .eml and Apple Mail .emlx files (zero Python runtime required).
 * Returns clean sections + structured mail metadata for thread grouping and decision discovery.
 */
export async function extractEmlDocument(rawBuffer, { fallbackTitle = '未命名邮件', folder = '' } = {}) {
  let rawText = rawBuffer.toString('latin1')
  // Apple Mail .emlx starts with a byte-count line followed by RFC 5322 message and optional XML plist trailer
  if (/^\d+\r?\n/.test(rawText)) {
    const firstNl = rawText.indexOf('\n')
    const byteCount = Number(rawText.slice(0, firstNl).trim())
    if (Number.isSafeInteger(byteCount) && byteCount > 0 && byteCount <= rawBuffer.length) {
      rawText = rawBuffer.subarray(firstNl + 1, firstNl + 1 + byteCount).toString('latin1')
    }
  }

  const { headerText } = splitRawHeadersAndBody(rawText)
  const headers = parseMailHeaders(headerText)
  const subject = headerFirst(headers, 'subject') || fallbackTitle
  const sender = headerFirst(headers, 'from')
  const to = (headers.get('to') || []).join(', ')
  const cc = (headers.get('cc') || []).join(', ')
  const recipients = [to, cc].filter(Boolean).join('; ')
  const dateRaw = headerFirst(headers, 'date')
  const parsedDate = dateRaw ? Date.parse(dateRaw) : NaN
  const sentAt = Number.isFinite(parsedDate) ? parsedDate : 0
  const messageId = extractMessageIds(headerFirst(headers, 'message-id'))[0] || ''
  const inReplyTo = extractMessageIds(headerFirst(headers, 'in-reply-to'))[0] || ''
  const references = extractMessageIds((headers.get('references') || []).join(' ')).join(' ')
  const threadKey = computeThreadKey({ subject, messageId, inReplyTo, references })

  const collected = { plain: [], html: [], attachments: [] }
  await collectParts(rawText, collected, 0)

  let body = collected.plain.join('\n\n').trim()
  if (!body && collected.html.length) {
    const parsed = await extractHtmlMarkdown(collected.html.join('\n'))
    body = parsed.content
  }

  const headerLines = [
    subject ? `主题：${subject}` : '',
    sender ? `发件人：${sender}` : '',
    to ? `收件人：${to}` : '',
    cc ? `抄送：${cc}` : '',
    dateRaw ? `日期：${dateRaw}` : '',
    collected.attachments.length ? `附件：${collected.attachments.join('、')}` : '',
  ].filter(Boolean)

  const sections = []
  if (headerLines.length) sections.push({ location: '邮件头', text: headerLines.join('\n') })
  if (body) sections.push({ location: '邮件正文', text: body })

  return {
    title: subject.slice(0, 140),
    sections,
    mailMeta: {
      messageId,
      inReplyTo,
      references,
      threadKey,
      subject: subject.slice(0, 240),
      sender: sender.slice(0, 240),
      recipients: recipients.slice(0, 600),
      sentAt,
      folder: String(folder || '').slice(0, 240),
      attachments: collected.attachments.slice(0, 30),
    },
  }
}

/** Pure-Node extractor for browser-saved single-file .mhtml / .mht web archives (zero Playwright / zero Python). */
export async function extractMhtmlDocument(rawBuffer, fallbackTitle = '网页归档') {
  const rawText = rawBuffer.toString('latin1')
  const { headerText } = splitRawHeadersAndBody(rawText)
  const headers = parseMailHeaders(headerText)
  const collected = { plain: [], html: [], attachments: [] }
  await collectParts(rawText, collected, 0)

  let title = headerFirst(headers, 'subject') || fallbackTitle
  let markdown = ''
  if (collected.html.length) {
    const sourceUrl = headerFirst(headers, 'snapshot-content-location') || 'https://local.invalid/archive.mhtml'
    const parsed = await extractHtmlMarkdown(collected.html[0], sourceUrl)
    if (parsed.title) title = parsed.title
    markdown = parsed.content
  } else if (collected.plain.length) {
    markdown = collected.plain.join('\n\n')
  }
  return {
    title: title.slice(0, 140),
    sections: markdown.trim() ? [{ location: '正文', text: markdown.trim() }] : [],
  }
}
