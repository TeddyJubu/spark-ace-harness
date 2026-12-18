import { notices } from './notices.js'

export function languageFrom(locale) {
  return /^zh(?:[-_]|$)/i.test(locale ?? '') ? 'zh-CN' : 'en'
}

export function translator(messages, language) {
  return (message, ...values) => {
    const text = language === 'en' && Object.hasOwn(messages, message) ? messages[message] : message
    return text.replace(/§(\d+)/g, (placeholder, index) => index < values.length ? String(values[index]) : placeholder)
  }
}
const placeholder = /§(\d+)/
const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const hostMessages = { en: notices, 'zh-CN': Object.fromEntries(Object.entries(notices).map(([chinese, english]) => [english, chinese])) }
const forms = Object.fromEntries(Object.entries(hostMessages).map(([language, messages]) => [language,
  Object.keys(messages).filter(message => placeholder.test(message) || /[:：]|HTTP$/.test(message.slice(-4)))
    .map(message => {
      const parts = message.split(placeholder)
      const slots = parts.filter((_, index) => index % 2 === 1).map(Number)
      const pattern = parts.map((part, index) => index % 2 ? '([\\s\\S]*?)' : escape(part)).join('')
      return { message, slots, match: new RegExp(`^${pattern}${slots.length ? '$' : '([\\s\\S]*)$'}`) }
    }).sort((a, b) => b.message.length - a.message.length),
]))

// Host diagnostics carry values such as paths or provider errors. Translate the message
// template, and keep the original value unless it is itself a known host diagnostic.
export function noticeText(value, language, nested = false) {
  if (typeof value !== 'string' || !value) return value
  const messages = hostMessages[language]
  if (!messages) return value
  if (Object.hasOwn(messages, value)) return messages[value]
  for (const { message, slots, match } of forms[language]) {
    const captures = match.exec(value)?.slice(1)
    if (!captures) continue
    if (!slots.length) return messages[message] + captures[0]
    const values = []
    slots.forEach((slot, index) => { values[slot] = nested ? captures[index] : noticeText(captures[index], language, true) })
    return messages[message].replace(/§(\d+)/g, (token, index) => values[index] ?? token)
  }
  return value
}

export function toolPreview(text, tool, language) {
  if (!text) return text
  const truncated = '\n[内容已截断]'
  const hasTail = text.endsWith(truncated)
  const body = hasTail ? text.slice(0, -truncated.length) : text
  let output = body
  if (/^(?:artifact|question|read|bash|skills_\w+)$/.test(tool)) {
    output = noticeText(body, language)
    if (body.startsWith('{"error":')) {
      try {
        const diagnostic = JSON.parse(body)
        output = JSON.stringify({ ...diagnostic, message: noticeText(diagnostic.message, language) })
      } catch { /* The preview can end before the JSON document ends. */ }
    }
  }
  return hasTail ? `${output}\n[${noticeText('内容已截断', language)}]` : output
}
