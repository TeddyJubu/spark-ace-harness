// Context usage and run telemetry, ported from Loomy's chat/context-usage.js.
// Only usage the model reported is shown; nothing is estimated.
import { translator } from '@sparkaceharness/core/locale'
import { messages as labels } from '../../messages.js'

const defaultTranslation = translator(labels, 'zh-CN')

const positive = value => Number.isSafeInteger(value) && value > 0

export function formatTokens(value) {
  if (value < 1000) return String(value)
  const scale = value >= 1_000_000 ? 1_000_000 : 1000
  return `${(value / scale).toFixed(1)}${scale === 1000 ? 'K' : 'M'}`
}

/**
 * How full the context window is, from the latest model reply: { capacity, used, percent, state, detail }.
 * A single reply's input + output is the window it used; turn totals never drive this.
 */
export function contextUsage(conversation, t = defaultTranslation) {
  const capacity = positive(conversation?.model?.contextWindow) ? conversation.model.contextWindow : null
  const unknown = (detail, state = 'unknown') => ({ capacity, used: null, percent: null, state, detail })
  const messages = conversation?.messages ?? []
  let inLatestTurn = true
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index]
    if (message.role === 'user' && !message.steered) inLatestTurn = false
    if (message.role !== 'assistant') continue
    // Usage measured by a reply that came after the compaction already reflects the compacted window.
    const compaction = message.parts.findLast(part => part.type === 'context-compaction')
    const measuredAfter = compaction && positive(message.usage?.totalTokens) && message.parts.some(part => part.order > compaction.order && part.type !== 'context-compaction')
    if (compaction && !(compaction.status === 'completed' && measuredAfter)) {
      if (compaction.status === 'running') return unknown(t("正在压缩上下文…"), 'compacting')
      if (compaction.status === 'completed') return unknown(t("上下文已压缩，等待新的用量"), 'compacted')
      return unknown(t("压缩未完成，等待新的用量"))
    }
    const usage = message.usage
    if (positive(usage?.totalTokens)) {
      const measuredWindow = usage.contextWindow ?? (inLatestTurn ? capacity : null)
      const percent = measuredWindow ? Math.min(100, Math.round(usage.totalTokens / measuredWindow * 1000) / 10) : null
      return { capacity: measuredWindow, used: usage.totalTokens, percent, state: 'known', detail: t("按最近一次模型返回的用量计算，不含还没发送的内容") }
    }
    // While a reply streams, keep the latest measured window; a settled reply without usage has none.
    if (!(conversation.run && index === messages.length - 1)) return unknown(t("模型没有返回上下文用量"))
  }
  return unknown(t("发送消息后显示上下文用量"))
}

const seconds = (ms, t) => (ms >= 60_000 ? t("§0 分 §1 秒", Math.floor(ms / 60_000), Math.round(ms % 60_000 / 1000)) : t("§0 秒", (ms / 1000).toFixed(ms < 10_000 ? 1 : 0)))
const rate = (tokens, ms) => { const value = tokens / (ms / 1000); return value >= 100 ? String(Math.round(value)) : value.toFixed(1) }

/** Diagnostics for the running or latest turn (the replies after the last user message). */
export function runTelemetry(conversation, t = defaultTranslation) {
  const messages = conversation?.messages ?? []
  const lastUser = messages.findLastIndex(message => message.role === 'user' && !message.steered)
  const replies = messages.slice(lastUser + 1).filter(message => message.role === 'assistant').map(message => message.usage).filter(usage => positive(usage?.totalTokens))
  if (!replies.length) return []
  const lines = [], timed = replies.filter(usage => positive(usage.generationMs))
  const last = timed.at(-1)
  if (last) {
    const tokens = timed.reduce((sum, usage) => sum + usage.outputTokens, 0), ms = timed.reduce((sum, usage) => sum + usage.generationMs, 0)
    lines.push(t("生成速度 §0 tok/s§1", rate(last.outputTokens, last.generationMs), timed.length > 1 ? t(" · 本轮平均 §0 tok/s", rate(tokens, ms)) : ''))
  }
  const first = replies.filter(usage => Number.isSafeInteger(usage.firstTokenMs))
  if (first.length) lines.push(t("首 token §0§1", seconds(first.reduce((sum, usage) => sum + usage.firstTokenMs, 0) / first.length, t), first.length > 1 ? t("（平均）") : ''))
  const timing = [t("模型调用 §0 次", replies.length)]
  const model = replies.filter(usage => Number.isSafeInteger(usage.firstTokenMs) && positive(usage.generationMs))
  if (model.length === replies.length) timing.push(t("模型耗时 §0", seconds(model.reduce((sum, usage) => sum + usage.firstTokenMs + usage.generationMs, 0), t)))
  const { lastRun } = conversation
  if (!conversation.run && lastRun && lastRun.finishedAt >= lastRun.startedAt) timing.push(t("总耗时 §0", seconds(lastRun.finishedAt - lastRun.startedAt, t)))
  lines.push(timing.join(' · '))
  const latest = replies.at(-1)
  if (Number.isSafeInteger(latest.cacheReadTokens) && latest.inputTokens > 0) lines.push(t("最近缓存命中 §0%", Math.round(latest.cacheReadTokens / latest.inputTokens * 100)))
  lines.push(t("本轮输入 §0 · 输出 §1", formatTokens(replies.reduce((sum, usage) => sum + usage.inputTokens, 0)), formatTokens(replies.reduce((sum, usage) => sum + usage.outputTokens, 0))))
  return lines
}
