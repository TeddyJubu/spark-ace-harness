import { randomUUID } from 'node:crypto'
import { validateQuestions } from '../policy/questions.js'
import { nativeUsage } from './token-usage.js'

// MCP tools are named mcp__<server>__<tool> by the kernel; name the server and the tool for the user.
const permissionTitle = name => {
  const mcp = /^mcp__(.+?)__(.+)$/.exec(name)
  return mcp ? `允许调用 MCP 服务 ${mcp[1]} 的工具 ${mcp[2]}？` : `允许本次调用 ${name}？`
}

const preview = value => String(value || '').slice(0, 100000)
const outputText = result => preview((result?.content || []).filter(item => item.type === 'text').map(item => item.text).join('\n'))
// A model streams a token at a time; persisting each one costs a row per token.
// Deltas are coalesced into one event per window so the durable history stays
// linear in content, not in chunk count. Boundaries flush immediately, so the
// replay order and the final text never depend on the window size.
const DELTA_WINDOW_BYTES = 2048
const DELTA_WINDOW_MS = 120

/** The kernel message blocks and tool call IDs are private to this adapter. */
export class KernelEvents {
  constructor(messageId, { now = Date.now } = {}) {
    this.initialId = messageId || randomUUID(); this.count = 0; this.current = null
    this.now = now; this.turnStartedAt = null; this.outputStartedAt = null
    this.parts = new Map(); this.tools = new Map(); this.lastStop = null
    this.compaction = null; this.compactionCount = 0
    // A compaction before the first reply opens the message that reply then continues.
    this.reserved = false; this.offset = 0
    this.pending = new Map()
  }
  start() {
    this.outputStartedAt = null; this.offset = 0
    const previous = this.current
    this.current = this.count++ === 0 ? this.initialId : randomUUID()
    // Only the live assistant message keeps its parts; earlier messages were already emitted as events.
    if (previous !== null && previous !== this.current) for (const key of [...this.parts.keys()]) if (key.startsWith(`${previous}:`)) { this.parts.delete(key); this.pending.delete(key) }
    return this.count > 1 ? [{ type: 'message.created', messageId: this.current }] : []
  }
  // One event per window instead of per token. The buffered text is already in
  // `parts`, so snapshots and boundaries never depend on what is still buffered.
  flushPart(key) {
    const buffer = this.pending.get(key), part = this.parts.get(key)
    this.pending.delete(key)
    if (!buffer || !part) return []
    const revision = part.revision + 1
    this.parts.set(key, { ...part, revision })
    return [{ type: buffer.field === 'input' ? 'part.input.delta' : 'part.delta', messageId: buffer.messageId, partId: buffer.partId, revision, text: buffer.text }]
  }
  flush() {
    return [...this.pending.keys()].flatMap(key => this.flushPart(key))
  }
  snapshot(messageId, part) {
    const key = `${messageId}:${part.id}`
    // The snapshot is authoritative, so a buffered delta for this part must land
    // first; otherwise its text would be dropped when the snapshot is a no-op.
    const flushed = this.pending.has(key) ? this.flushPart(key) : []
    const previous = this.parts.get(key)
    const next = { ...part, revision: previous?.revision || 0 }
    if (previous && JSON.stringify(previous) === JSON.stringify(next)) return flushed
    if (previous) {
      for (const field of previous.type === 'tool' ? ['input'] : ['text']) {
        if (typeof previous[field] !== 'string' || typeof part[field] !== 'string' || !part[field].startsWith(previous[field]) || part[field].length === previous[field].length) continue
        const { [field]: priorValue, revision: priorRevision, ...priorRest } = previous
        const { [field]: nextValue, ...nextRest } = part
        if (JSON.stringify(priorRest) === JSON.stringify(nextRest)) return [...flushed, ...this.append(messageId, part.id, field, nextValue.slice(priorValue.length))]
      }
    }
    next.revision++
    this.parts.set(key, next)
    return [...flushed, { type: 'part.snapshot', messageId, part: next }]
  }
  append(messageId, partId, field, delta) {
    const key = `${messageId}:${partId}`, previous = this.parts.get(key)
    if (!previous || !delta) return []
    const text = String(delta || ''), full = field === 'input' || previous.type === 'reasoning' ? preview((previous[field] || '') + text) : (previous[field] || '') + text, appended = full.slice((previous[field] || '').length)
    if (!appended) return []
    // The part content advances immediately; only the durable event is buffered.
    this.parts.set(key, { ...previous, [field]: full })
    const buffer = this.pending.get(key)
    if (buffer) buffer.text += appended
    else this.pending.set(key, { messageId, partId, field, text: appended, at: this.now() })
    const pending = this.pending.get(key)
    // A window closes on size or age; the age is re-checked on the next delta, so
    // a stalled stream is flushed by the next event rather than a timer.
    if (Buffer.byteLength(pending.text) < DELTA_WINDOW_BYTES && this.now() - pending.at < DELTA_WINDOW_MS) return []
    return this.flushPart(key)
  }
  content(content, final = false, endedIndex = -1) {
    return (content || []).flatMap((block, index) => {
      const part = { id: `content-${index}`, order: this.offset + index }
      const status = final || index < content.length - 1 || index === endedIndex || this.parts.get(`${this.current}:${part.id}`)?.status === 'completed' ? 'completed' : 'running'
      if (block.type === 'text') return this.snapshot(this.current, { ...part, type: 'text', text: block.text || '', status })
      if (block.type === 'thinking') return this.snapshot(this.current, { ...part, type: 'reasoning', text: preview(block.thinking), status })
      if (block.type === 'toolCall' && final) {
        const input = JSON.stringify(block.arguments || {}, null, 2)
        this.tools.set(block.id, { messageId: this.current, partId: part.id, name: block.name, input: block.arguments || {} })
        return this.snapshot(this.current, { ...part, type: 'tool', name: block.name, input: preview(input), summary: '', status: 'pending' })
      }
      return []
    })
  }
  // The kernel 1.4 RPC emits compact deltas without message/partial snapshots.
  update(update) {
    const match = update?.type?.match(/^(text|thinking|toolcall)_(start|delta|end)$/)
    if (!match || !Number.isSafeInteger(update.contentIndex) || update.contentIndex < 0) return []
    const [, kind, state] = match
    const id = `content-${update.contentIndex}`, previous = this.parts.get(`${this.current}:${id}`)
    const base = { id, order: this.offset + update.contentIndex }
    // Some providers delay *_end until the whole response ends. A new block
    // also closes earlier thinking/text, just as the full snapshot mapper does.
    const completed = previous ? [] : [...this.parts.entries()].flatMap(([key, part]) =>
      key.startsWith(`${this.current}:`) && part.order < base.order && ['text', 'reasoning'].includes(part.type) && part.status === 'running'
        ? this.snapshot(this.current, { ...part, status: 'completed' }) : [])
    if (kind !== 'toolcall') {
      if (state === 'delta' && previous) return [...completed, ...this.append(this.current, id, 'text', update.delta)]
      const text = state === 'end' ? update.content ?? previous?.text ?? '' : state === 'delta' ? (previous?.text || '') + update.delta : ''
      return [...completed, ...this.snapshot(this.current, { ...base, type: kind === 'thinking' ? 'reasoning' : 'text', text: kind === 'thinking' ? preview(text) : text, status: state === 'end' ? 'completed' : 'running' })]
    }
    if (state === 'end') {
      const tool = update.toolCall
      if (!tool?.id || !tool.name) throw new Error('SparkACEHarness 工具事件缺少对应调用')
      this.tools.set(tool.id, { messageId: this.current, partId: id, name: tool.name, input: tool.arguments || {} })
      return [...completed, ...this.snapshot(this.current, { ...base, type: 'tool', name: tool.name, input: preview(JSON.stringify(tool.arguments || {}, null, 2)), summary: '', status: 'pending' })]
    }
    const name = update.toolName || previous?.name || ''
    if (state === 'delta' && previous?.name === name) return [...completed, ...this.append(this.current, id, 'input', update.delta)]
    return [...completed, ...this.snapshot(this.current, { ...base, type: 'tool', name, input: state === 'delta' ? preview((previous?.input || '') + update.delta) : '', summary: '', status: 'pending' })]
  }
  // Every non-delta event is a boundary: whatever the model streamed before it
  // must be durable first, so replay order and revisions never depend on timing.
  apply(event) {
    const streaming = event.type === 'message_update' && /_delta$/.test(event.assistantMessageEvent?.type || '')
    return [...(streaming ? [] : this.flush()), ...this.applyNative(event)]
  }
  applyNative(event) {
    if (event.type === 'compaction_start' || event.type === 'compaction_end') {
      const opening = !this.current, events = opening ? this.start() : []
      if (opening) this.reserved = true
      this.compaction ??= { messageId: this.current, id: `compaction-${++this.compactionCount}`, order: [...this.parts.keys()].filter(key => key.startsWith(`${this.current}:`)).length, reason: event.reason }
      const running = event.type === 'compaction_start', failed = !running && (event.aborted || !event.result)
      const status = running ? 'running' : failed ? (event.aborted ? 'cancelled' : 'failed') : 'completed'
      const { messageId, ...part } = this.compaction, result = status === 'completed' ? event.result : null
      const count = value => Number.isFinite(value) && value >= 0 ? Math.round(value) : undefined
      // The completed part is the product checkpoint; failures carry no private diagnostics.
      const checkpoint = result ? { text: event.checkpoint?.summary, tokensBefore: count(result.tokensBefore), tokensAfter: count(result.estimatedTokensAfter), retainUserTurns: event.checkpoint?.retainUserTurns } : {}
      const snapshots = this.snapshot(messageId, { ...part, reason: part.reason || event.reason, type: 'context-compaction', status, ...Object.fromEntries(Object.entries(checkpoint).filter(([, value]) => value !== undefined && value !== '')) })
      if (!running) this.compaction = null
      return [...events, ...snapshots]
    }
    // The kernel starts each model request with turn_start; it is the first-token baseline.
    if (event.type === 'turn_start') { this.turnStartedAt = this.now(); return [] }
    if (event.type === 'message_start' && event.message?.role === 'assistant') {
      if (!this.reserved) return this.start()
      // The reply's blocks follow the parts already in the reserved message.
      this.reserved = false; this.outputStartedAt = null
      this.offset = [...this.parts.keys()].filter(key => key.startsWith(`${this.current}:`)).length
      return []
    }
    if (event.type === 'message_update' && (!event.message || event.message.role === 'assistant')) {
      const events = this.current ? [] : this.start()
      const update = event.assistantMessageEvent
      if (this.outputStartedAt === null && /_delta$/.test(update?.type || '')) this.outputStartedAt = this.now()
      const endedIndex = ['text_end', 'thinking_end'].includes(update?.type) ? update.contentIndex : -1
      return [...events, ...(event.message ? this.content(event.message.content, false, endedIndex) : this.update(update))]
    }
    if (event.type === 'message_end' && event.message?.role === 'assistant') {
      const events = this.current ? [] : this.start()
      this.lastStop = event.message.stopReason
      const native = nativeUsage(event.message.usage), ended = this.now()
      const timing = native && this.outputStartedAt !== null ? {
        ...(this.turnStartedAt !== null && this.outputStartedAt >= this.turnStartedAt ? { firstTokenMs: Math.round(this.outputStartedAt - this.turnStartedAt) } : {}),
        ...(native.outputTokens > 0 && ended - this.outputStartedAt >= 1 ? { generationMs: Math.round(ended - this.outputStartedAt) } : {}),
      } : {}
      const usage = native ? { ...native, ...timing } : null
      this.outputStartedAt = null; this.turnStartedAt = null
      return [...events, ...this.content(event.message.content, true), ...(usage ? [{ type: 'message.usage', messageId: this.current, usage }] : [])]
    }
    if (['tool_execution_start', 'tool_execution_update', 'tool_execution_end'].includes(event.type)) {
      const tool = this.tools.get(event.toolCallId)
      if (!tool || tool.name !== event.toolName) throw new Error('SparkACEHarness 工具事件缺少对应调用')
      const part = this.parts.get(`${tool.messageId}:${tool.partId}`)
      const ended = event.type === 'tool_execution_end'
      const events = this.snapshot(tool.messageId, { ...part, status: ended ? (event.isError ? 'failed' : 'completed') : 'running',
        summary: ended ? outputText(event.result) : event.type === 'tool_execution_update' ? outputText(event.partialResult) : '' })
      // A finished tool call needs no entry any more: permission/question placeholders arrive before the end.
      if (ended) this.tools.delete(event.toolCallId)
      return events
    }
    return []
  }
  // The kernel retries a transient provider failure in a new reply and drops the failed one from
  // the model context. Its partial text is withdrawn from view, and tool calls it never ran
  // stop spinning. Parts keep their type and order, which the chat contract requires.
  retry() {
    if (!this.current) return this.flush()
    const flushed = this.flush()
    return [...flushed, ...[...this.parts.entries()].flatMap(([key, part]) => {
      if (!key.startsWith(`${this.current}:`) || part.order < this.offset) return []
      if (part.type === 'text' && part.text) return this.snapshot(this.current, { ...part, text: '', status: 'completed' })
      if (part.type === 'tool' && part.status === 'pending') return this.snapshot(this.current, { ...part, status: 'cancelled' })
      return []
    })]
  }
  question(event) {
    const payload=JSON.parse(event.placeholder)
    const tool=this.tools.get(payload.toolCallId)
    if(!tool||tool.name!=='question'||JSON.stringify(tool.input)!==JSON.stringify(payload.input))throw new Error('问题与调用不匹配')
    return {id:randomUUID(),kind:'question',messageId:tool.messageId,toolPartId:tool.partId,title:'请回答问题',details:JSON.stringify({questions:validateQuestions(payload.input.questions)})}
  }
  permission(event) {
    let payload
    try { payload = JSON.parse(event.placeholder) } catch { throw new Error('SparkACEHarness 工具确认内容无效') }
    const tool = this.tools.get(payload.toolCallId)
    if (!tool || tool.name !== payload.toolName || JSON.stringify(tool.input) !== JSON.stringify(payload.input)) throw new Error('SparkACEHarness 工具确认与调用不匹配')
    return { id: randomUUID(), messageId: tool.messageId, toolPartId: tool.partId, title: permissionTitle(tool.name), details: JSON.stringify(payload.input, null, 2) }
  }
}
