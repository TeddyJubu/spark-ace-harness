// Deterministic context offload for edge execution. Rules and timing are documented in
// docs/MECHANISMS.md. Input is the kernel's projected context: each entry
// carries its original message and the message currently visible to the model (after earlier
// context edits). Output is the set of context edits to commit at this boundary, or none while
// the batch is still too small to justify invalidating the prompt cache.
import path from 'node:path'
import { estimateTokens, IMAGE_TOKENS } from './context-budget.js'
import { errorSignature, signatureText } from './error-loop.js'

// Recent tool uses stay verbatim (Anthropic clear_tool_uses default keep: 3 tool uses).
export const KEEP_RECENT_TOOL_USES = 3
// Minimum tokens a batch must reclaim before it is worth invalidating the prompt cache
// (Anthropic clear_at_least). Swept 2K/5K/10K/20K on the QA-01 session with costs measured on
// the edge server (re-prefill ~100 us/token, cached context ~26 us/token per request); 5K had
// the lowest estimated total time. Re-measure when the serving hardware changes.
export const CLEAR_AT_LEAST_TOKENS = 5000
const PATH_TOOLS = new Set(['read', 'write', 'edit'])
// Excel and Word writers: once one succeeded its content is on disk, and keeping it verbatim in the
// prompt was the largest single item at peak (OF-02 38%, PS-02 36% of 66K-76K tokens, because each
// revision repeats the whole document). Beyond the recent tool uses only the output path stays; a
// revision is written whole again. Plain write keeps the supersession rule, since later edits are
// diffs against its content.
const WRITERS = /^skills_op_edge_(tables_excel|word_markdown)$/
const writtenTo = call => !call.error && WRITERS.test(call.name) && call.args.output

const canonical = value => Array.isArray(value) ? `[${value.map(canonical).join(',')}]`
  : value && typeof value === 'object' ? `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`
    : JSON.stringify(value ?? null)

export function contentTokens(content) {
  if (typeof content === 'string') return estimateTokens(content)
  let total = 0
  for (const block of content || []) {
    if (block.type === 'text') total += estimateTokens(block.text)
    else if (block.type === 'thinking') total += estimateTokens(block.thinking)
    else if (block.type === 'toolCall') total += estimateTokens(block.name + JSON.stringify(block.arguments ?? {}))
    else if (block.type === 'image') total += IMAGE_TOKENS
  }
  return total
}

const textOnly = content => Array.isArray(content) && content.every(block => block.type === 'text')
const textLength = content => typeof content === 'string' ? content.length : (content || []).reduce((sum, block) => sum + (block.text?.length || 0), 0)

function supersession(call, later, cwd) {
  const file = args => typeof args?.path === 'string' ? path.resolve(cwd, args.path) : null
  const same = canonical(call.args) === canonical(later.args)
  if (PATH_TOOLS.has(call.name) && PATH_TOOLS.has(later.name) && file(call.args) && file(call.args) === file(later.args)) {
    if (later.error) return null
    const fullRead = later.name === 'read' && later.args.offset === undefined && later.args.limit === undefined
    if (call.name === 'read' && (later.name !== 'read' || same)) return later.name === 'read' ? 'reread with same arguments' : 'file later modified'
    if (call.name !== 'read' && (later.name === 'write' || fullRead)) return later.name === 'write' ? 'file later overwritten' : 'file later read in full'
    if (call.error) return 'later call on this file succeeded'
    return null
  }
  if (call.name === 'bash' && later.name === 'bash' && call.args?.command === later.args?.command) return 'same command rerun'
  if (!PATH_TOOLS.has(call.name) && call.name === later.name && same) return 'same call repeated'
  return null
}

// A failed attempt stays visible as its error line: a rerun of the same command after the script
// was rewritten does not make the earlier error stale, it records what was already tried. Nothing is
// fetched back from a stub (edge runs called the restore tool 0 times for 92 offload edits), so the
// stub itself carries what the model needs: the failure, and where the content now is.
// The failure text is the same one the repeated-error reminder keys on, so both agree on what failed.
const FAILURE_LINE_LIMIT = 200
function failureLine(call) {
  const signature = errorSignature(call.name, call.error, call.result)
  return signature ? signatureText(signature).slice(0, FAILURE_LINE_LIMIT) : null
}

function resultStub(call, reason) {
  const failure = failureLine(call)
  return `[Offloaded: ${reason}. ${failure ? `Error: ${failure}. ` : ''}${textLength(call.result)} chars. Reread or rerun if needed.]`
}
const inputStub = reason => `[Offloaded: ${reason}. Use read for current disk contents.]`

function stubArguments(call, reason) {
  let first = true
  const visit = (value, key) => {
    if (key === 'path' || key === 'output') return value
    if (typeof value === 'string') {
      const text = first ? inputStub(reason) : '[Offloaded]'
      first = false
      return text
    }
    if (Array.isArray(value)) return value.map(item => visit(item))
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([name, item]) => [name, visit(item, name)]))
    return value
  }
  return visit(call.args)
}

// A failed call's own text is what a small model copies into its retry: appending the failed call
// verbatim raised the chance of repeating it from 0.06 to 0.54 for 135M-1.7B models, and replacing
// it with a short runtime description removed 76% of that effect, while "do not repeat" wording
// did nothing (Feedback That Backfires, arXiv 2608.23651). Long arguments of failed calls are
// therefore cut, but only the argument the error names: cutting every long field also cut the
// correct document next to a wrong `data` (HR-02: the cut spec came back as the next spec). A call
// that failed while running (missing file, SQL error) names no argument and stays as it was; the
// error-loop breaker handles repeats. Short values always stay.
const FAILED_ARGUMENT_LIMIT = 200
const VALIDATION = /Validation failed for tool|INVALID_ARGUMENTS/
function blamedFields(call) {
  const text = typeof call.result === 'string' ? call.result : (call.result || []).map(block => block.text || '').join('\n')
  if (!VALIDATION.test(text)) return null
  const fields = new Set([...text.matchAll(/^\s+- ([^:\s]+):/gm)].map(match => match[1].split(/[.[/]/)[0]))
  for (const match of text.matchAll(/"path":\s*\[\s*"([^"]+)"/g)) fields.add(match[1])
  return fields
}
function failedArguments(args, call) {
  const fields = blamedFields(call)
  if (!fields || !args || typeof args !== 'object') return args
  const all = fields.has('root') || fields.size === 0
  const cut = value => JSON.stringify(value).length > FAILED_ARGUMENT_LIMIT
    ? `[Invalid argument: ${typeof value === 'string' ? value.length : JSON.stringify(value).length} chars omitted. Fix using the error.]` : value
  return Object.fromEntries(Object.entries(args).map(([name, value]) => [name, all || fields.has(name) ? cut(value) : value]))
}

/**
 * entries: [{ id, original, current }] in projected order; `current` is null when the entry
 * contributes no model message. Returns { edits, reclaimed, reprefill } where edits are the kernel
 * context_edit drafts (empty until the batch reclaims at least `clearAtLeast` tokens).
 */
export function planOffload(entries, { cwd = process.cwd(), keep = KEEP_RECENT_TOOL_USES, clearAtLeast = CLEAR_AT_LEAST_TOKENS } = {}) {
  const calls = [], results = new Map()
  let lastUser = -1
  entries.forEach((entry, index) => {
    const message = entry.original
    if (!entry.current) return
    if (message.role === 'user') lastUser = index
    if (message.role === 'assistant') for (const block of message.content || []) {
      if (block.type === 'toolCall') calls.push({ id: block.id, name: block.name, args: block.arguments || {}, entryIndex: index })
    }
    if (message.role === 'toolResult') results.set(message.toolCallId, { index, message })
  })
  for (const call of calls) {
    const result = results.get(call.id)
    Object.assign(call, { resultIndex: result?.index, result: result?.message.content, error: Boolean(result?.message.isError) })
  }
  const settled = calls.filter(call => call.resultIndex !== undefined)
  const offloaded = new Map()
  const written = new Map()
  settled.slice(0, Math.max(0, settled.length - keep)).forEach((call, position) => {
    for (const later of settled.slice(position + 1)) {
      const reason = supersession(call, later, cwd)
      if (reason) { offloaded.set(call.id, reason); break }
    }
    if (!offloaded.has(call.id) && writtenTo(call)) written.set(call.id, `content was written to ${writtenTo(call)}`)
  })

  const failed = new Set(settled.filter(call => errorSignature(call.name, call.error, call.result)).map(call => call.id))
  const desired = new Map(), urgent = new Set()
  entries.forEach((entry, index) => {
    if (!entry.current) return
    const message = entry.original
    if (message.role === 'toolResult' && offloaded.has(message.toolCallId) && textOnly(message.content)) {
      const call = calls.find(item => item.id === message.toolCallId)
      desired.set(index, [{ type: 'text', text: resultStub(call, offloaded.get(call.id)) }])
    }
    if (message.role === 'assistant') {
      let changed = false
      const content = (message.content || []).flatMap(block => {
        // Thinking is kept for the turn in progress (tool results continue it) and removed from earlier turns.
        if (block.type === 'thinking' && index < lastUser) { changed = true; return [] }
        const reason = block.type === 'toolCall' && ((['write', 'edit'].includes(block.name) && offloaded.get(block.id)) || written.get(block.id))
        if (reason) {
          // The deliverable draft (spec) is what the model revises before settle: keep it whole.
          if (typeof block.arguments?.spec === 'string') return [block]
          changed = true
          const call = calls.find(item => item.id === block.id)
          return [{ ...block, arguments: stubArguments(call, reason) }]
        }
        if (block.type === 'toolCall' && failed.has(block.id)) {
          const args = failedArguments(block.arguments || {}, calls.find(item => item.id === block.id))
          if (JSON.stringify(args) !== JSON.stringify(block.arguments || {})) { changed = true; urgent.add(index); return [{ ...block, arguments: args }] }
        }
        return [block]
      })
      if (changed) desired.set(index, content)
    }
  })

  let reclaimed = 0, first = Infinity
  const edits = [], urgentEdits = []
  for (const [index, content] of desired) {
    const entry = entries[index]
    if (JSON.stringify(entry.current.content) === JSON.stringify(content)) continue
    reclaimed += contentTokens(entry.current.content) - contentTokens(content)
    first = Math.min(first, index)
    const edit = { type: 'context_edit', targetId: entry.id, replacement: { content } }
    edits.push(edit)
    if (urgent.has(index)) urgentEdits.push(edit)
  }
  if (!edits.length) return { edits: [], reclaimed: 0, reprefill: 0 }
  const tail = entries.slice(first).reduce((sum, entry) => sum + (entry.current ? contentTokens(entry.current.content) : 0), 0)
  const reprefill = tail - reclaimed
  // Pending edits accumulate until the batch is large enough to pay for re-prefilling the tail;
  // failed-call rewrites go out at once (they sit at the end, so the re-prefill is small).
  // Only offload when the reclaim pays for re-prefilling the tail (CTX-03: reprefill was computed but ignored).
  return reclaimed >= clearAtLeast && reclaimed > reprefill ? { edits, reclaimed, reprefill } : { edits: urgentEdits, reclaimed, reprefill }
}
