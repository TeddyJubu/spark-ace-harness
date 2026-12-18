import path from 'node:path'
import { MAX_MODEL_REQUEST_BYTES } from '../policy/artifacts.js'

// Every image a tool returned is resent with each later request, and a vision request pays for
// each one again: in a 66-minute Excel run the model step time grew ~0.86 s per image in context
// (R² 0.94) until a 44-token step took a minute with 56 screenshots attached. The kernel keeps history
// images forever, so at its turn_end boundary we persist native context_edit entries that replace
// older tool images with a note. The raw transcript, UI and exports keep every original.
// User attachments are never touched.

// Images that stay attached: one before/after pair. Each attached image is uploaded again with
// every request; with 4 kept and batched retirement a screenshot-checking run carried 4–7
// screenshots (2–3 MB) per step. Retired images say how to fetch them again when still needed.
export const KEEP_RECENT_IMAGES = 2

// Same source as a later image (re-reading a file) means the older picture is stale.
function imageSource(result, call, cwd) {
  if (result.toolName === 'read' && typeof call?.arguments?.path === 'string') return path.resolve(cwd, call.arguments.path)
  return result.toolCallId
}

function retiredContent(content, source, file) {
  const note = file
    ? `[Image removed from context: ${source}. Use read if needed again.]`
    : '[Image removed from context. Fetch it again if needed.]'
  return content.map(block => block.type === 'image' ? { type: 'text', text: note } : block)
}

const imageBytes = message => message.content.reduce((sum, block) => sum + (block.type === 'image' ? Buffer.byteLength(block.data) : 0), 0)

/**
 * entries: The kernel's projected context entries ({ sourceEntry, messages }). Returns context_edit drafts
 * retiring every tool image outside the newest KEEP_RECENT_IMAGES distinct sources. Edits are
 * batched: they invalidate the cached prefix from the first edited message, so they are only
 * committed once at least a full window of images can go.
 *
 * requestBytes is the size the next request would have. Above maxRequestBytes the proxy refuses it
 * (413) and the kernel takes that as a context overflow: it summarizes the text, keeps the recent images,
 * and fails again with the same bytes (2026-12-08: 7–8 MB of screenshots, five compactions in one
 * run, then "context overflow recovery failed"). Only retiring images shrinks those bytes, so then
 * the oldest images go at once, the kept window included, until the request fits.
 */
export function planImageRetention(entries, { cwd = process.cwd(), keep = KEEP_RECENT_IMAGES, requestBytes = 0, maxRequestBytes = MAX_MODEL_REQUEST_BYTES } = {}) {
  const calls = new Map(), images = []
  for (const entry of entries) {
    const message = entry.messages[0]
    if (entry.sourceEntry.type !== 'message' || !message) continue
    if (message.role === 'assistant') for (const block of message.content || []) if (block.type === 'toolCall') calls.set(block.id, block)
    if (message.role === 'toolResult' && message.content?.some(block => block.type === 'image'))
      images.push({ id: entry.sourceEntry.id, message, source: imageSource(message, calls.get(message.toolCallId), cwd), bytes: imageBytes(message) })
  }
  const kept = [], sources = new Set(), retired = new Set()
  for (const image of images.toReversed()) {
    if (sources.size < keep && !sources.has(image.source)) { sources.add(image.source); kept.unshift(image) }
    else retired.add(image)
  }
  let excess = requestBytes - maxRequestBytes
  const oversized = excess > 0
  for (const image of retired) excess -= image.bytes
  for (const image of kept) {
    if (excess <= 0) break
    retired.add(image); excess -= image.bytes
  }
  if (!oversized && retired.size < keep) return []
  return images.filter(image => retired.has(image)).map(({ id, message, source }) => ({ type: 'context_edit', targetId: id,
    replacement: { content: retiredContent(message.content, source, source !== message.toolCallId) } }))
}

export function registerImageRetention(kernel) {
  let requestBytes = 0
  kernel.on('before_provider_request', event => { requestBytes = Buffer.byteLength(JSON.stringify(event.payload)) })
  kernel.on('turn_end', event => {
    // The next request resends the last one plus what this turn added. A failed reply (such as a
    // 413) is dropped before the kernel retries, so the retry carries what the failed request carried.
    const added = event.message.stopReason === 'error' ? 0 : [event.message, ...event.toolResults].reduce((sum, message) => sum + Buffer.byteLength(JSON.stringify(message)), 0)
    const edits = planImageRetention(event.context.contextEntries, { requestBytes: requestBytes + added })
    if (edits.length) return { entries: [...event.entries, ...edits] }
  })
}
