import { REPETITION_TYPE, cleanedText, runawayNotice, runawayVerdict } from '../policy/repetition.js'
import { PREAMBLE_CHARS } from '../model/edge-model-gateway.js'

// The edge model gateway turns a runaway thought into an action step and
// cuts a looping reply; this guard keeps the runaway part out of the stored message (Hermes
// replaces looped bytes because replaying them re-seeds the loop). Only a response left with
// neither a reply nor a tool call asks the kernel for one corrected request. It never calls
// ctx.abort(): in the kernel that ends the whole run. At most two corrections per user input; after that
// the response stands and the run ends normally.
const MAX_CORRECTIONS = 2
// A response cut at the gateway's output limit before its tool call was complete: Ollama sends
// nothing of an unfinished call, so the model only sees its own sentence announcing it.
const TRUNCATED_NOTICE = 'The last output reached the length limit. No tool call ran. Split the work into several calls, one section or sheet at a time. Use SQL to compute rows instead of writing them by hand.'

export function registerStreamGuard(kernel) {
  let pending = null, corrections = 0
  kernel.on('input', event => { if (event.source !== 'extension') corrections = 0 })
  kernel.on('message_end', event => {
    const message = event.message
    if (message?.role !== 'assistant') return
    const field = { thinking: 'thinking', text: 'text' }
    const joined = type => (message.content || []).filter(block => block.type === type).map(block => block[field[type]] || '').join('')
    const verdict = runawayVerdict({ thinking: joined('thinking'), text: joined('text') })
    if (!verdict) {
      // A text-only response may end at the configured output cap. Tool runs use
      // the correction to recover a tool call that was cut off before it arrived.
      if (message.stopReason === 'length' && kernel.getActiveTools().length &&
        !(message.content || []).some(block => block.type === 'toolCall')) pending = { kind: 'length' }
      return
    }
    const content = (message.content || []).map(block => block.type === 'thinking' ? { ...block, thinking: cleanedText(block.thinking || '', verdict, 'thinking') }
      : block.type === 'text' ? { ...block, text: cleanedText(block.text || '', verdict, 'text') } : block)
    // A tool call, or a reply that is not itself the loop, is an action: nothing to correct.
    const acted = content.some(block => block.type === 'toolCall') || (verdict.field !== 'text' && joined('text').trim().length >= PREAMBLE_CHARS)
    if (!acted) pending = verdict
    return { message: { ...message, content } }
  })
  kernel.on('agent_before_settle', event => {
    if (!pending) return
    const verdict = pending
    pending = null
    if (corrections >= MAX_CORRECTIONS) return
    corrections++
    return {
      entries: [...event.entries, { type: 'custom_message', customType: REPETITION_TYPE, content: verdict.kind === 'length' ? TRUNCATED_NOTICE : runawayNotice(verdict, corrections), display: false }],
      continue: true,
    }
  })
}
