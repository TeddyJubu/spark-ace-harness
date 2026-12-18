import { planOffload } from '../policy/offload-rules.js'

// The kernel's actionable turn_end boundary persists native context_edit
// entries: the raw transcript, UI and exports keep every original, and only later model
// requests see the offloaded projection. Nothing is fetched back from it: what a stub replaced is a
// file on disk or a call the model can repeat. See docs/MECHANISMS.md.
export function registerContextOffload(kernel) {
  kernel.on('turn_end', event => {
    const entries = event.context.contextEntries.flatMap(entry => entry.sourceEntry.type === 'message'
      ? [{ id: entry.sourceEntry.id, original: entry.sourceEntry.message, current: entry.messages[0] || null }]
      : [])
    const { edits } = planOffload(entries, { cwd: process.cwd() })
    if (edits.length) return { entries: [...event.entries, ...edits] }
  })
}
