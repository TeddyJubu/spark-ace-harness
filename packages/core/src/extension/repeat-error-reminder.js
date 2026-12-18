import { readFileSync } from 'node:fs'
import path from 'node:path'
import { createErrorLoopTracker, errorReminder, errorSignature } from '../policy/error-loop.js'

// The model changes its attempts but the same error keeps coming back; identical successful calls
// cost little once superseded results are offloaded (context-offload.js). Observes tool_execution_end because
// The kernel skips tool_result for calls that fail argument validation. It only queues a steering
// reminder; it never blocks a call, rewrites results or changes the active tools.
export const ERROR_REMINDER_TYPE = 'sparkaceharness-repeat-error'
const SKILL_OPERATION = /^skills_op_/
export const SCRIPT_HINT_TYPE = 'sparkaceharness-script-hint'
// What a failing script was doing, and the operation that does it in one call. In round 1 of the
// 20261119 runs, 7 of 15 failed tasks left the skill after one error for Python the 1.7B model
// could not get right (invented openpyxl APIs, brackets, types) and delivered placeholders.
const SCRIPT_WORK = [
  { pattern: /openpyxl|pandas|\bcsv\b|\.xlsx|\.csv|\.xls\b/i, tools: ['skills_op_edge_tables_calculate', 'skills_op_edge_tables_excel'],
    text: 'Use calculate or an excel SQL block to filter, join, summarize, or export rows in one call. Use worksheet names in SQL, sum or compare numeric columns directly, and write the full result. Use scripts for work that SQL cannot do.' },
  // Scripts only: a failed `mv` of a file the user named is a path to correct, not a batch job.
  { pattern: /os\.rename|shutil\.move|\.rename\(/, tools: ['skills_op_edge_files_plan'],
    text: 'For rule- or register-based renames and cleanup, compute all paths in a files_plan SQL block, then use files_apply.' },
]

// Failed shell runs within one user request. Each failure is different, so the per-signature
// count never fires: round 3 of 20261119 lost four tasks to 30 minutes of script repair. One
// factual note; whether to switch tools or deliver what is confirmed stays with the model.
export const SCRIPT_CHURN = [
  { count: 8, text: 'Eight commands or scripts have failed this turn. Switch to a suitable skill tool where possible. Write verified results into the deliverable as you go.' },
]

/** The command and the scripts it runs: `python3 work/calc.py` says nothing about tables itself. */
function scriptText(command, cwd) {
  const base = command.match(/\bcd\s+("[^"]+"|'[^']+'|\S+)/)?.[1]?.replace(/^["']|["']$/g, '') || cwd
  const scripts = [...command.matchAll(/(?:^|\s)("[^"]+\.py"|'[^']+\.py'|[^\s;&|]+\.py)(?=\s|$|;|&|\|)/g)].map(match => match[1].replace(/^["']|["']$/g, ''))
  return [command, ...scripts.map(file => { try { return readFileSync(path.resolve(base, file), 'utf8').slice(0, 65536) } catch { return '' } })].join('\n')
}

/** A one-line pointer to the operation a failed script was reimplementing, or null. */
export function scriptHint(command, active, cwd = process.cwd()) {
  if (typeof command !== 'string' || !/python/i.test(command)) return null
  const text = scriptText(command, cwd)
  // .docx/.pptx templates genuinely need Python; the table SQL hint does not apply.
  if (/\.docx|\.pptx|python-docx|python-pptx/i.test(text) && !/\.xlsx|\.csv/i.test(text)) return null
  const work = SCRIPT_WORK.find(item => item.pattern.test(text) && item.tools.some(tool => active.includes(tool)))
  return work ? work.text : null
}

export function registerRepeatErrorReminder(kernel) {
  const tracker = createErrorLoopTracker()
  let turn = 0
  // New user input, including steering, starts a fresh count.
  const hinted = new Set(), commands = new Map()
  let failures = 0
  kernel.on('tool_execution_start', event => { if (event.toolName === 'bash') commands.set(event.toolCallId, event.args?.command) })
  kernel.on('input', () => { tracker.reset(); hinted.clear(); failures = 0 })
  kernel.on('before_agent_start', () => tracker.reset())
  kernel.on('turn_start', () => { turn++ })
  kernel.on('tool_execution_end', event => {
    if (event.parentToolCallId) return
    const command = commands.get(event.toolCallId)
    commands.delete(event.toolCallId)
    if (event.toolName === 'bash' && event.isError) {
      const churn = SCRIPT_CHURN.find(item => item.count === failures + 1)
      failures++
      if (churn) kernel.sendMessage({ customType: SCRIPT_HINT_TYPE, content: churn.text, display: false }, { deliverAs: 'steer' })
      const hint = scriptHint(command, kernel.getActiveTools())
      if (hint && !hinted.has(hint)) {
        hinted.add(hint)
        kernel.sendMessage({ customType: SCRIPT_HINT_TYPE, content: hint, display: false }, { deliverAs: 'steer' })
      }
    }
    // A user's permission denial is not a syntax loop: it must not count toward error reminders.
    const denial = event.isError && /user denied|用户拒绝|permission denied|denied the skill/i.test(JSON.stringify(event.result?.content || ''))
    if (denial) return
    const signature = errorSignature(event.toolName, event.isError, event.result?.content)
    const count = tracker.record(signature, turn)
    if (!count) return
    const alternatives = kernel.getActiveTools().filter(name => SKILL_OPERATION.test(name))
    kernel.sendMessage({ customType: ERROR_REMINDER_TYPE, content: errorReminder(signature, count, alternatives), display: false }, { deliverAs: 'steer' })
  })
}
