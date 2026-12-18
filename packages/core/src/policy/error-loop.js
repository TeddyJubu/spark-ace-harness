// Repeated-error detection for the agent loop. A loop is the same failure recurring while the
// model keeps changing its attempts: Gemini CLI's loop prompt counts "each iteration ... encounters
// the same error" as no progress, while different errors are debugging progress; OpenHands'
// StuckDetector nudges once a failing action repeats its error a threshold number of times; Cline
// stops after 6 consecutive mistakes. Here attempts differ (rewritten scripts), so the signature is
// the error alone, counted since the last user input. Edge replay: .loop/edge-offload-live-20261116-dccaae0.

// OpenHands nudges once a failing action repeats its error a threshold number of times. The note
// states the fact and leaves the decision to the model: an order to stop and report (Cline's
// consecutive-mistake limit) ended edge tasks with less than the model had already worked out.
export const ERROR_REMINDER_COUNTS = Object.freeze([3, 6])

const TRACEBACK = 'Traceback (most recent call last):'
const EXCEPTION_LINE = /^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning))(?::\s?(.*))?$/
// `command | head` closes the pipe early by design; Python then prints BrokenPipeError even
// though the command did what was asked. It is never a loop signal.
const BENIGN_EXCEPTIONS = new Set(['BrokenPipeError'])
const VALIDATION = /^Validation failed for tool "[^"]+":\n((?:[ \t]+- .*\n?)+)/
const BASH_STATUS = /^Command exited with code (\d+)$/
const MAX_SIGNATURE = 240

const squeeze = text => text.replace(/\s+/g, ' ').trim().slice(0, MAX_SIGNATURE)

export const resultText = content => typeof content === 'string' ? content
  : (content || []).filter(block => block?.type === 'text').map(block => block.text).join('\n')

/** Final exception line of the last Python traceback in `text`, or null. */
export function pythonException(text) {
  const start = text.lastIndexOf(TRACEBACK)
  if (start < 0) return null
  const lines = text.slice(start + TRACEBACK.length).split('\n')
  for (let index = lines.length - 1; index >= 0; index--) {
    const line = lines[index].trim(), match = line.match(EXCEPTION_LINE)
    if (match) return BENIGN_EXCEPTIONS.has(match[1].split('.').at(-1)) ? null : line
  }
  return null
}

/**
 * Stable key for a failed tool result, or null when the result is not a failure. Bash output is
 * a failure when it ends in a Python traceback even if the pipeline exited 0 (`python x.py | head`
 * reports head's status). Schema validation failures key on the failing fields, not the values.
 */
export function errorSignature(toolName, isError, content) {
  const text = resultText(content)
  if (isError) {
    const validation = text.match(VALIDATION)
    if (validation) return `${toolName}\0invalid\0${validation[1].split('\n').map(line => line.trim()).filter(Boolean).sort().join('|')}`
    const exception = pythonException(text)
    if (exception) return `python\0${squeeze(exception)}`
    const lines = text.split('\n').map(line => line.trim()).filter(Boolean)
    if (toolName === 'bash') {
      // The kernel appends the exit status; the cause is the last line before it, not the first line
      // of output (often ordinary data that repeats across unrelated failures).
      const status = lines.at(-1)?.match(BASH_STATUS)
      const cause = status ? lines.at(-2) : lines.at(-1)
      if (!cause || BENIGN_EXCEPTIONS.has(cause.match(EXCEPTION_LINE)?.[1])) return null
      return `bash\0${squeeze(cause)}${status ? ` (exit ${status[1]})` : ''}`
    }
    return lines[0] ? `${toolName}\0${squeeze(lines[0])}` : null
  }
  if (toolName === 'bash') {
    const exception = pythonException(text)
    if (exception) return `python\0${squeeze(exception)}`
  }
  return null
}

/** Human-readable error for a signature, as shown to the model. */
export const signatureText = signature => signature.split('\0').at(-1).split('|').join('; ')

export function errorReminder(signature, count, alternatives = []) {
  const tools = alternatives.length ? ` Try an active skill tool if appropriate (${alternatives.join(', ')}).` : ''
  return `Same error ${count} times: ${signatureText(signature)}. Earlier changes did not fix it. Find and correct the specific input or syntax that caused it.${tools}`
}

/**
 * Counts signatures since the last reset; returns the count when a reminder is due, else 0.
 * Calls from one model response are one attempt (OpenHands: "the model sees their errors
 * together"), so a signature counts at most once per `attempt`.
 */
export function createErrorLoopTracker() {
  const counts = new Map(), lastAttempt = new Map()
  return {
    reset() { counts.clear(); lastAttempt.clear() },
    record(signature, attempt) {
      if (!signature || (attempt !== undefined && lastAttempt.get(signature) === attempt)) return 0
      lastAttempt.set(signature, attempt)
      const count = (counts.get(signature) || 0) + 1
      counts.set(signature, count)
      return ERROR_REMINDER_COUNTS.includes(count) ? count : 0
    },
  }
}
