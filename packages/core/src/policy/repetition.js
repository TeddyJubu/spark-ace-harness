// Runaway generation inside one model response, decided the same way by the edge model gateway
// (which cuts the stream) and the kernel stream guard (which cleans the stored message and asks for
// one corrected request).
//
// Repetition: QA-01 streamed "高,高,中,低," for 27,000 characters of thinking. Only an exact,
// contiguous tail loop counts, as in Hermes Agent's streaming guard;
// replayed over 934 real assistant messages (990K characters) it flagged only the two QA-01
// loops. Thinking budget: in the ten-case run thinking was p50 468, p90 3,863, p99 16,395
// characters; the few longer ones computed 100 salaries by hand (HR-01), drafted a whole exam
// (EX-01) or kept reconsidering (PS-01). Work of that size belongs in tools.
export const REPETITION_TYPE = 'sparkaceharness-runaway'
export const CHECK_EVERY = 200          // characters of growth between checks (Hermes uses 200)
// Thinking budget in tokens, not UTF-16 characters: a Chinese thought costs about one token per
// character while English costs one per four, so a character cap was 4x looser for English.
export const THINKING_BUDGET_TOKENS = 4000
const WIDE = /[⺀-鿿가-힯豈-﫿︰-﹏＀-￯]/gu
export const thinkingTokens = text => {
  const wide = text.match(WIDE)?.length || 0
  return wide + Math.ceil((text.length - wide) / 4)
}
const MIN_SPAN = 400                    // the loop must cover at least this many trailing characters
const MIN_COPIES = 8                    // and repeat its unit at least this many times
const MAX_PERIOD = 200                  // longest repeated unit considered

/** The repeated unit when the tail of `text` is an exact loop, otherwise null. */
export function repeatedTail(text) {
  const n = text.length
  if (n < MIN_SPAN) return null
  for (let period = 1; period <= MAX_PERIOD; period++) {
    const span = Math.max(MIN_SPAN, period * MIN_COPIES)
    if (span > n) return null
    let loop = true
    for (let index = n - span + period; index < n; index++) {
      if (text[index] !== text[index - period]) { loop = false; break }
    }
    if (loop) return text.slice(n - period)
  }
  return null
}

/** Where the loop that ends `text` with period `unit.length` begins. */
export function loopStart(text, unit) {
  const period = unit.length
  let start = text.length - period
  while (start > 0 && text[start - 1] === text[start - 1 + period]) start--
  return start
}

/** { kind: 'repetition', field, unit } | { kind: 'thinking-budget' } | null for one response so far. */
export function runawayVerdict({ thinking = '', text = '' }) {
  for (const [field, value] of [['thinking', thinking], ['text', text]]) {
    const unit = repeatedTail(value)
    if (unit) return { kind: 'repetition', field, unit }
  }
  return thinkingTokens(thinking) >= THINKING_BUDGET_TOKENS ? { kind: 'thinking-budget' } : null
}

const KEEP_THINKING = 1000
/** The stored form of a cut response: loops and overlong thinking are not replayed to the model. */
export function cleanedText(value, verdict, field) {
  if (verdict.kind === 'repetition' && verdict.field === field) return `${value.slice(0, loopStart(value, verdict.unit))}\n[Repetitive output truncated]`
  if (verdict.kind === 'thinking-budget' && field === 'thinking') return `${value.slice(0, KEEP_THINKING)}\n[Reasoning truncated at the length limit]`
  return value
}

export function runawayNotice(verdict, attempt) {
  const lines = verdict.kind === 'repetition'
    ? [`The previous output repeated “${verdict.unit.trim().slice(0, 40) || verdict.unit.slice(0, 40)}” and was truncated.`,
      'Use tools for bulk row-by-row work. Review the result instead of listing the rows in reasoning or in the reply.']
    : ['The last reasoning exceeded the length limit and was truncated.',
      'Use tools for calculations and pass full drafts straight to the file generation tool.']
  lines.push('Take the next action now.')
  if (attempt > 1) lines.push('This is the second truncation. If you cannot proceed, explain the blocker in one or two sentences and finish.')
  return lines.join('\n')
}
