// One context budget per model, in provider tokens. Each kernel translates it
// into its own native compaction settings; see docs/MECHANISMS.md.

// Default reply reserve applies only when the service has no declared output
// limit. An explicit maximum is sent intact and must fit beside the input.
// Native compaction consumes this budget; the host does not trigger extra rounds.
export const REPLY_RESERVE_TOKENS = 32000

// context: total window. output: the declared output limit, absent when the service
// declares none (each kernel then uses its own default). reply: room kept for a reply.
export function modelTokenLimits(profile) {
  const output = profile.outputTokenLimit
  const declared = profile.contextWindow ?? (profile.inputTokenLimit ? profile.inputTokenLimit + (output ?? REPLY_RESERVE_TOKENS) : undefined)
  // An undeclared window is assumed small, so compaction still happens in time.
  const context = declared ?? 32768
  // Unless both limits are declared, a quarter of the window keeps the model usable.
  const reply = output && declared ? output : Math.min(output ?? REPLY_RESERVE_TOKENS, Math.floor(context / 4))
  return { context, ...(profile.inputTokenLimit ? { input: profile.inputTokenLimit } : {}), ...(output ? { output } : {}), reply }
}

// CJK, kana, hangul and full-width forms cost about one token per character in
// common tokenizers; other text costs about one token per four characters.
const WIDE = /[⺀-鿿가-힯豈-﫿︰-﹏＀-￯]/gu
export const IMAGE_TOKENS = 1500

export function estimateTokens(text = '') {
  if (!text) return 0
  const wide = text.match(WIDE)?.length || 0
  return wide + Math.ceil((text.length - wide) / 4)
}

// Both kernels estimate chars/4 when choosing what to keep. Their keep budgets
// are divided by this ratio so CJK conversations keep what was intended.
export function kernelTokenScale(text = '') {
  if (!text) return 1
  return Math.min(4, Math.max(1, estimateTokens(text) / Math.ceil(text.length / 4)))
}

// window: effective total window. safety: provider-side slack (the kernel reserves 4096
// itself; larger windows keep 5%). input: tokens the conversation may occupy
// before compaction. keep: recent context left verbatim after compaction.
// seed: the most a rebuilt history may occupy, so its summary request still fits.
export function contextBudget(limits) {
  const window = Math.min(limits.context, limits.input ? limits.input + limits.reply : limits.context)
  const safety = Math.max(4096, Math.ceil(window * 0.05))
  const input = Math.max(0, window - limits.reply - safety)
  return { window, reply: limits.reply, safety, input, keep: Math.min(20000, Math.floor(input / 4)), seed: Math.floor(input / 2) }
}

// Host-owned instructions and registered schemas are known before rebuilding
// history. Native kernel preambles/schemas and provider framing are accounted
// for by the kernel itself; these estimates are not provider billing tokens.
export function hostContextEstimate({ system = [], tools = [] } = {}) {
  const systemTokens = system.filter(Boolean).reduce((sum, text) => sum + estimateTokens(text), 0)
  const toolTokens = tools.length ? estimateTokens(JSON.stringify(tools)) : 0
  return { systemTokens, toolTokens, hostTokens: systemTokens + toolTokens }
}
