export const USAGE_FIELDS = ['inputTokens', 'outputTokens', 'totalTokens', 'cacheReadTokens', 'cacheWriteTokens', 'reasoningTokens']

// Input includes cache reads/writes; output includes reasoning. Detail fields are subsets.
export function normalizeUsage(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Token 用量无效')
  const usage = {}
  for (const key of USAGE_FIELDS) {
    if (value[key] === undefined) continue
    if (!Number.isSafeInteger(value[key]) || value[key] < 0) throw new Error('Token 用量必须为非负整数')
    usage[key] = value[key]
  }
  if (usage.inputTokens === undefined || usage.outputTokens === undefined) throw new Error('Token 用量缺少输入或输出')
  const total = usage.inputTokens + usage.outputTokens
  if (!Number.isSafeInteger(total) || (usage.totalTokens !== undefined && usage.totalTokens !== total) ||
      (usage.cacheReadTokens || 0) + (usage.cacheWriteTokens || 0) > usage.inputTokens ||
      (usage.reasoningTokens || 0) > usage.outputTokens) throw new Error('Token 用量总数不一致')
  return { ...usage, totalTokens: total }
}

// The kernel initializes usage to zero even when the provider sends none. Treat that placeholder as
// unavailable; never estimate from text or model limits.
export function nativeUsage(value) {
  if (!value) return null
  try {
    const usage = normalizeUsage({
      inputTokens: value.input === undefined ? undefined : value.input + (value.cacheRead || 0) + (value.cacheWrite || 0),
      outputTokens: value.output, cacheReadTokens: value.cacheRead, cacheWriteTokens: value.cacheWrite,
    })
    return usage.totalTokens > 0 ? usage : null
  } catch { return null }
}
