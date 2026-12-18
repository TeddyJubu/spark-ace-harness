// Translate the shared context budget into the kernel 1.4 compaction settings.
// The threshold is compared with provider usage plus chars/4 estimates of later
// tool results; the kernel's request side estimates chars/3.5, so the trigger is taken at 3.5/4
// and the kept range at most a quarter of it, keeping the full output allowance after
// compaction (see docs/MECHANISMS.md). keepRecentTokens is counted
// in the kernel's chars/4 estimate, so it is also divided by the conversation's token scale.
const REQUEST_ESTIMATE = 3.5 / 4
export function kernelCompactionSettings(budget, scale = 1) {
  const threshold = Math.floor(budget.input * REQUEST_ESTIMATE)
  return {
    enabled: true,
    reserveTokens: Math.min(budget.window - 1, budget.window - threshold),
    keepRecentTokens: Math.max(1, Math.floor(Math.min(budget.keep, threshold / 4) / scale)),
  }
}
