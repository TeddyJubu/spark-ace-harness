import fs from 'node:fs/promises'

// After a native compaction, the checkpoint as the kernel saved it. The RPC wire carries only token
// counts (the compact projection keeps events small), so the summary and the kept range come
// from the compaction entry the kernel appended to its session file before the event. A kept range
// starting inside a turn also keeps that turn's user message.
export async function kernelCheckpoint(sessionFile) {
  const entries = (await fs.readFile(sessionFile, 'utf8')).split('\n').filter(Boolean).map(line => JSON.parse(line))
  const compaction = entries.findLast(entry => entry.type === 'compaction')
  if (!compaction?.summary) throw new Error('SparkACEHarness 未保存上下文压缩摘要')
  const start = entries.findIndex(entry => entry.id === compaction.firstKeptEntryId)
  const kept = start < 0 ? [] : entries.slice(start, entries.indexOf(compaction))
  const isUser = entry => entry?.type === 'message' && entry.message?.role === 'user'
  return { summary: compaction.summary, retainUserTurns: Math.max(1, kept.filter(isUser).length + (start >= 0 && isUser(entries[start]) ? 0 : 1)) }
}
