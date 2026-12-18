import fs from 'node:fs/promises'

// After a native compaction, the checkpoint as the kernel saved it. The RPC wire carries only token
// counts (the compact projection keeps events small), so the summary and the kept range come
// from the compaction entry the kernel appended to its session file before the event. A kept range
// starting inside a turn also keeps that turn's user message.
export async function kernelCheckpoint(sessionFile) {
  // Read backwards from the end of the file in 64 KB chunks: a long session can be tens of MB and the
  // compaction entry sits near its tail.
  const handle = await fs.open(sessionFile, 'r')
  try {
    const { size } = await handle.stat()
    const CHUNK = 64 * 1024
    let position = size, carry = '', entries = null
    while (position > 0) {
      const length = Math.min(CHUNK, position)
      position -= length
      const buffer = Buffer.alloc(length)
      await handle.read(buffer, 0, length, position)
      const text = buffer.toString('utf8') + carry
      const lines = text.split('\n')
      carry = lines.shift() ?? ''
      const parsed = lines.filter(Boolean).map(line => { try { return JSON.parse(line) } catch { return null } })
      // A line cut at the chunk boundary is parsed only after more bytes arrive; accept a found compaction.
      const compaction = parsed.findLast(entry => entry?.type === 'compaction')
      if (compaction?.summary) { entries = parsed; break }
    }
    if (!entries) {
      const rest = carry ? [{ line: carry }] : []
      const tail = (await fs.readFile(sessionFile, 'utf8')).split('\n').filter(Boolean)
      entries = tail.map(line => { try { return JSON.parse(line) } catch { return null } }).filter(Boolean)
      void rest
    }
    const compaction = entries.findLast(entry => entry?.type === 'compaction')
    if (!compaction?.summary) throw new Error('SparkACEHarness 未保存上下文压缩摘要')
    const start = entries.findIndex(entry => entry.id === compaction.firstKeptEntryId)
    const kept = start < 0 ? [] : entries.slice(start, entries.indexOf(compaction))
    const isUser = entry => entry?.type === 'message' && entry.message?.role === 'user'
    return { summary: compaction.summary, retainUserTurns: Math.max(1, kept.filter(isUser).length + (start >= 0 && isUser(entries[start]) ? 0 : 1)) }
  } finally { await handle.close() }
}
