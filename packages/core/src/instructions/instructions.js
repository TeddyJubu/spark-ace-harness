import fs from 'node:fs/promises'

const LIMIT = 20_000

/**
 * The user's standing instructions for every conversation, kept as one AGENTS.md. Each run hands the
 * text to the kernel as an agent-level context file; AGENTS.md / CLAUDE.md in the workspace and its
 * parent folders load next to it through the kernel's own context-file discovery.
 */
export class Instructions {
  constructor({ file }) { this.file = file }
  async get() {
    try { return await fs.readFile(this.file, 'utf8') } catch (error) { if (error.code === 'ENOENT') return ''; throw error }
  }
  async save(text) {
    if (typeof text !== 'string') throw new Error('指令必须是文本')
    if (text.length > LIMIT) throw new Error(`指令最多 ${LIMIT} 个字符`)
    if (!text.trim()) await fs.rm(this.file, { force: true })
    else await fs.writeFile(this.file, text.trimEnd() + '\n')
    return this.get()
  }
}
