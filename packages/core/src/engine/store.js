import fs from 'node:fs/promises'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { setTimeout as delay } from 'node:timers/promises'
import { emptyTranscript } from './transcript.js'

// JSON files under the data directory, each replaced atomically (write a sibling, then rename).
export async function writeJson(file, value) {
  await fs.mkdir(path.dirname(file), { recursive: true, mode: 0o700 })
  const temporary = `${file}.${randomUUID()}.tmp`
  await fs.writeFile(temporary, JSON.stringify(value), { mode: 0o600 })
  try {
    for (let attempt = 0; ; attempt++) {
      try { await fs.rename(temporary, file); break }
      catch (error) {
        // A concurrent read or scanner can briefly hold the destination open on Windows.
        if (process.platform !== 'win32' || !['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || attempt >= 4) throw error
        await delay(15 * (attempt + 1))
      }
    }
  } catch (error) { await fs.rm(temporary, { force: true }); throw error }
}
export async function readJson(file, fallback) {
  try { return JSON.parse(await fs.readFile(file, 'utf8')) } catch (error) { if (error.code === 'ENOENT') return fallback; throw error }
}

/**
 * Conversations: `conversations/<id>/conversation.json` holds the title, workspace and transcript;
 * the same directory is the kernel agent directory, with its native session under `sessions/`.
 */
export class ConversationStore {
  constructor(root) {
    this.root = path.join(root, 'conversations')
    this.pendingWrites = new Map()
  }
  directory(id) {
    if (!/^[a-f0-9-]{36}$/.test(id)) throw new Error('对话标识无效')
    return path.join(this.root, id)
  }
  file(id) { return path.join(this.directory(id), 'conversation.json') }
  async list() {
    const entries = await fs.readdir(this.root, { withFileTypes: true }).catch(error => { if (error.code === 'ENOENT') return []; throw error })
    const items = await Promise.all(entries.filter(entry => entry.isDirectory()).map(async entry => {
      const { id, title, workspace, createdAt, updatedAt } = await readJson(this.file(entry.name), null) ?? {}
      return id ? { id, title, workspace, createdAt, updatedAt } : null
    }))
    return items.filter(Boolean).sort((a, b) => b.updatedAt - a.updatedAt)
  }
  async create({ workspace, title = '新对话' }) {
    const now = Date.now(), conversation = { id: randomUUID(), title, workspace, createdAt: now, updatedAt: now, ...emptyTranscript() }
    await writeJson(this.file(conversation.id), conversation)
    return conversation
  }
  async get(id) {
    const conversation = await readJson(this.file(id), null)
    if (!conversation) throw new Error('对话不存在：' + id)
    return conversation
  }
  async save(conversation) {
    const id = conversation.id
    const file = this.file(id)
    const pending = this.pendingWrites.get(id) ?? Promise.resolve()
    const save = pending.catch(() => {}).then(() => writeJson(file, { ...conversation, updatedAt: Date.now() }))
    this.pendingWrites.set(id, save)
    try { await save } finally {
      if (this.pendingWrites.get(id) === save) this.pendingWrites.delete(id)
    }
  }
  /** Sets the title without counting as activity: the list keeps its order. */
  async rename(id, title) {
    const conversation = await this.get(id)
    await writeJson(this.file(id), { ...conversation, title })
  }
  async remove(id) { await fs.rm(this.directory(id), { recursive: true, force: true }) }
}
