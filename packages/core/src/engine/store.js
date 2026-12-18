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

const metadata = ({ id, title, workspace, createdAt, updatedAt }) => ({ id, title, workspace, createdAt, updatedAt })
const byRecent = (a, b) => (b.updatedAt || 0) - (a.updatedAt || 0)

/**
 * Conversations: `conversations/<id>/conversation.json` holds the title, workspace and transcript;
 * the same directory is the kernel agent directory, with its native session under `sessions/`.
 * `conversations/index.json` holds lightweight metadata so listing never parses full transcripts,
 * and bursts of save() calls coalesce into the latest state instead of O(N²) writes.
 */
export class ConversationStore {
  constructor(root) {
    this.root = path.join(root, 'conversations')
    this.indexFile = path.join(this.root, 'index.json')
    this.pendingWrites = new Map()
    this.latest = new Map()
    this.written = new Map()
    this.indexWrite = Promise.resolve()
  }
  directory(id) {
    if (!/^[a-f0-9-]{36}$/.test(id)) throw new Error('对话标识无效')
    return path.join(this.root, id)
  }
  file(id) { return path.join(this.directory(id), 'conversation.json') }
  async #readIndex() {
    const index = await readJson(this.indexFile, null)
    if (Array.isArray(index)) return index
    // One-time rebuild for data directories written before the index existed.
    const entries = await fs.readdir(this.root, { withFileTypes: true }).catch(error => { if (error.code === 'ENOENT') return []; throw error })
    const items = await Promise.all(entries.filter(entry => entry.isDirectory()).map(async entry => {
      const value = await readJson(this.file(entry.name), null)
      return value?.id ? metadata(value) : null
    }))
    const built = items.filter(Boolean).sort(byRecent)
    await writeJson(this.indexFile, built).catch(() => {})
    return built
  }
  #updateIndex(change) {
    const run = this.indexWrite.catch(() => {}).then(async () => {
      const index = await this.#readIndex()
      const next = change(index).sort(byRecent)
      await writeJson(this.indexFile, next)
    })
    this.indexWrite = run.catch(() => {})
    return run
  }
  async list() {
    return (await this.#readIndex()).slice().sort(byRecent)
  }
  async create({ workspace, title = '新对话' }) {
    const now = Date.now(), conversation = { id: randomUUID(), title, workspace, createdAt: now, updatedAt: now, ...emptyTranscript() }
    await writeJson(this.file(conversation.id), conversation)
    await this.#updateIndex(index => [...index.filter(item => item.id !== conversation.id), metadata(conversation)])
    return conversation
  }
  async get(id) {
    const conversation = await readJson(this.file(id), null)
    if (!conversation) throw new Error('对话不存在：' + id)
    return conversation
  }
  async save(conversation) {
    const id = conversation.id
    this.latest.set(id, conversation)
    // A write is already draining: mark dirty by updating `latest` and let the loop write it once more.
    if (this.pendingWrites.has(id)) return this.pendingWrites.get(id)
    const loop = (async () => {
      while (this.latest.has(id)) {
        const value = this.latest.get(id)
        this.latest.delete(id)
        const content = JSON.stringify({ ...value, updatedAt: 0 })
        // Saving an unchanged transcript again (same content, new timestamp) needs no disk write.
        if (content === this.written.get(id)) continue
        const saved = { ...value, updatedAt: Date.now() }
        await writeJson(this.file(id), saved)
        this.written.set(id, content)
        await this.#updateIndex(index => [...index.filter(item => item.id !== id), metadata(saved)])
      }
    })()
    this.pendingWrites.set(id, loop)
    try { await loop } finally {
      if (this.pendingWrites.get(id) === loop) this.pendingWrites.delete(id)
    }
  }
  /** Sets the title without counting as activity: the list keeps its order. */
  async rename(id, title) {
    const conversation = await this.get(id)
    await writeJson(this.file(id), { ...conversation, title })
    await this.#updateIndex(index => index.map(item => item.id === id ? { ...item, title } : item))
  }
  async remove(id) {
    await this.pendingWrites.get(id)?.catch(() => {})
    await fs.rm(this.directory(id), { recursive: true, force: true })
    await this.#updateIndex(index => index.filter(item => item.id !== id))
  }
}
