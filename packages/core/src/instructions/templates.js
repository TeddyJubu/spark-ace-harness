import fs from 'node:fs/promises'
import path from 'node:path'
import { parseDocument, stringify } from 'yaml'

// The file name is the command: `/weekly-report` runs weekly-report.md (the kernel's prompt templates).
const TEMPLATE_NAME = /^[a-z0-9][a-z0-9_-]{0,63}$/

function parseTemplate(name, markdown) {
  const match = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/.exec(markdown)
  const front = match ? parseDocument(match[1]).toJS() ?? {} : {}
  const body = match ? markdown.slice(match[0].length) : markdown
  const description = typeof front.description === 'string' ? front.description : body.split('\n').find(line => line.trim())?.trim() ?? ''
  return { name, description, argumentHint: typeof front['argument-hint'] === 'string' ? front['argument-hint'] : '', body: body.trim() }
}

/**
 * Prompt templates: Markdown files in `directory` that the kernel expands when a message starts with
 * `/name`, with $1, $@ and ${1:-default} argument substitution.
 */
export class PromptTemplates {
  constructor({ directory }) { this.directory = directory }
  async list() {
    let names
    try { names = (await fs.readdir(this.directory)).filter(file => file.endsWith('.md')).sort() } catch (error) { if (error.code === 'ENOENT') return []; throw error }
    return Promise.all(names.map(async file => parseTemplate(file.slice(0, -3), await fs.readFile(path.join(this.directory, file), 'utf8'))))
  }
  async save({ name, description = '', argumentHint = '', body }, previous = name) {
    if (!TEMPLATE_NAME.test(name ?? '')) throw new Error('命令名只能用小写字母、数字、- 和 _，例如 weekly-report')
    if (typeof body !== 'string' || !body.trim()) throw new Error('请填写模板内容')
    const target = path.join(this.directory, `${name}.md`)
    if (previous !== name && await fs.stat(target).then(() => true, () => false)) throw new Error(`已有 /${name} 模板`)
    const front = { ...(description.trim() ? { description: description.trim() } : {}), ...(argumentHint.trim() ? { 'argument-hint': argumentHint.trim() } : {}) }
    await fs.mkdir(this.directory, { recursive: true })
    await fs.writeFile(target, `${Object.keys(front).length ? `---\n${stringify(front).trim()}\n---\n` : ''}${body.trim()}\n`)
    if (previous !== name) await fs.rm(path.join(this.directory, `${previous}.md`), { force: true })
    return this.list()
  }
  async remove(name) {
    if (!TEMPLATE_NAME.test(name ?? '')) throw new Error('命令名无效')
    await fs.rm(path.join(this.directory, `${name}.md`))
    return this.list()
  }
  /** The template directory for a run, or null when there is no template. */
  async forRun() { return (await this.list()).length ? this.directory : null }
}
