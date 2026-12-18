import fs from 'node:fs/promises'
import path from 'node:path'
import { stringify } from 'yaml'
import { loadSkills, skillMetadata } from './catalog.js'

// Agent Skills specification (https://agentskills.io/specification): lowercase letters, digits and
// single hyphens, at most 64 characters; descriptions at most 1024.
const SKILL_NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/
const checkName = name => { if (typeof name !== 'string' || name.length > 64 || !SKILL_NAME.test(name)) throw new Error('技能名只能用小写字母、数字和单个连字符，最长 64 个字符，例如 weekly-report') }
const exists = target => fs.stat(target).then(() => true, error => { if (error.code === 'ENOENT') return false; throw error })

/**
 * The user's own skills: Agent Skills directories under `directory`, loaded into the same catalog as
 * the built-in skills (routing, skills_load, skills_read_resource, structured operations).
 */
export class SkillLibrary {
  constructor({ directory, reserved }) {
    Object.assign(this, { directory, reserved })
  }
  list() { return loadSkills(this.directory, 'user') }
  async #claim(name) {
    checkName(name)
    if ((await this.reserved()).includes(name)) throw new Error(`${name} 是内置技能的名字，请换一个`)
    const target = path.join(this.directory, name)
    if (await exists(target)) throw new Error(`已有名为 ${name} 的技能，请先删除再安装`)
    await fs.mkdir(this.directory, { recursive: true })
    return target
  }
  /** Copies a skill directory (one containing SKILL.md) into the library under the skill's own name. */
  async install(source) {
    const markdown = await fs.readFile(path.join(source, 'SKILL.md'), 'utf8').catch(error => { if (error.code === 'ENOENT') throw new Error('这个文件夹里没有 SKILL.md'); throw error })
    const { name } = skillMetadata(markdown)
    const target = await this.#claim(name)
    await fs.cp(source, target, { recursive: true, errorOnExist: true, force: false, filter: file => path.basename(file) !== '.git' })
    return name
  }
  /** Writes a new instruction-only skill: SKILL.md with the given frontmatter and body. */
  async create({ name, description, instructions }) {
    if (typeof description !== 'string' || !description.trim() || description.length > 1024) throw new Error('请填写技能说明（何时使用、做什么），最多 1024 个字符')
    if (typeof instructions !== 'string' || !instructions.trim()) throw new Error('请填写技能正文')
    const target = await this.#claim(name)
    await fs.mkdir(target)
    await fs.writeFile(path.join(target, 'SKILL.md'), `---\n${stringify({ name, description: description.trim() }).trim()}\n---\n\n${instructions.trim()}\n`)
    return name
  }
  async remove(name) {
    checkName(name)
    const target = path.join(this.directory, name)
    if (!await exists(path.join(target, 'SKILL.md'))) throw new Error('没有这个用户技能：' + name)
    await fs.rm(target, { recursive: true })
  }
}
