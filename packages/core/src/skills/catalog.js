import fs from 'node:fs/promises'
import path from 'node:path'
import { parseDocument } from 'yaml'
import { skillTools } from './skill-tools.js'

// Routing declarations stay strings, as the Agent Skills spec requires metadata values to be:
// sparkaceharness-route-inputs / -outputs are file extensions, -words is office vocabulary, each
// space-separated. Skills that declare none are never routed, only loaded with skills_load.
const routeList = value => typeof value === 'string' ? value.split(/\s+/).map(item => item.trim().toLowerCase()).filter(Boolean).slice(0, 60) : []

/** Name, description, routing and executor of one SKILL.md (Agent Skills frontmatter). */
export function skillMetadata(markdown) {
  const match = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/.exec(markdown)
  if (!match) throw new Error('SKILL.md 缺少 YAML 元数据')
  const document = parseDocument(match[1], { uniqueKeys: true })
  if (document.errors.length) throw new Error('SKILL.md YAML 元数据无效：' + document.errors[0].message)
  const value = document.toJS()
  if (typeof value?.name !== 'string' || typeof value.description !== 'string') throw new Error('SKILL.md 缺少 name 或 description')
  const metadata = value.metadata || {}
  const englishWords = routeList(metadata['sparkaceharness-route-english-words'])
  return {
    name: value.name.trim(), displayName: value.display_name || value.name, description: value.description.trim(), version: String(value.version ?? '0.0.0'),
    executor: metadata['sparkaceharness-executor'] ?? null,
    route: { inputs: routeList(metadata['sparkaceharness-route-inputs']), outputs: routeList(metadata['sparkaceharness-route-outputs']),
      words: routeList(metadata['sparkaceharness-route-words']), ...(englishWords.length && { englishWords }) },
  }
}

/**
 * Every skill directory under `root` (one SKILL.md each, directory named after the skill), with its
 * operation contract and `source` ('builtin' | 'user'). A missing root holds no skills.
 */
export async function loadSkills(root, source) {
  let entries
  try { entries = await fs.readdir(root, { withFileTypes: true }) } catch (error) { if (error.code === 'ENOENT') return []; throw error }
  entries = entries.filter(entry => entry.isDirectory() && !entry.name.startsWith('.')).sort((a, b) => a.name.localeCompare(b.name))
  return Promise.all(entries.map(async entry => {
    const directory = path.join(root, entry.name)
    const markdown = await fs.readFile(path.join(directory, 'SKILL.md'), 'utf8')
    const metadata = skillMetadata(markdown)
    if (metadata.name !== entry.name) throw new Error(`技能目录名 ${entry.name} 与 SKILL.md name ${metadata.name} 不一致`)
    const contract = metadata.executor ? JSON.parse(await fs.readFile(path.join(directory, metadata.executor), 'utf8')) : null
    if (contract && contract.version !== 1) throw new Error(`技能 ${entry.name} 的执行契约版本无效`)
    return { id: metadata.name, ...metadata, markdown, directory, contract, source }
  }))
}

/** What a run sees of `skills`: the skills themselves, their operation tools and the catalog prompt. */
export function skillCatalog(skills) {
  const seen = new Set()
  for (const skill of skills) { if (seen.has(skill.id)) throw new Error(`技能 ${skill.id} 重名：内置技能和用户技能不能同名`); seen.add(skill.id) }
  const tools = skillTools(skills.filter(skill => skill.contract).map(skill => ({ id: skill.id, operations: skill.contract.operations })))
  return { skills, tools, prompt: skillCatalogPrompt(skills) }
}

/** The catalog of every skill under `root`. */
export async function loadSkillCatalog(root, source = 'builtin') {
  return skillCatalog(await loadSkills(root, source))
}

export function structuredSkillGuide(skill) {
  const markdown = skill.source === 'builtin'
    ? skill.markdown.replace(/^---\r?\n[\s\S]*?\r?\n---/, front =>
      front.replace(/^[ \t]+sparkaceharness-route-(?:inputs|outputs|words|english-words):[^\r\n]*\r?\n/gm, ''))
    : skill.markdown
  const operations = Object.fromEntries(Object.entries(skill.contract.operations)
    .map(([name, operation]) => [name, { tool: `skills_${operation.tool}`, description: operation.description }]))
  return {
    id: skill.id, markdown, operations,
    guidance: 'Call the tools in operations directly using their schemas and workspace-relative paths. Use skills_read_resource({id,path}) for references. Publish final files with artifact. To revise generated content, correct the arguments and rerun the same tool.',
  }
}

export function skillCatalogPrompt(skills) {
  if (!skills.length) return ''
  return `<Skills>\nChoose skills for the task and load them with skills_load({id}). Structured skills return tool names in operations. Call those tools directly with their business arguments, without an id, operation, or parameters wrapper. Use skills_read_resource({id,path}) for references. Loading does not grant extra permissions. Verify your results.\n${JSON.stringify(skills.map(({ id, displayName, description }) => ({ id, name: displayName, description })))}\n</Skills>`
}
