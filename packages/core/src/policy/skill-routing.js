// Edge skills are routed from each user message and the files at hand, so their guides and
// operation tools are present from the first model request of that run. Tools change only at a
// user-message boundary, never during a run: changing the tool list mid-run breaks the prompt
// cache and leaves earlier calls pointing at tools the model no longer sees (Manus); a 4B model
// that searched for tools and found none gave up (Bees); Mingbird routes by task category before
// the first request. skills_load stays for anything not routed.
//
// Matching is declared by each skill, not written here: SKILL.md metadata lists the file types it
// reads (sparkaceharness-route-inputs), the deliverable types it writes (sparkaceharness-route-outputs) and ordinary
// office vocabulary (sparkaceharness-route-words and sparkaceharness-route-english-words).
// File signals are exact and weigh most; words only break ties and catch tasks with no
// telling file. A miss costs one skills_load, and there are few edge skills, so routing leans to
// recall.
import { hasWorkspaceIntent } from './task-coach.js'

export const MAX_ROUTED_SKILLS = 5
const OUTPUT_WEIGHT = 20, INPUT_WEIGHT = 10, MAX_WORD_SCORE = 9
const FILE_NAME = /[\w一-鿿./-]+\.(?:xlsx|xlsm|docx|pptx|pdf|md|csv|tsv|txt|json|jpg|jpeg|png|webp|gif|bmp|heic|tif|tiff)\b/gi
const extension = name => (name.match(/\.[a-z0-9]+$/i)?.[0] || '').toLowerCase()
const occurrences = (text, word) => { let count = 0, at = text.indexOf(word); while (at >= 0) { count++; at = text.indexOf(word, at + word.length) } return count }

/**
 * Skill names for a message, strongest evidence first: a requested deliverable (a file name in the
 * message or its attachments that is not an input file), then matching input files, then wording.
 * Words count only in the user's own `text`: attached documents (`context`) carry boilerplate and
 * subject matter ("删除核对台账" in a policy question) that would route skills nobody asked for.
 * profiles: [{ name, route: { inputs, outputs, words, englishWords } }] as declared in SKILL.md.
 */
export function routeEdgeSkills({ text = '', context = '', files = [], workspaceFiles = [], profiles = [] }) {
  const explicit = new Set(files.map(file => file.split('/').pop()))
  const ambient = new Set(workspaceFiles.map(file => file.split('/').pop()))
  const allKnown = new Set([...explicit, ...ambient])
  const outputs = [...new Set(`${text}\n${context}`.match(FILE_NAME) || [])].filter(name => !allKnown.has(name.split('/').pop())).map(extension)
  const explicitTypes = new Set(files.map(extension))
  const ambientTypes = new Set(workspaceFiles.map(extension))
  const lower = text.toLowerCase()
  // Whole-word English matches count beside Chinese text too: a mixed prompt such as
  // "整理这个 spreadsheet 的 totals" still matches the English route vocabulary.
  const english = lower.match(/[a-z0-9]+/g) ?? []
  const englishCounts = new Map()
  for (const word of english) englishCounts.set(word, (englishCounts.get(word) ?? 0) + 1)
  const scored = profiles.map(({ name, route = {} }, order) => {
    const output = (route.outputs || []).some(type => outputs.includes(type)) ? OUTPUT_WEIGHT : 0
    const explicitInput = (route.inputs || []).some(type => explicitTypes.has(type)) ? INPUT_WEIGHT : 0
    const ambientInput = (route.inputs || []).some(type => ambientTypes.has(type)) ? INPUT_WEIGHT : 0
    const legacyWords = (route.words || []).reduce((sum, word) => sum + occurrences(lower, word), 0)
    const englishWords = (route.englishWords || []).reduce((sum, word) => sum + (englishCounts.get(word) ?? 0), 0)
    const words = Math.min(MAX_WORD_SCORE, legacyWords + englishWords)
    return { name, output, explicitInput, ambientInput, words, order }
  })
  // Ambient files sitting in a long-lived workspace only contribute when the message carries
  // attachments, skill vocabulary, deliverable names, or workspace/file intent (never on "你好").
  const useAmbient = explicit.size > 0 || hasWorkspaceIntent(text) || scored.some(item => item.output > 0 || item.words > 0)
  const ranked = scored.map(item => ({
    name: item.name,
    score: item.output + (item.explicitInput || (useAmbient ? item.ambientInput : 0)) + item.words,
    order: item.order,
  })).filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score || a.order - b.order)
  // Creating or analysing a table and editing an existing workbook template are different jobs:
  // when a new .xlsx deliverable is requested, edge-workbook only joins if the text asks to edit cells.
  const names = ranked.map(item => item.name)
  const newWorkbook = outputs.includes('.xlsx')
  const editsCells = /(?:单元格|公式|修改|编辑|填写|\b(?:cell|cells|formula|formulas|edit|modify)\b)/i.test(text)
  const filtered = newWorkbook && !editsCells && names.includes('edge-tables') && names.includes('edge-workbook')
    ? ranked.filter(item => item.name !== 'edge-workbook') : ranked
  return filtered.slice(0, MAX_ROUTED_SKILLS).map(item => item.name)
}

export const ACTIVE_SKILLS_HEADER = '<ActiveSkills>\nThese skills are active for this turn. Call their tools directly. Use skills_load for other skills as needed.'

export function routedSkillGuide({ id, markdown }) {
  return `<skill id="${id}">\n${markdown.replace(/^---[\s\S]*?---\s*/, '').trim()}\n</skill>`
}

/** The guides of skills enabled for this message, as one context block. */
export function routedSkillsContext(guides) {
  if (!guides.length) return ''
  return `${ACTIVE_SKILLS_HEADER}\n${guides.map(routedSkillGuide).join('\n')}\n</ActiveSkills>`
}

const SKIP = new Set(['node_modules', '__pycache__'])
/** File names in a task's workspace (depth 3, at most 500 entries), the input side of routing. */
export async function workspaceFileNames(root, { depth = 3, limit = 500 } = {}) {
  const { readdir } = await import('node:fs/promises')
  const names = []
  let seen = 0
  const walk = async (directory, level) => {
    let entries
    try { entries = await readdir(directory, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (++seen > limit || entry.name.startsWith('.')) continue
      if (entry.isDirectory()) { if (level < depth && !SKIP.has(entry.name)) await walk(`${directory}/${entry.name}`, level + 1) }
      else if (entry.isFile()) names.push(entry.name)
    }
  }
  if (root) await walk(root, 1)
  return names
}
