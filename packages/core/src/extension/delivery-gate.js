import path from 'node:path'
import { characterCount, deliverableProblem, deliverableText, extractDates, recentDeliverables, scopedWholeFileCharacterLimits, spreadsheetArithmeticProblem, ungroundedDateProblem } from '../policy/delivery-check.js'
import { workspaceFiles } from '../policy/task-coach.js'

// Before the run settles, the files on disk are checked instead of the
// model's account of them: generated deliverables that were never published, and published files
// that do not open, are empty, or hold a sheet with only a header. A failed check adds one message
// that names the file and the next action and asks the kernel for one more request. Each finding is
// reported once, and at most two such requests follow one user input; then the run settles.
export const DELIVERY_GATE_TYPE = 'sparkaceharness-delivery-check'
const MAX_CORRECTIONS = 2
const ARTIFACT_TOOL = 'artifact'
const SOURCE_TOOLS = new Set([
  'read',
  'skills_op_edge_evidence_read',
  'skills_op_edge_tables_inspect',
  'skills_op_edge_tables_calculate',
  'skills_op_edge_workbook_view',
  'skills_op_edge_workbook_query',
])
const NON_SOURCE_SKILL_TOOLS = new Set([
  'skills_op_edge_tables_excel',
  'skills_op_edge_word_markdown',
  'skills_op_edge_workbook_edit',
  'skills_op_edge_files_plan',
  'skills_op_edge_files_apply',
])
const OUTPUT_PATH = /(?:^|[/\\])output[/\\]/i
const SOURCE_ARG_KEY = /^(?:path|file|input|directory|root|.+_(?:dir|path|file))$/i
const OUTPUT_ARG_KEY = /^(?:output(?:_.*)?|destination|dest_path|target_path)$/i

function customSkillPaths(args) {
  if (!args || typeof args !== 'object') return { sourceTargets: [], outputTargets: [] }
  const sourceTargets = [], outputTargets = []
  for (const [key, value] of Object.entries(args)) {
    if (typeof value !== 'string' || !value) continue
    if (OUTPUT_ARG_KEY.test(key)) outputTargets.push(value)
    else if (SOURCE_ARG_KEY.test(key)) sourceTargets.push(value)
  }
  return { sourceTargets, outputTargets }
}
const FILE_RENAME_INTENT = /(?:重命名|改名|更名|整理[^，。；\n]{0,16}名称|\brename\b)/i
const DEFER_FILE_ACTION = /(?:先不要|不要删除|等我确认|待确认|仅预览|preview\s+only|do\s+not\s+delete|wait\s+for\s+confirmation)/i

const resultText = content => typeof content === 'string'
  ? content
  : Array.isArray(content) ? content.map(block => block?.text || '').join('\n') : ''

export function registerDeliveryGate(kernel, { cwd = () => process.cwd() } = {}) {
  let since = Date.now(), corrections = 0, userPrompt = '', startFiles = null
  const pendingPaths = new Map(), pendingSources = new Map(), published = new Set(), reported = new Set()
  const sourceEvidence = { full: new Set(), years: new Set(), monthDays: new Set() }
  const collectDates = text => {
    const found = extractDates(text)
    for (const d of found.full) sourceEvidence.full.add(d)
    for (const y of found.years) sourceEvidence.years.add(y)
    for (const md of found.monthDays) sourceEvidence.monthDays.add(md)
  }
  kernel.on('input', event => {
    if (event.source === 'extension') return
    since = Date.now(); corrections = 0; published.clear(); reported.clear()
    sourceEvidence.full.clear(); sourceEvidence.years.clear(); sourceEvidence.monthDays.clear()
    userPrompt = event.text || event.prompt || ''
    startFiles = workspaceFiles(cwd())
    collectDates(userPrompt)
  })
  kernel.on('tool_execution_start', event => {
    if (event.toolName === ARTIFACT_TOOL && Array.isArray(event.args?.paths)) pendingPaths.set(event.toolCallId, event.args.paths)
    if (SOURCE_TOOLS.has(event.toolName)) {
      const target = String(event.args?.path || event.args?.file || '')
      if (!OUTPUT_PATH.test(target)) pendingSources.set(event.toolCallId, { custom: false })
    } else if (typeof event.toolName === 'string' && event.toolName.startsWith('skills_op_') && !NON_SOURCE_SKILL_TOOLS.has(event.toolName)) {
      const { sourceTargets, outputTargets } = customSkillPaths(event.args)
      const outputOnly = !sourceTargets.length && outputTargets.some(target => OUTPUT_PATH.test(target))
      if (!outputOnly && !sourceTargets.some(target => OUTPUT_PATH.test(target))) pendingSources.set(event.toolCallId, { custom: true })
    }
  })
  kernel.on('tool_execution_end', event => {
    const paths = pendingPaths.get(event.toolCallId)
    pendingPaths.delete(event.toolCallId)
    if (paths && !event.isError) for (const file of paths) published.add(path.resolve(cwd(), file))
    const pending = pendingSources.get(event.toolCallId)
    if (pending) {
      pendingSources.delete(event.toolCallId)
      if (!event.isError) {
        const text = resultText(event.result?.content)
        let isWriterArtifactResult = false
        if (pending.custom) {
          try {
            const parsed = JSON.parse(text)
            if (parsed && typeof parsed === 'object' && Array.isArray(parsed.artifacts) && parsed.artifacts.length > 0) {
              isWriterArtifactResult = true
            }
          } catch { /* Non-JSON tool output is treated as source text. */ }
        }
        if (!isWriterArtifactResult) collectDates(text)
      }
    }
  })
  kernel.on('agent_before_settle', event => {
    if (event.outcome === 'aborted' || corrections >= MAX_CORRECTIONS) return
    const findings = []
    for (const file of published) {
      const problem = deliverableProblem(file) || spreadsheetArithmeticProblem(file) || ungroundedDateProblem(file, sourceEvidence)
      if (problem) findings.push(`${problem} Correct it, regenerate the file at the same path, and publish it with ${ARTIFACT_TOOL}.`)
    }
    // Enforce whole-file character limits only when explicitly scoped to a whole deliverable;
    // section-scoped limits are skipped while section extraction is unavailable.
    const textDeliverables = [...published].filter(file => /\.(?:docx|md|txt)$/i.test(file))
    for (const [file, limit] of scopedWholeFileCharacterLimits(userPrompt, textDeliverables)) {
      const count = characterCount(deliverableText(file))
      if (count > limit) findings.push(`${path.basename(file)} has ${count} non-whitespace characters, exceeding the whole-file limit of ${limit}. Trim it to at most ${limit} characters, regenerate the file at the same path, and publish it with ${ARTIFACT_TOOL}.`)
    }
    // If the user explicitly asked to rename files directly (not preview-only) and no existing
    // workspace file changed on disk, remind the model before settling.
    if (startFiles && startFiles.size && FILE_RENAME_INTENT.test(userPrompt) && !DEFER_FILE_ACTION.test(userPrompt)) {
      const nowFiles = workspaceFiles(cwd())
      const changed = [...startFiles.keys()].some(file => !nowFiles.has(file) || nowFiles.get(file) !== startFiles.get(file))
      if (!changed) findings.push('Existing workspace files have not been renamed or modified on disk yet. Apply the actual file renames (for example via edge-files or authorized commands) in addition to writing the mapping table.')
    }
    // Asking to publish is only useful when this run offers the publishing tool.
    if (!published.size && kernel.getActiveTools?.().includes(ARTIFACT_TOOL)) {
      const generated = recentDeliverables(cwd(), since).map(file => path.relative(cwd(), file).split(path.sep).join('/'))
      if (generated.length) findings.push(`Created but unpublished: ${generated.slice(0, 8).join(', ')}${generated.length > 8 ? ` (${generated.length} files total)` : ''}. Publish final deliverables with ${ARTIFACT_TOOL} in paths. Leave intermediate files unpublished.`)
    }
    const fresh = findings.filter(finding => !reported.has(finding))
    if (!fresh.length) return
    for (const finding of fresh) reported.add(finding)
    corrections++
    return {
      entries: [...event.entries, { type: 'custom_message', customType: DELIVERY_GATE_TYPE, content: `Delivery check:\n${fresh.map(item => `- ${item}`).join('\n')}`, display: false }],
      continue: true,
    }
  })
}
