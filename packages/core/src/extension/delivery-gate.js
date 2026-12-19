import path from 'node:path'
import { deliverableProblem, deliverableText, extractDates, recentDeliverables, spreadsheetArithmeticProblem, ungroundedDateProblem } from '../policy/delivery-check.js'
import { workspaceFiles } from '../policy/task-coach.js'

// Before the run settles, the files on disk are checked instead of the
// model's account of them: generated deliverables that were never published, and published files
// that do not open, are empty, or hold a sheet with only a header. A failed check adds one message
// that names the file and the next action and asks the kernel for one more request. Each finding is
// reported once, and at most two such requests follow one user input; then the run settles.
export const DELIVERY_GATE_TYPE = 'sparkaceharness-delivery-check'
const MAX_CORRECTIONS = 2
const ARTIFACT_TOOL = 'artifact'
const SOURCE_TOOLS = new Set(['read', 'skills_op_edge_evidence_read', 'skills_op_edge_tables_inspect', 'skills_op_edge_tables_calculate', 'skills_op_edge_workbook_query', 'skills_op_edge_workbook_view', 'skills_op_edge_files_scan', 'bash'])
const OUTPUT_PATH = /(?:^|[/\\])output[/\\]/i
// "正文不超过 330 字" / "within 400 words"? Only Chinese character caps are parsed deterministically.
const CHAR_LIMIT = /(?:不(?:得)?超(?:过)?|不(?:得)?多(?:于)?|限|最多|至多|within|max(?:imum)?|under|no more than|at most)\s*(\d{2,5})\s*(?:个)?字|(\d{2,5})\s*(?:个)?字(?:以内|以下|之内)/i
const characterCount = text => (text.match(/\S/gu) || []).length
const DELIVERABLE_NAME = /[\w\u4e00-\u9fff.-]+\.(?:docx|md|txt)(?![a-z0-9])/gi
// A character cap is enforced only on the deliverable/section it names, never on every text file.
const LIMIT_TARGETS = [
  { prompt: /摘要|概要|summary|abstract/i, file: /摘要|概要|summary|abstract/i },
  { prompt: /报告|report/i, file: /报告|report/i },
  { prompt: /说明|memo|note/i, file: /说明|memo|note/i },
  { prompt: /提纲|outline/i, file: /提纲|outline/i },
  { prompt: /总结|conclusion/i, file: /总结|summary|conclusion/i },
]
const PLACEHOLDER_REQUEST = /(?:不要|不得|不能|避免|清除|删除|补全|填写|填上|替换|remove|fill|replace|no\s+)[^。；;\n]{0,20}(?:TODO|TBD|待补充|占位符|placeholder|（空）|\(空\))|(?:TODO|TBD|待补充|占位符|placeholder|（空）|\(空\))[^。；;\n]{0,12}(?:不要|不得|不能|避免|清除|删除|补全|填写|填上|替换|remove|fill|replace)/i
const placeholdersRequested = prompt => PLACEHOLDER_REQUEST.test(prompt)

function scopedCharacterLimits(prompt, files) {
  const limits = new Map()
  const byName = new Map(files.map(file => [path.basename(file).toLowerCase(), file]))
  for (const clause of prompt.split(/[。！？!?；;\n，,]+/)) {
    const match = CHAR_LIMIT.exec(clause)
    if (!match) continue
    const limit = Number(match[1] || match[2])
    const explicit = new Set([...clause.matchAll(DELIVERABLE_NAME)].map(m => byName.get(m[0].toLowerCase())).filter(Boolean))
    const targets = new Set(explicit)
    if (!targets.size) {
      const keywordTypes = LIMIT_TARGETS.filter(type => type.prompt.test(clause))
      if (keywordTypes.length) {
        for (const file of files) if (keywordTypes.some(type => type.file.test(path.basename(file)))) targets.add(file)
      } else if (files.length === 1) targets.add(files[0])
    }
    for (const file of targets) if (!limits.has(file) || limit < limits.get(file)) limits.set(file, limit)
  }
  return limits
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
      const target = String(event.args?.path || event.args?.file || event.args?.command || '')
      if (!OUTPUT_PATH.test(target)) pendingSources.set(event.toolCallId, target)
    }
  })
  kernel.on('tool_execution_end', event => {
    const paths = pendingPaths.get(event.toolCallId)
    pendingPaths.delete(event.toolCallId)
    if (paths && !event.isError) for (const file of paths) published.add(path.resolve(cwd(), file))
    if (pendingSources.has(event.toolCallId)) {
      pendingSources.delete(event.toolCallId)
      if (!event.isError) collectDates(resultText(event.result?.content))
    }
  })
  kernel.on('agent_before_settle', event => {
    if (event.outcome === 'aborted' || corrections >= MAX_CORRECTIONS) return
    const findings = []
    const textFiles = [...published].filter(file => /\.(?:docx|md|txt)$/i.test(file))
    const charLimits = scopedCharacterLimits(userPrompt, textFiles)
    const checkPlaceholders = placeholdersRequested(userPrompt)
    for (const file of published) {
      let problem = deliverableProblem(file, { placeholders: checkPlaceholders }) || spreadsheetArithmeticProblem(file) || ungroundedDateProblem(file, sourceEvidence)
      const charLimit = charLimits.get(file)
      if (!problem && charLimit) {
        const chars = characterCount(deliverableText(file))
        if (chars > charLimit) problem = `${path.basename(file)} has ${chars} characters, over the ${charLimit}-character limit stated in the request. Tighten the text and regenerate it.`
      }
      if (problem) findings.push(`${problem} Correct it, regenerate the file at the same path, and publish it with ${ARTIFACT_TOOL}.`)
    }
    // If the user explicitly asked to rename files directly (not preview-only), check the disk:
    // either nothing changed, or renamed files left their original directory (PC-02 r2/r3).
    if (startFiles && startFiles.size && FILE_RENAME_INTENT.test(userPrompt) && !DEFER_FILE_ACTION.test(userPrompt)) {
      const nowFiles = workspaceFiles(cwd())
      const removed = [...startFiles.keys()].filter(file => !nowFiles.has(file))
      const added = [...nowFiles.keys()].filter(file => !startFiles.has(file))
      const changed = removed.length > 0 || [...startFiles.keys()].some(file => nowFiles.has(file) && nowFiles.get(file) !== startFiles.get(file))
      if (!changed) findings.push('Existing workspace files have not been renamed or modified on disk yet. Apply the actual file renames (for example via edge-files or authorized commands) in addition to writing the mapping table.')
      else if (added.length && !/(?:移动|移到|move\s+to|into)/i.test(userPrompt)) {
        const addedDirs = new Set(added.map(file => path.posix.dirname(file)))
        const vacated = [...new Set(removed.map(file => path.posix.dirname(file)))].filter(dir => !addedDirs.has(dir))
        if (vacated.length) findings.push(`Renamed file(s) moved out of their original directory (${vacated.slice(0, 3).join(', ')}). Renaming must keep each file in its parent folder unless the user asked to move it.`)
      }
    }
    // Asking to publish is only useful when this run offers the publishing tool.
    if (kernel.getActiveTools?.().includes(ARTIFACT_TOOL)) {
      const recent = recentDeliverables(cwd(), since)
      const generated = recent.filter(file => !published.has(path.resolve(file)) && (OUTPUT_PATH.test(file) || !published.size))
        .map(file => path.relative(cwd(), file).split(path.sep).join('/'))
      if (generated.length) findings.push(`Created but unpublished: ${generated.slice(0, 8).join(', ')}${generated.length > 8 ? ` (${generated.length} files total)` : ''}. Publish final deliverables with ${ARTIFACT_TOOL} in paths. Leave intermediate files unpublished.`)
      // User scripts edited in place are not clutter; harness scratch files live under
      // .sparkaceharness/ and are never reported as deliverables to remove.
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
