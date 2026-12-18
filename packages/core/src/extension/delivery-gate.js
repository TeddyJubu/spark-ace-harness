import path from 'node:path'
import fs from 'node:fs'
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
const LEFTOVER_SCRIPT = /\.(?:py|sh|mjs|cjs|js|ps1|bat|rb)$/i
// "正文不超过 330 字" / "within 400 words"? Only Chinese character caps are parsed deterministically.
const CHAR_LIMIT = /(?:不(?:得)?超(?:过)?|不(?:得)?多(?:于)?|限|最多|至多|within|max(?:imum)?|under|no more than|at most)\s*(\d{2,5})\s*(?:个)?字|(\d{2,5})\s*(?:个)?字(?:以内|以下|之内)/i
const characterCount = text => (text.match(/\S/gu) || []).length
const FILE_RENAME_INTENT = /(?:重命名|改名|更名|整理[^，。；\n]{0,16}名称|\brename\b)/i
const DEFER_FILE_ACTION = /(?:先不要|不要删除|等我确认|待确认|仅预览|preview\s+only|do\s+not\s+delete|wait\s+for\s+confirmation)/i

const resultText = content => typeof content === 'string'
  ? content
  : Array.isArray(content) ? content.map(block => block?.text || '').join('\n') : ''

// Workspace files created since the run started (helper scripts etc.).
function nowWorkspaceFiles(root, since) {
  const found = []
  const walk = (directory, depth) => {
    let entries
    try { entries = fs.readdirSync(directory, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name === 'node_modules') continue
      const full = path.join(directory, entry.name)
      if (entry.isDirectory()) { if (depth < 4) walk(full, depth + 1); continue }
      if (!entry.isFile()) continue
      try { if (fs.statSync(full).mtimeMs >= since) found.push(path.relative(root, full).split(path.sep).join('/')) } catch { /* removed meanwhile */ }
    }
  }
  walk(root, 0)
  return found
}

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
    const limitMatch = CHAR_LIMIT.exec(userPrompt)
    const charLimit = limitMatch ? Number(limitMatch[1] || limitMatch[2]) : null
    for (const file of published) {
      let problem = deliverableProblem(file) || spreadsheetArithmeticProblem(file) || ungroundedDateProblem(file, sourceEvidence)
      if (!problem && charLimit && /\.(?:docx|md|txt)$/i.test(file)) {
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
      // Helper scripts left in the workspace are clutter the user did not ask for.
      const scripts = [...nowWorkspaceFiles(cwd(), since)].filter(file => LEFTOVER_SCRIPT.test(file) && !published.has(path.resolve(cwd(), file)))
      if (scripts.length) findings.push(`Leftover helper script(s): ${scripts.slice(0, 6).join(', ')}. Remove them from the workspace before finishing.`)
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
