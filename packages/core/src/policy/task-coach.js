// Edge task state: before every model request the harness recomputes where the task stands from
// the transcript and the files on disk and ends the context with a short card of facts: the goal,
// which deliverables exist and are published, which inputs have been read, and a recent error.
// Manus keeps goals in recent attention by rewriting them at the end of the context; a 1.7B model
// loses track of what is already on disk. The card states facts only and never prescribes the
// next call: in the 20261120 basic round the model followed a prescribed next step in 109 of 405
// requests and wrote its own route (notes first, a check before publishing, file operations the
// card did not know about) in the rest, so the prescription mostly argued with its plan.
// The card is request-local (never stored), so earlier context and its cache stay unchanged.
import fs from 'node:fs'
import path from 'node:path'
import { errorSignature, signatureText } from './error-loop.js'

const FILE_NAME = /[\w一-鿿.-]+(?:\/[\w一-鿿.-]+)*\.(?:xlsx|xlsm|csv|tsv|docx|pdf|txt|md|json|pptx)\b/gi
const LEGACY_ATTACHMENTS = '以下 JSON 是用户提供的附件内容'
// Long enough to keep every OfficeBench constraint (char caps, page limits, formatting rules) in view.
const GOAL_CHARS = 800
const RECENT_ERROR_CALLS = 2
const SHOWN = 6
const ELAPSED_SHOWN = 5
const WORKSPACE_INPUT_CAP = 12
const DIR_FOLD_MIN = 4
const WORKSPACE_OUTPUT_PREFIX = /^(?:output|work)\//i
const WORKSPACE_INTENT = /(?:工作区|目录|文件夹|文件|附件|资料|材料|文档|表格|台账|清单|汇报|报告|简报|纪要|合同|照片|图片|课件|幻灯片|重命名|改名|清理|整理|汇总|核对|测算|审校|导出|生成|输出|\b(?:workspace|folder|dir|directory|files?|attachments?|docs?|documents?|materials?|spreadsheets?|tables?|slides?|deck|photos?|images?|inputs?|outputs?|rename|clean\s*up|summarize|reconcile|export)\b|(?:^|[\s「（(])(?:inputs?|outputs?|work)\/)/i

/** Whether a prompt refers to local workspace files, documents, or deliverable tasks. */
export function hasWorkspaceIntent(text) {
  return Boolean(text && (text.match(FILE_NAME) || WORKSPACE_INTENT.test(text)))
}

/**
 * Compact view of workspace source files when a folder holds many items (e.g. a batch of 10+
 * temp/photo files): folds bulky leaf directories into `dir/ (N files)` while keeping key rules,
 * registers, and templates visible so small models never miss workspace docs or scan outside cwd.
 */
function compactWorkspaceInputs(fileKeys) {
  const candidates = fileKeys.filter(file => !WORKSPACE_OUTPUT_PREFIX.test(file))
  if (!candidates.length) return { tracked: [], foldedDirs: [] }
  if (candidates.length <= WORKSPACE_INPUT_CAP) return { tracked: candidates, foldedDirs: [] }
  const byDir = new Map()
  for (const file of candidates) {
    const dir = path.posix.dirname(file)
    if (!byDir.has(dir)) byDir.set(dir, [])
    byDir.get(dir).push(file)
  }
  const tracked = [], foldedDirs = []
  for (const [dir, items] of byDir) {
    if (dir !== '.' && items.length >= DIR_FOLD_MIN) foldedDirs.push(`${dir}/ (${items.length} files)`)
    else tracked.push(...items)
  }
  return { tracked: tracked.slice(0, WORKSPACE_INPUT_CAP), foldedDirs }
}

const exists = (cwd, file) => { try { return fs.statSync(path.resolve(cwd, file)).isFile() } catch { return false } }
const SKIP = new Set(['node_modules', '__pycache__'])

/** Workspace-relative paths of files called `name`, for a request that names a file without its folder. */
function locate(cwd, name, { depth = 4, limit = 2000 } = {}) {
  const found = []
  let seen = 0
  const walk = (directory, level) => {
    let entries
    try { entries = fs.readdirSync(directory, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (++seen > limit || entry.name.startsWith('.')) continue
      const full = path.join(directory, entry.name)
      if (entry.isDirectory()) { if (level < depth && !SKIP.has(entry.name)) walk(full, level + 1) }
      else if (entry.name === name) found.push(path.relative(cwd, full).split(path.sep).join('/'))   // the model writes / on Windows too
    }
  }
  walk(cwd, 1)
  return found
}

/**
 * Files a request names: those found in the workspace are inputs (a bare name is looked up in any
 * folder, as users rarely give paths), the rest are deliverables the user asked for. Attachments
 * whose text already came with the request ({"name": ...} in the attachment JSON) are not inputs.
 */
export function requestFiles(text, cwd) {
  const attached = new Set([...text.matchAll(/"name"\s*:\s*"([^"]+)"/g)].map(match => path.basename(match[1])))
  const named = [...new Set(text.match(FILE_NAME) || [])].filter(file => !attached.has(path.basename(file)))
  const inputs = [], deliverables = []
  for (const file of named) {
    const found = exists(cwd, file) ? [file] : file.includes('/') ? [] : locate(cwd, file)
    if (found.length) inputs.push(...found.filter(item => !inputs.includes(item)))
    else deliverables.push(file)
  }
  return { inputs, deliverables }
}

function calls(messages) {
  const byId = new Map(), list = []
  for (const message of messages) {
    if (message.role === 'assistant') for (const block of message.content || []) if (block.type === 'toolCall') {
      const call = { id: block.id, name: block.name, args: block.arguments || {}, text: JSON.stringify(block.arguments || {}) }
      byId.set(block.id, call); list.push(call)
    }
    if (message.role === 'toolResult' && byId.has(message.toolCallId)) Object.assign(byId.get(message.toolCallId), { done: true, error: Boolean(message.isError), result: message.content })
  }
  return list
}

// Calls that only plan or write text: naming a file there is not reading it (PC-02: the first todo
// list named both inputs, the state said 已看 2/2, and the next step skipped reading them).
const NOT_READING = new Set(['todowrite', 'write', 'edit'])
const strings = value => typeof value === 'string' ? [value] : Array.isArray(value) ? value.flatMap(strings) : value && typeof value === 'object' ? Object.values(value).flatMap(strings) : []

/** Whether a call read `file`: an argument that is its path, or a shell command that uses it. */
function reads(call, file) {
  if (NOT_READING.has(call.name)) return false
  const name = path.basename(file)
  const same = value => { const shown = value.trim().replace(/\\/g, '/').replace(/^\.\//, ''); return shown === file || shown === name || shown.endsWith(`/${file}`) || (shown.endsWith(`/${name}`) && !file.includes('/')) }
  if (call.name === 'bash') return typeof call.args.command === 'string' && (call.args.command.includes(file) || call.args.command.includes(name))
  return strings(call.args).some(same)
}

/**
 * Files already in the workspace when the task starts, with what identifies their content. The
 * card later says which of them were removed, moved or changed: PC-02 (basic round 3) worked out
 * every new name, wrote the comparison table and reported the photos renamed while none had moved.
 */
export function workspaceFiles(cwd, { depth = 5, limit = 3000 } = {}) {
  const files = new Map()
  let seen = 0
  const walk = (directory, level) => {
    let entries
    try { entries = fs.readdirSync(directory, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (++seen > limit || entry.name.startsWith('.')) continue
      const full = path.join(directory, entry.name)
      if (entry.isDirectory()) { if (level < depth && !SKIP.has(entry.name)) walk(full, level + 1) }
      else if (entry.isFile()) try { const stat = fs.statSync(full); files.set(path.relative(cwd, full).split(path.sep).join('/'), `${stat.size}:${stat.mtimeMs}`) } catch { /* gone */ }
    }
  }
  walk(cwd, 1)
  return files
}

function fileChanges(before, cwd) {
  if (!before) return null
  const now = workspaceFiles(cwd)
  const removed = [...before.keys()].filter(file => !now.has(file))
  const changed = [...before.keys()].filter(file => now.has(file) && now.get(file) !== before.get(file))
  return { removed, changed }
}

/** Task state from the request, the transcript and the disk. */
export function taskState({ request, start, messages, cwd, now = Date.now() }) {
  const history = calls(messages)
  const ok = history.filter(call => call.done && !call.error && !errorSignature(call.name, call.error, call.result))
  const touched = file => ok.some(call => reads(call, file))
  const published = new Set(ok.filter(call => call.name === 'artifact' && Array.isArray(call.args.paths)).flatMap(call => call.args.paths.map(file => path.resolve(cwd, file))))
  // Only project ambient workspace files when the request names files/deliverables, carries
  // workspace/document task intent, or has already started tool work — never for casual chat
  // like "你好" in a long-lived workspace.
  const workspaceActive = Boolean(start.inputs.length || start.deliverables.length || history.length || hasWorkspaceIntent(request))
  const workspaceView = workspaceActive && !start.inputs.length && start.files
    ? compactWorkspaceInputs([...start.files.keys()])
    : { tracked: [], foldedDirs: [] }
  const trackedInputs = start.inputs.length ? start.inputs : workspaceView.tracked
  // Only a failure among the latest calls is shown; one already worked past would distract.
  const lastFailed = history.filter(call => call.done).slice(-RECENT_ERROR_CALLS).reverse().find(call => errorSignature(call.name, call.error, call.result))
  return {
    goal: request.split(LEGACY_ATTACHMENTS)[0].replace(/\s+/g, ' ').trim().slice(0, GOAL_CHARS),
    inputs: trackedInputs.map(file => ({ file, seen: touched(file) })),
    foldedDirs: workspaceView.foldedDirs,
    deliverables: start.deliverables.map(file => ({ file, made: exists(cwd, file), published: published.has(path.resolve(cwd, file)) })),
    lastError: lastFailed ? signatureText(errorSignature(lastFailed.name, lastFailed.error, lastFailed.result)).slice(0, 160) : null,
    files: workspaceActive ? fileChanges(start.files, cwd) : null,
    minutes: start.at ? Math.floor((now - start.at) / 60000) : 0,
  }
}

const list = (items, render) => items.slice(0, SHOWN).map(render).join(', ') + (items.length > SHOWN ? ` (${items.length} total)` : '')

export function stateCard(state) {
  const lines = state.goal ? [`Goal: ${state.goal}`] : []
  if (state.deliverables.length) lines.push(`Deliverables: ${list(state.deliverables, item => `${item.file} (${!item.made ? 'missing' : item.published ? 'published' : 'created, pending publication'})`)}`)
  if (state.inputs.length) {
    const unseen = state.inputs.filter(input => !input.seen)
    lines.push(`Inputs read: ${state.inputs.length - unseen.length}/${state.inputs.length}${unseen.length ? ` (unread: ${list(unseen, input => input.file)})` : ''}`)
  }
  if (state.foldedDirs?.length) lines.push(`Workspace folders: ${list(state.foldedDirs, dir => dir)}`)
  if (state.files) {
    const { removed, changed } = state.files
    const changes = [removed.length && `removed or moved ${removed.length} (${list(removed, file => file)})`,
      changed.length && `modified ${changed.length} (${list(changed, file => file)})`].filter(Boolean)
    lines.push(`Existing files: ${changes.join('; ') || 'unchanged'}`)
  }
  if (state.lastError) lines.push(`Recent error: ${state.lastError}`)
  // How long the task has run, as a fact; whether to deliver what is confirmed stays with the model.
  if (state.minutes >= ELAPSED_SHOWN) lines.push(`Elapsed: ${state.minutes} min`)
  return lines.length > 1 ? `<task_state>\n${lines.join('\n')}\n</task_state>` : null
}
