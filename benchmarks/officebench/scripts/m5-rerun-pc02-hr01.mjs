#!/usr/bin/env node
// Reproducible PC-02 / HR-01 rerun for maintainer review: fresh per-run fixture, isolated workspace,
// same base model/settings/cap on any SparkACEHarness checkout (baseline 403a515 or updated head).
// Usage:
//   node benchmarks/officebench/scripts/m5-rerun-pc02-hr01.mjs \
//     --repo <checkout> --build baseline|head --out <dir> \
//     --model /path/to/Spark-X2.6-1.7B-Q4_K_M.gguf --tasks PC-02,HR-01 --runs 3
import fs from 'node:fs/promises'
import fsSync from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { createHash, randomUUID } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { pathToFileURL } from 'node:url'

const args = process.argv.slice(2)
const arg = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback }
const REPO = path.resolve(arg('repo', process.cwd()))
const BUILD = arg('build', 'head')
const OUT = path.resolve(arg('out', '/var/tmp/m5-rerun'))
const MODEL = path.resolve(arg('model', '/var/tmp/spark-ace-officebench/data/local-model/models/spark-x2.6-1.7b/Spark-X2.6-1.7B-Q4_K_M.gguf'))
const TASKS = arg('tasks', 'PC-02,HR-01').split(',').map(s => s.trim()).filter(Boolean)
const RUNS = Number(arg('runs', '3'))
const CAP_MS = Number(arg('cap-ms', String(30 * 60 * 1000)))
const MAX_STEPS = Number(arg('max-steps', '60'))
const MAX_TOKENS = Number(arg('max-tokens', '1500000'))

const TASK_DEFS = {
  'PC-02': {
    query: '请按登记表里的拍摄时间，整理photos下6张图片的名称，保留两个项目目录。缺时间的保持原名；给我Excel新旧名称对照表，说明未处理原因。',
    outputs: ['output/重命名对照.xlsx'], // corrected below to the actual benchmark output path
  },
  'HR-01': {
    query: '请按政策测算8名员工12月调薪，核对两个部门预算。给我Excel逐人结果和部门汇总，再附简短Word说明，单列试用、离职和缺绩效人员，不补缺失数据。',
    outputs: ['output/调薪测算.xlsx', 'output/测算说明.docx'],
  },
}
TASK_DEFS['PC-02'].outputs = ['output/重命名对照.xlsx']

const { SparkACEHarness } = await import(pathToFileURL(path.join(REPO, 'packages/core/src/engine/engine.js')).href)
const RESOURCES = path.join(REPO, 'resources')
const PREPARE = path.join(REPO, 'benchmarks/officebench/scripts/prepare.py')
const sha256 = data => createHash('sha256').update(data).digest('hex')
const shaFile = async file => sha256(await fs.readFile(file))
const rel = (root, file) => path.relative(root, file).split(path.sep).join('/')

function walkFiles(root, base = root, out = {}) {
  if (!fsSync.existsSync(root)) return out
  for (const entry of fsSync.readdirSync(root, { withFileTypes: true })) {
    if (entry.name === '.sparkaceharness' || entry.name === '__pycache__') continue
    const full = path.join(root, entry.name)
    if (entry.isDirectory()) walkFiles(full, base, out)
    else if (entry.isFile()) {
      const data = fsSync.readFileSync(full)
      out[rel(base, full)] = { size: data.length, sha256: sha256(data) }
    }
  }
  return out
}

const sanitize = (value, ws, roots) => {
  let text = typeof value === 'string' ? value : JSON.stringify(value ?? '')
  for (const [from, to] of [[ws, '<workspace>'], [roots.data, '<data>'], [roots.out, '<out>'], [REPO, '<repo>'], [os.homedir(), '<home>']]) {
    if (from) text = text.split(from).join(to)
  }
  text = text.replace(/\/private\/var\/folders\/[^\s"']+/g, '<tmp>').replace(/\/var\/tmp\/[^\s"']+/g, '<tmp>').replace(/\/tmp\/[^\s"']+/g, '<tmp>')
  return text.length > 400 ? text.slice(0, 400) + '…' : text
}

const trunc = (value, n = 400) => { const s = typeof value === 'string' ? value : JSON.stringify(value ?? ''); return s.length > n ? s.slice(0, n) + '…' : s }

function traceFromConversation(conversation, ws, roots) {
  const steps = []
  let step = 0
  const toolCounts = {}
  let compactions = 0
  for (const message of conversation.messages || []) {
    if (message.role !== 'assistant') continue
    step++
    const usage = message.usage || {}
    const parts = []
    for (const part of message.parts || []) {
      if (part.type === 'tool') {
        toolCounts[part.name] = (toolCounts[part.name] || 0) + 1
        parts.push({ type: 'tool', name: part.name, status: part.status, input: sanitize(part.input, ws, roots), ...(part.error ? { error: sanitize(part.error, ws, roots) } : {}) })
      } else if (part.type === 'reasoning') parts.push({ type: 'reasoning', text: sanitize(part.text, ws, roots) })
      else if (part.type === 'text') parts.push({ type: 'text', text: sanitize(part.text, ws, roots) })
      else if (part.type === 'context-compaction') { compactions++; parts.push({ type: 'context-compaction' }) }
    }
    steps.push({ step, inputTokens: usage.inputTokens || 0, outputTokens: usage.outputTokens || 0, firstTokenMs: usage.firstTokenMs || 0, generationMs: usage.generationMs || 0, parts })
  }
  const sum = key => steps.reduce((a, s) => a + (s[key] || 0), 0)
  return {
    steps, toolCounts, compactions,
    totals: { steps: steps.length, inputTokens: sum('inputTokens'), outputTokens: sum('outputTokens'), firstTokenMs: sum('firstTokenMs'), generationMs: sum('generationMs') },
    slowestSteps: [...steps].sort((a, b) => b.generationMs - a.generationMs).slice(0, 5).map(s => ({ step: s.step, inputTokens: s.inputTokens, outputTokens: s.outputTokens, firstTokenMs: s.firstTokenMs, generationMs: s.generationMs })),
  }
}

await fs.mkdir(path.join(OUT, 'traces'), { recursive: true })
const buildDir = path.join(OUT, BUILD)
const dataDir = path.join(buildDir, 'data')
const modelDir = path.join(dataDir, 'local-model/models/spark-x2.6-1.7b')
await fs.mkdir(modelDir, { recursive: true })
await fs.mkdir(path.join(dataDir, 'runtime'), { recursive: true })
const modelLink = path.join(modelDir, path.basename(MODEL))
if (!fsSync.existsSync(modelLink)) {
  try { await fs.link(MODEL, modelLink) } catch { await fs.symlink(MODEL, modelLink) }
}
try { await fs.symlink(path.join(os.homedir(), '.sparkaceharness/runtime/python'), path.join(dataDir, 'runtime/python')) } catch {}
await fs.writeFile(path.join(dataDir, 'settings.json'), JSON.stringify({ model: { source: 'local', id: 'spark-x2.6-1.7b' }, toolMode: 'full', workspace: path.join(buildDir, 'default-ws'), disabledSkills: [] }))
const SETTINGS = { device: 'MTL0', gpuLayers: 'auto', threads: 'auto', contextWindow: 32768, outputTokenLimit: 16384, idleSeconds: 600 }
await fs.writeFile(path.join(dataDir, 'local-models.json'), JSON.stringify({ 'spark-x2.6-1.7b': SETTINGS }))
await fs.mkdir(path.join(buildDir, 'default-ws'), { recursive: true })

const commit = execFileSync('git', ['-C', REPO, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const engine = await SparkACEHarness.open({ dataDir, resourcesDir: RESOURCES })
await engine.python.prepare().catch(() => {})
const manifest = { build: BUILD, repo: REPO, commit, model: { path: MODEL, sha256: await shaFile(MODEL), size: (await fs.stat(MODEL)).size }, settings: SETTINGS, toolMode: 'full', cap: { wallMs: CAP_MS, maxSteps: MAX_STEPS, maxTokens: MAX_TOKENS }, generatedAt: new Date().toISOString(), runs: [] }
const roots = { data: dataDir, out: OUT }
await fs.mkdir(path.join(buildDir, 'runs'), { recursive: true })

for (const task of TASKS) {
  const def = TASK_DEFS[task]
  for (let run = 1; run <= RUNS; run++) {
    const runRoot = await fs.mkdtemp(path.join(buildDir, 'runs', `${task}-r${run}-`))
    const workspace = path.join(runRoot, 'workspace')
    await fs.mkdir(workspace, { recursive: true })
    execFileSync('python3', [PREPARE, 'prepare', '--case', task, '--workspace', workspace], { stdio: 'ignore' })
    const realWorkspace = await fs.realpath(workspace)
    const preFiles = walkFiles(realWorkspace)
    const prePhotos = task === 'PC-02' ? walkFiles(path.join(realWorkspace, 'inputs/photos')) : null
    const conversation = await engine.createConversation({ workspace: realWorkspace })
    let error = null, errorCode = null, stopped = false, capKind = null, cappedBy = null
    let steps = 0, inputTokens = 0, outputTokens = 0, interactions = 0
    let capTriggered = false
    const started = Date.now()
    const tripExternal = kind => {
      if (capTriggered) return
      capTriggered = true; capKind = kind; cappedBy = 'external'
      try { engine.stop(conversation.id) } catch {}
    }
    const wallTimer = setTimeout(() => tripExternal('time'), CAP_MS)
    try {
      for await (const event of engine.send({ conversationId: conversation.id, text: def.query })) {
        if (event.type === 'message.usage') {
          steps += 1
          inputTokens += event.usage.inputTokens || 0
          outputTokens += event.usage.outputTokens || 0
          if (!capTriggered && steps >= MAX_STEPS) tripExternal('steps')
          else if (!capTriggered && inputTokens + outputTokens >= MAX_TOKENS) tripExternal('tokens')
        }
        if (event.type === 'interaction.requested') {
          interactions++
          try { engine.respond(event.interaction.id, event.interaction.kind === 'permission' ? 'allow' : null) } catch {}
        }
        if (event.type === 'run.finished' && event.error) {
          error = event.error
          if (event.code === 'HARNESS_RUN_LIMIT') { errorCode = event.code; capKind = event.limit; cappedBy = 'harness'; capTriggered = true }
          if (event.stopped) stopped = true
        }
      }
    } catch (failure) { error = failure.message }
    clearTimeout(wallTimer)
    const wallSec = +((Date.now() - started) / 1000).toFixed(1)
    if (capTriggered && cappedBy === 'external') { error = `external run cap (${capKind})`; errorCode = 'EXTERNAL_RUN_LIMIT'; stopped = true }
    const saved = JSON.parse(await fs.readFile(path.join(dataDir, 'conversations', conversation.id, 'conversation.json'), 'utf8'))
    const postFiles = walkFiles(realWorkspace)
    const postPhotos = task === 'PC-02' ? walkFiles(path.join(realWorkspace, 'inputs/photos')) : null
    const published = new Set()
    for (const message of saved.messages || []) for (const part of message.parts || []) {
      if (part.type === 'tool' && part.name === 'artifact' && part.status === 'completed') {
        try { for (const file of JSON.parse(part.input).paths || []) published.add(rel(realWorkspace, path.resolve(realWorkspace, file))) } catch {}
      }
    }
    const outputFiles = Object.fromEntries(Object.entries(postFiles).filter(([file]) => file.startsWith('output/')))
    const expected = {}
    for (const file of def.outputs) expected[file] = postFiles[file] || null
    const photos = task === 'PC-02' ? (() => {
      const originals = Object.entries(prePhotos).map(([file, info]) => {
        const folder = file.split('/')[0]
        const stillThere = postPhotos[file]
        const same = Boolean(stillThere && stillThere.sha256 === info.sha256)
        const movedTo = !same ? Object.entries(postPhotos).filter(([f, p]) => p.sha256 === info.sha256 && !prePhotos[f]).map(([f]) => f) : []
        const inOriginalFolder = same || movedTo.some(f => f.startsWith(`${folder}/`))
        return { file, preSha256: info.sha256, postSha256: stillThere?.sha256 || null, keptInPlace: same, movedTo, inOriginalFolder }
      })
      const newFiles = Object.keys(postPhotos).filter(file => !prePhotos[file]).map(file => ({ file, sha256: postPhotos[file].sha256 }))
      const folderCounts = {}
      for (const folder of ['项目甲', '项目乙']) folderCounts[folder] = Object.entries(postPhotos).filter(([f]) => f.startsWith(`${folder}/`)).length
      const preShas = new Set(Object.values(prePhotos).map(p => p.sha256))
      const postShas = new Set(Object.values(postPhotos).map(p => p.sha256))
      const bytesUnchanged = preShas.size === postShas.size && [...preShas].every(sha => postShas.has(sha))
      return { originalCount: Object.keys(prePhotos).length, finalCount: Object.keys(postPhotos).length, folderCounts, allImagesInOriginalFoldersWithUnchangedBytes: bytesUnchanged && originals.every(o => o.inOriginalFolder), bytesUnchanged, originals, newFiles }
    })() : null
    const trace = traceFromConversation(saved, realWorkspace, roots)
    const traceFile = path.join(OUT, 'traces', `${BUILD}-${task}-r${run}.json`)
    await fs.writeFile(traceFile, JSON.stringify({ build: BUILD, commit, task, run, wallSec, error, errorCode, capKind, cappedBy, ...trace }, null, 1))
    const entry = {
      build: BUILD, commit, task, run, workspace: rel(OUT, realWorkspace), wallSec, steps, inputTokens, outputTokens,
      error, errorCode, stopped, capped: capTriggered, cappedBy, capKind, interactions,
      published: [...published].sort(), expectedOutputs: expected, outputFiles,
      inputFilesUnchanged: Object.entries(preFiles).filter(([f]) => f.startsWith('inputs/')).every(([f, info]) => postFiles[f]?.sha256 === info.sha256),
      traceFile: rel(OUT, traceFile), ...(photos ? { photos } : {}),
      timing: { ...trace.totals, wallSec, toolCounts: trace.toolCounts, compactions: trace.compactions, slowestSteps: trace.slowestSteps },
    }
    manifest.runs.push(entry)
    await fs.writeFile(path.join(OUT, `manifest-${BUILD}.json`), JSON.stringify(manifest, null, 1))
    console.log(`[rerun] ${BUILD} ${task} r${run} wall=${wallSec}s steps=${steps} outTok=${outputTokens} capped=${capTriggered ? `${cappedBy}:${capKind}` : 'no'} err=${error ? trunc(error, 80) : 'none'}${photos ? ` photosKept=${photos.allKeptInOriginalFolders}` : ''}`)
  }
}
await engine.close()
console.log(`[rerun] done ${BUILD} runs=${manifest.runs.length}`)
process.exit(0)
