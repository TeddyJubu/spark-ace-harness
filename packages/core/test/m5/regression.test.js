// M5 Phase 0/1 red-green regression suite (T01-T07, T14-T26). Every test asserts the fixed
// behaviour and fails on the unmodified baseline 403a515.
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import fsSync from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import net from 'node:net'
import { createHash, randomUUID } from 'node:crypto'
import { execFile, execFileSync } from 'node:child_process'
import { promisify } from 'node:util'
import Ajv from 'ajv'
import { upstreamRequest, createEdgeModelGateway, RESPONSE_TOKENS } from '../../src/model/edge-model-gateway.js'
import { recommend, LocalModelService } from '../../src/model/local-model-service.js'
import { inferenceArguments, inferenceLayouts } from '../../src/model/local-model.js'
import { kernelModelError } from '../../src/harness/model-error.js'
import { routeEdgeSkills } from '../../src/policy/skill-routing.js'
import { loadSkills } from '../../src/skills/catalog.js'
import { taskState } from '../../src/policy/task-coach.js'
import { prepareArguments } from '../../src/policy/argument-repair.js'
import { approveTool } from '../../src/harness/tool-approval.js'
import { childEnvironment, launchProtocol, OutputTail } from '../../src/harness/process.js'
import { KernelEvents } from '../../src/harness/events.js'
import { ConversationStore } from '../../src/engine/store.js'
import { AsyncQueue } from '../../src/engine/queue.js'
import { SparkACEHarness, RUN_LIMITS, runLimitExceeded, runLimitError } from '../../src/engine/engine.js'
import { PythonEnvironment } from '../../src/skills/python-env.js'
import { pythonProcess } from '../../src/skills/python-process.js'
import { createToolBridge, openSkillBridge } from '../../src/skills/bridge.js'
import { skillCatalog } from '../../src/skills/catalog.js'
import { LocalModelGateway } from '../../src/model/local-gateway.js'
import { downloadModelFile } from '../../src/model/model-files.js'
import { registerSkillTools } from '../../src/extension/skill-tools.js'
import { registerDeliveryGate } from '../../src/extension/delivery-gate.js'
import { deliverableProblem, spreadsheetArithmeticProblem, ungroundedDateProblem } from '../../src/policy/delivery-check.js'
import { resources, PYTHON, tempDir, runPython, startServer, waitFor, fakeKernel } from './helpers.js'

const exec = promisify(execFile)

// ---------------------------------------------------------------------------------------------
// Model gateway and runtime (T01-T04, T25)
// ---------------------------------------------------------------------------------------------

test('T01 DEC-02: consecutive turns share a byte-identical prompt prefix (no reasoning re-prefill)', () => {
  const base = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: 'turn 1' },
    { role: 'assistant', content: '', reasoning_content: 'thought '.repeat(300), tool_calls: [{ id: 'c1', type: 'function', function: { name: 'read', arguments: '{"path":"a"}' } }] },
    { role: 'tool', tool_call_id: 'c1', content: 'result 1' },
  ]
  // Turn 1, next step request: the conversation ends at the tool result.
  const turn1 = upstreamRequest({ model: 'm', messages: base })
  // Turn 2, first request: the same conversation plus the assistant's final answer and the next user message.
  const turn2 = upstreamRequest({ model: 'm', messages: [...base, { role: 'assistant', content: 'done' }, { role: 'user', content: 'turn 2' }] })
  assert.equal(JSON.stringify(turn1.messages.slice(0, base.length)), JSON.stringify(turn2.messages.slice(0, base.length)),
    'turn 2 must not rewrite reasoning that turn 1 already sent to the model (KV cache bust)')
})

test('T02 DEC-05: a short preamble does not suppress thinking-budget forcing', async t => {
  let requests = 0
  const upstream = await startServer((req, res) => {
    let body = ''
    req.on('data', chunk => { body += chunk })
    req.on('end', () => {
      requests++
      const parsed = JSON.parse(body)
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      if (requests === 1) {
        const send = delta => res.write(`data: ${JSON.stringify({ id: 'r1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta }] })}\n\n`)
        send({ content: '正在分析...' })
        // 10K characters of a thinking loop (well past the 16K budget with a 2x loop pattern).
        send({ reasoning_content: '高,中,低,未开始,'.repeat(2500) })
        res.write(`data: ${JSON.stringify({ id: 'r1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`)
        res.end('data: [DONE]\n\n')
      } else {
        res.write(`data: ${JSON.stringify({ id: 'r2', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: 'ok' } }] })}\n\n`)
        res.write(`data: ${JSON.stringify({ id: 'r2', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`)
        res.end('data: [DONE]\n\n')
      }
    })
  })
  t.after(() => upstream.close())
  const gateway = await createEdgeModelGateway({ profile: { baseUrl: `${upstream.url}/v1` }, key: 'k' })
  t.after(() => gateway.close())
  const response = await fetch(`${gateway.profile.baseUrl}/chat/completions`, {
    method: 'POST', headers: { authorization: `Bearer ${gateway.providerKey}`, 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', stream: true, messages: [{ role: 'user', content: 'do the task' }] }),
  })
  await response.text()
  assert.equal(requests, 2, 'budget forcing must still send the action step when a one-line preamble was streamed')
})

test('T03 DEC-06: local Spark-X2.6 endpoint forwards the official sampling defaults', async t => {
  const root = await tempDir(t)
  const model = { id: 'spark-x2.6-1.7b', files: [{ name: 'm.gguf', size: 4, sha256: 'x' }], memoryMiB: 3000 }
  const runtime = { revision: async () => 'r', start: async () => ({ baseURL: 'http://127.0.0.1:1/v1', token: 't' }), stop: async () => {}, reclaim: async () => {}, snapshot: () => ({ status: 'stopped' }), executable: async () => '/bin/true' }
  const settings = { device: 'MTL0', gpuLayers: 'auto', contextWindow: 32768, outputTokenLimit: 16384, threads: 'auto', idleSeconds: 600 }
  const service = new LocalModelService({ root, catalog: { models: [model] }, runtime, settings: { read: async () => ({ [model.id]: settings }), write: async () => {} } })
  await service.initialize()
  t.after(() => service.close())
  const endpoint = service.endpoint(model.id)
  assert.deepEqual(endpoint.sampling, { temperature: 0.6, topP: 0.95, topK: 20, presencePenalty: 1.5 })
  const { samplingOverrides } = await import('../../src/model/edge-model-gateway.js')
  assert.deepEqual(samplingOverrides(endpoint.sampling), { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 1.5 })
})

test('T04 MOD-01/02/ENG-04: Apple M5 MTL0 gets Metal KV flags, <=64K context, aligned output cap and resumable 32K length stops', () => {
  const model = { id: 'spark-x2.6-1.7b', files: [{ name: 'm.gguf', size: 1.6 * 1024 ** 3, sha256: 'x' }], memoryMiB: 3200 }
  const devices = [{ id: 'MTL0', name: 'Apple M5', totalMiB: 12288, freeMiB: 12124 }]
  const recommended = recommend(devices, model, 16384)
  assert.equal(recommended.device, 'MTL0')
  assert.ok(recommended.contextWindow <= 65536, `contextWindow ${recommended.contextWindow} must be <= 65536`)
  assert.ok(recommended.outputTokenLimit <= RESPONSE_TOKENS && recommended.outputTokenLimit < recommended.contextWindow)
  const settings = { ...recommended, device: 'MTL0', gpuLayers: 'auto', threads: 'auto', idleSeconds: 600 }
  const layout = inferenceLayouts(model, settings, devices)
  const args = inferenceArguments(layout.layouts[0], null, 'MTL0')
  assert.ok(args.includes('--flash-attn') && args[args.indexOf('--flash-attn') + 1] === 'on', `Metal layout must enable flash attention, got layouts ${JSON.stringify(layout)} args ${JSON.stringify(args)}`)
  const error = kernelModelError({ stopReason: 'length', usage: { output: RESPONSE_TOKENS }, content: 'partial' }, { modelId: model.id, contextWindow: 262144, outputTokenLimit: 131072 })
  assert.equal(error.sessionResumable, true, 'a 32K length stop at the gateway cap is resumable')
})

test('T25 #17: LocalModelGateway releases the lease and settles when the client aborts mid-response', async t => {
  const controller = new AbortController()
  let leaseReleased = false, readerCancelled = false
  const body = new ReadableStream({ start() { /* never enqueues: the first read stays pending */ }, cancel() { readerCancelled = true } })
  const fetchImpl = async () => new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
  const gateway = new LocalModelGateway({
    fetchImpl,
    acquire: async () => ({ runtime: { baseURL: 'http://127.0.0.1:9/v1', token: 't' }, release: () => { leaseReleased = true } }),
  })
  await gateway.start()
  let settled = false
  const original = gateway.handle.bind(gateway)
  gateway.handle = (req, res, token) => original(req, res, token).finally(() => { settled = true })
  const endpoint = gateway.endpoint
  const url = new URL(`${endpoint.baseURL}/chat/completions`)
  const socket = net.connect(Number(url.port), '127.0.0.1')
  await new Promise(resolve => socket.once('connect', resolve))
  const payload = JSON.stringify({ model: 'spark-x2.6-1.7b', messages: [{ role: 'user', content: 'hi' }] })
  socket.write(`POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer ${endpoint.token}\r\nContent-Type: application/json\r\nContent-Length: ${Buffer.byteLength(payload)}\r\n\r\n${payload}`)
  await new Promise(resolve => setTimeout(resolve, 150))
  socket.destroy()
  const done = await waitFor(() => settled, { timeout: 1500 })
  await gateway.stop()
  assert.equal(done, true, 'gateway handle() must settle after the client disconnects')
  assert.equal(leaseReleased, true, 'the llama-server lease must be released')
  assert.equal(readerCancelled, true, 'the upstream reader must be cancelled to free the llama-server slot')
})

test('T25 #16: edge model gateway closes the active request when a client drops a non-SSE response', async t => {
  let upstreamClosed = false
  const upstream = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': String(1024 * 1024) })
      res.write('{"partial":"' + 'x'.repeat(1000))
      res.on('close', () => { upstreamClosed = true })
    })
  })
  t.after(() => upstream.close())
  const gateway = await createEdgeModelGateway({ profile: { baseUrl: `${upstream.url}/v1` }, key: 'k' })
  t.after(() => gateway.close())
  const controller = new AbortController()
  const response = await fetch(`${gateway.profile.baseUrl}/chat/completions`, {
    method: 'POST', headers: { authorization: `Bearer ${gateway.providerKey}`, 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'hi' }] }), signal: controller.signal,
  })
  const reader = response.body.getReader()
  await reader.read()
  controller.abort()
  const closed = await waitFor(() => upstreamClosed, { timeout: 1500 })
  assert.equal(closed, true, 'dropping the client must close the upstream non-SSE response')
})

test('T25 #18: downloadModelFile cancels the error response body before throwing', async t => {
  const dir = await tempDir(t)
  let cancelled = false
  const fetchImpl = async () => ({ ok: false, status: 500, body: { cancel: async () => { cancelled = true } } })
  await assert.rejects(() => downloadModelFile(path.join(dir, 'm.gguf'), { name: 'm.gguf', size: 10, sha256: 'x', url: 'http://example.invalid/m' }, { fetchImpl }))
  assert.equal(cancelled, true, 'the unconsumed HTTP error body must be cancelled')
})

// ---------------------------------------------------------------------------------------------
// Routing, skill tools, task state (T05-T07)
// ---------------------------------------------------------------------------------------------

test('T05 RTE-01: routing separates tables from workbooks, routes images and keeps English words beside Han text', async () => {
  const skills = await loadSkills(path.join(resources, 'skills'), 'builtin')
  const profiles = skills.map(skill => ({ name: skill.id, route: skill.route }))
  const route = (text, files = [], workspaceFiles = []) => routeEdgeSkills({ text, files, workspaceFiles, profiles })
  // QA-01-like new table from an existing ledger: tables, not workbook editing at the same time.
  const qa = route('根据 业务台账.xlsx 生成 完成率 统计表 并交付 report.xlsx', ['业务台账.xlsx'])
  assert.ok(qa.includes('edge-tables'), `edge-tables must route: ${qa}`)
  assert.ok(!(qa.includes('edge-tables') && qa.includes('edge-workbook')), `edge-tables and edge-workbook must not both route: ${qa}`)
  // Images route the file organization skill.
  const photos = route('处理 inputs/photos/现场一.jpg', ['现场一.jpg'])
  assert.ok(photos.includes('edge-files'), `images must route edge-files: ${photos}`)
  // Mixed Chinese and English still matches English vocabulary.
  const mixed = route('请整理这个 spreadsheet 的 totals 并给出分析')
  assert.ok(mixed.includes('edge-tables'), `English words must still match beside Han text: ${mixed}`)
})

test('T06 RTE-02: retried() never fills a missing output from a different failed call target', async t => {
  const dir = await tempDir(t)
  const bridge = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ jsonrpc: '2.0', id: 1, result: { content: [{ type: 'text', text: '{"ok":true}' }] } }))
    })
  })
  t.after(() => bridge.close())
  const toolsFile = path.join(dir, 'tools.json')
  const tools = [{ name: 'op_x', description: 'x', inputSchema: { type: 'object', properties: { output: { type: 'string' }, query: { type: 'string' } }, required: ['output', 'query'], additionalProperties: false }, _meta: { 'sparkaceharness/skill': { id: 'edge-x', operation: 'run' } } }]
  await fs.writeFile(toolsFile, JSON.stringify(tools))
  const previous = { SPARKACEHARNESS_SKILL_BRIDGE_URL: process.env.SPARKACEHARNESS_SKILL_BRIDGE_URL, SPARKACEHARNESS_SKILL_BRIDGE_TOKEN: process.env.SPARKACEHARNESS_SKILL_BRIDGE_TOKEN, SPARKACEHARNESS_SKILL_TOOLS_FILE: process.env.SPARKACEHARNESS_SKILL_TOOLS_FILE, SPARKACEHARNESS_SKILL_PRELOADED: process.env.SPARKACEHARNESS_SKILL_PRELOADED }
  process.env.SPARKACEHARNESS_SKILL_BRIDGE_URL = `${bridge.url}/mcp`
  process.env.SPARKACEHARNESS_SKILL_BRIDGE_TOKEN = 'token'
  process.env.SPARKACEHARNESS_SKILL_TOOLS_FILE = toolsFile
  process.env.SPARKACEHARNESS_SKILL_PRELOADED = 'edge-x'
  t.after(() => { for (const [key, value] of Object.entries(previous)) { if (value === undefined) delete process.env[key]; else process.env[key] = value } })
  const kernel = fakeKernel({ activeTools: ['skills_op_x'] })
  registerSkillTools(kernel)
  kernel.emit('session_start', {})
  const tool = kernel.tools.get('skills_op_x')
  assert.ok(tool, 'operation tool registered')
  // A failed call for work/a.json leaves the retry memory.
  assert.throws(() => tool.prepareArguments({ output: 'work/a.json', query: ['a', 'b'] }))
  // A new call that never named an output must not inherit the old target.
  let prepared
  try { prepared = tool.prepareArguments({ query: 'SELECT 2' }) } catch (error) { prepared = null }
  assert.ok(!prepared || prepared.output !== 'work/a.json', `retried() must not reuse a different call's output path: ${JSON.stringify(prepared)}`)
})

test('T07 CTX-02: task state keeps the full goal constraints instead of truncating at 160 chars', async t => {
  const cwd = await tempDir(t)
  const filler = '请根据工作区里的资料完成以下任务并交付报告。'.repeat(14)
  const constraint = '正文总字数不得超过 330 字，必须在一页内完成，标题使用二号字体。'
  const request = filler + constraint
  const state = taskState({ request, start: { inputs: [], deliverables: [], files: new Map(), at: Date.now() }, messages: [], cwd })
  assert.ok(state.goal.includes('330'), `goal must keep the constraint stated after char 160: ${state.goal}`)
  assert.ok(state.goal.length >= 300)
  const again = taskState({ request, start: { inputs: [], deliverables: [], files: new Map(), at: Date.now() }, messages: [], cwd })
  assert.equal(again.goal, state.goal, 'the goal prefix stays immutable across steps')
})

// ---------------------------------------------------------------------------------------------
// Delivery gate and checks (T15-T19)
// ---------------------------------------------------------------------------------------------

async function makeXlsx(t, file, sheets) {
  await runPython(`import json, sys
from openpyxl import Workbook
wb = Workbook(); wb.remove(wb.active)
for name, rows in json.loads(sys.argv[1]):
    ws = wb.create_sheet(name)
    for row in rows: ws.append(row)
wb.save(sys.argv[2])
print('{}')
`, { args: [JSON.stringify(sheets), file] })
}
async function makeDocx(t, file, paragraphs) {
  await runPython(`import json, sys
from docx import Document
d = Document()
for p in json.loads(sys.argv[1]): d.add_paragraph(p)
d.save(sys.argv[2])
print('{}')
`, { args: [JSON.stringify(paragraphs), file] })
}

function settleGate(kernel) {
  const results = kernel.emit('agent_before_settle', { outcome: 'completed', entries: [] })
  return results.filter(Boolean).flatMap(result => result.entries.map(entry => entry.content)).join('\n')
}

test('T15 DLV-01: gate flags empty non-notes sheets, partial publish, scoped char-cap overflow and .json; never suggests removing user scripts', async t => {
  const dir = await tempDir(t)
  // 1) MT-01 r1: 待办 has a header only while 说明 has 7 rows.
  const mt = path.join(dir, 'mt01.xlsx')
  await makeXlsx(t, mt, [['待办', [['事项', '状态']]], ['说明', Array.from({ length: 7 }, (_, i) => [`note ${i}`])]])
  assert.ok(deliverableProblem(mt), 'an empty data sheet beside a notes sheet must be flagged')

  // 2) 2-file task with only 1 published: the unpublished file is still reported.
  const workspace = path.join(dir, 'ws')
  await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
  const kernel = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel, { cwd: () => workspace })
  kernel.emit('input', { source: 'user', text: '请生成两份交付文件', prompt: '请生成两份交付文件' })
  await makeDocx(t, path.join(workspace, 'output/a.docx'), ['第一份交付文档内容。'])
  await makeDocx(t, path.join(workspace, 'output/b.docx'), ['第二份交付文档内容。'])
  kernel.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a1', args: { paths: ['output/a.docx'] } })
  kernel.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a1', isError: false, result: { content: [] } })
  const partial = settleGate(kernel)
  assert.match(partial, /unpublished/i, 'the unpublished second file must be reported')
  assert.match(partial, /b\.docx/)

  // 3) 401-char DOC-01 body against a 330-char limit stated in the prompt.
  const workspace2 = path.join(dir, 'ws2')
  await fs.mkdir(path.join(workspace2, 'output'), { recursive: true })
  const kernel2 = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel2, { cwd: () => workspace2 })
  const prompt = '请撰写一份情况报告，正文总字数不得超过 330 字。'
  kernel2.emit('input', { source: 'user', text: prompt, prompt })
  await makeDocx(t, path.join(workspace2, 'output/report.docx'), ['这是一段用于超过字数限制的正文内容。'.repeat(26)])
  kernel2.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a2', args: { paths: ['output/report.docx'] } })
  kernel2.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a2', isError: false, result: { content: [] } })
  const overLimit = settleGate(kernel2)
  assert.match(overLimit, /330/, 'a body over the stated character limit must be flagged')

  // 4) Unpublished .json deliverable under output/.
  const workspace3 = path.join(dir, 'ws3')
  await fs.mkdir(path.join(workspace3, 'output'), { recursive: true })
  const kernel3 = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel3, { cwd: () => workspace3 })
  kernel3.emit('input', { source: 'user', text: '请输出结果 JSON', prompt: '请输出结果 JSON' })
  await fs.writeFile(path.join(workspace3, 'output/result.json'), '{"ok":true}')
  // Filesystems with coarse mtime resolution can round a file written in the same tick below `since`.
  const future = new Date(Date.now() + 5000)
  await fs.utimes(path.join(workspace3, 'output/result.json'), future, future)
  const jsonFinding = settleGate(kernel3)
  assert.match(jsonFinding, /unpublished/i, 'an unpublished output/*.json deliverable must be reported')

  // 5) Editing an existing user script in place never receives a removal suggestion.
  const workspace4 = path.join(dir, 'ws4')
  await fs.mkdir(path.join(workspace4, 'src'), { recursive: true })
  await fs.writeFile(path.join(workspace4, 'src/build.js'), 'console.log("v1")\n')
  const kernel4 = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel4, { cwd: () => workspace4 })
  kernel4.emit('input', { source: 'user', text: '请修改 src/build.js 并生成报告', prompt: '请修改 src/build.js 并生成报告' })
  await fs.writeFile(path.join(workspace4, 'src/build.js'), 'console.log("v2")\n')
  await fs.utimes(path.join(workspace4, 'src/build.js'), future, future)
  const scriptFinding = settleGate(kernel4)
  assert.doesNotMatch(scriptFinding, /remove them|leftover helper script/i, `editing a user script must not suggest removal: ${scriptFinding}`)
  assert.doesNotMatch(scriptFinding, /build\.js/, `edited user script must not be named as clutter: ${scriptFinding}`)
})

test('T30 delivery gate: character limits apply only to the deliverable/section they name', async t => {
  const dir = await tempDir(t)
  const prompt = '请写一份摘要不超过 100 字的摘要文档 summary.docx，另附完整报告 report.docx。'
  const workspace = path.join(dir, 'ws')
  await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
  const kernel = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel, { cwd: () => workspace })
  kernel.emit('input', { source: 'user', text: prompt, prompt })
  await makeDocx(t, path.join(workspace, 'output/summary.docx'), ['摘'.repeat(90)])
  await makeDocx(t, path.join(workspace, 'output/report.docx'), ['报'.repeat(240)])
  kernel.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a1', args: { paths: ['output/summary.docx', 'output/report.docx'] } })
  kernel.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a1', isError: false, result: { content: [] } })
  const clean = settleGate(kernel)
  assert.equal(clean, '', `a valid 90-char summary must not trigger a rewrite of the longer report: ${clean}`)

  const workspace2 = path.join(dir, 'ws2')
  await fs.mkdir(path.join(workspace2, 'output'), { recursive: true })
  const kernel2 = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel2, { cwd: () => workspace2 })
  kernel2.emit('input', { source: 'user', text: prompt, prompt })
  await makeDocx(t, path.join(workspace2, 'output/summary.docx'), ['摘'.repeat(140)])
  await makeDocx(t, path.join(workspace2, 'output/report.docx'), ['报'.repeat(240)])
  kernel2.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a2', args: { paths: ['output/summary.docx', 'output/report.docx'] } })
  kernel2.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a2', isError: false, result: { content: [] } })
  const over = settleGate(kernel2)
  assert.match(over, /summary\.docx has 140 characters, over the 100-character limit/)
  assert.doesNotMatch(over, /report\.docx/)
})

test('T16 DLV-02: moving a renamed file out of its parent directory is flagged', async t => {
  const workspace = await tempDir(t)
  await fs.mkdir(path.join(workspace, 'inputs/photos/项目乙'), { recursive: true })
  await fs.writeFile(path.join(workspace, 'inputs/photos/项目乙/入口.png'), 'png')
  const kernel = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel, { cwd: () => workspace })
  const prompt = '请将 inputs/photos 下的照片按规则重命名，保留原有文件夹结构。'
  kernel.emit('input', { source: 'user', text: prompt, prompt })
  // The exact PC-02 r2 prohibited move: out of 项目乙/ into inputs/photos/.
  await fs.rename(path.join(workspace, 'inputs/photos/项目乙/入口.png'), path.join(workspace, 'inputs/photos/项目乙_20261103_1020.png'))
  const finding = settleGate(kernel)
  assert.match(finding, /项目乙/, 'the directory escape must be reported')
  assert.match(finding, /director|folder|父|目录/i)
})

test('T17 DLV-03: a date stated by a workbook source (11月30日) with a year is grounded', async t => {
  const workspace = await tempDir(t)
  await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
  const kernel = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel, { cwd: () => workspace })
  const prompt = '请按 11月30日 的生效日期完成调薪测算，交付测算说明.docx。'
  kernel.emit('input', { source: 'user', text: prompt, prompt })
  kernel.emit('tool_execution_start', { toolName: 'skills_op_edge_workbook_query', toolCallId: 'q1', args: { file: '调薪测算.xlsx' } })
  kernel.emit('tool_execution_end', { toolName: 'skills_op_edge_workbook_query', toolCallId: 'q1', isError: false, result: { content: [{ type: 'text', text: '2026年调薪政策：自 11月30日 起执行。' }] } })
  await makeDocx(t, path.join(workspace, 'output/测算说明.docx'), ['本次调薪自 2026-11-30 起生效，测算方法见附表。'])
  kernel.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a1', args: { paths: ['output/测算说明.docx'] } })
  kernel.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a1', isError: false, result: { content: [] } })
  const finding = settleGate(kernel)
  assert.doesNotMatch(finding, /not found in the read sources/, `2026-11-30 is grounded by 2026年 + 11月30日 in a workbook read: ${finding}`)
})

test('T18 DLV-04: subtotal rows reset the running group instead of summing every earlier group', async t => {
  const dir = await tempDir(t)
  const file = path.join(dir, 'groups.xlsx')
  await makeXlsx(t, file, [['数据', [['组别', '金额'], ['甲', 50], ['甲', 50], ['小计', 100], ['乙', 25], ['乙', 25], ['小计', 50], ['总计', 150]]]])
  assert.equal(spreadsheetArithmeticProblem(file), null, 'Group 2 小计 (50) must not be compared with both groups (150)')
})

test('T19 DLV-05: generic templates are flagged; benchmark placeholders only on explicit request', async t => {
  const dir = await tempDir(t)
  const onePlaceholder = path.join(dir, 'p1.docx')
  await makeDocx(t, onePlaceholder, ['薪酬合计为 {total_comp} 元。'])
  assert.ok(deliverableProblem(onePlaceholder), 'a single unfilled {template} placeholder must be flagged')
  const pending = path.join(dir, 'p2.docx')
  await makeDocx(t, pending, ['本段内容 [待补充]。'])
  assert.equal(deliverableProblem(pending), null, 'benchmark placeholder checks are evaluator policy by default')
  const blank = path.join(dir, 'p3.xlsx')
  await makeXlsx(t, blank, [['表', [['项目', '值'], ['A', '（空）'], ['B', 'x']]]])
  assert.equal(deliverableProblem(blank), null, 'literal （空） is not a default-gate failure')
  assert.ok(deliverableProblem(pending, { placeholders: true }), 'an explicit placeholder request flags [待补充]')
  assert.ok(deliverableProblem(blank, { placeholders: true }), 'an explicit placeholder request flags literal （空）')
})

test('T31 delivery gate: literal TODO/TBD issue statuses survive a CSV export round trip', async t => {
  const dir = await tempDir(t)
  const content = 'id,title,status\n1,Login bug,TODO\n2,Export bug,TBD\n3,Docs,Done\n'
  const csv = path.join(dir, 'issues.csv')
  await fs.writeFile(csv, content)
  assert.equal(deliverableProblem(csv), null, 'literal TODO/TBD values are data, not placeholders')
  const workspace = path.join(dir, 'ws')
  await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
  const kernel = fakeKernel({ activeTools: ['artifact'] })
  registerDeliveryGate(kernel, { cwd: () => workspace })
  const prompt = '请导出问题状态 CSV，保留 TODO/TBD 原值。'
  kernel.emit('input', { source: 'user', text: prompt, prompt })
  await fs.writeFile(path.join(workspace, 'output/issues.csv'), content)
  const future = new Date(Date.now() + 5000)
  await fs.utimes(path.join(workspace, 'output/issues.csv'), future, future)
  kernel.emit('tool_execution_start', { toolName: 'artifact', toolCallId: 'a1', args: { paths: ['output/issues.csv'] } })
  kernel.emit('tool_execution_end', { toolName: 'artifact', toolCallId: 'a1', isError: false, result: { content: [] } })
  const finding = settleGate(kernel)
  assert.doesNotMatch(finding, /placeholder|TODO|TBD|fill/i, `CSV statuses must survive the gate verbatim: ${finding}`)
  assert.equal(await fs.readFile(path.join(workspace, 'output/issues.csv'), 'utf8'), content, 'the CSV bytes must be unchanged')
})

// ---------------------------------------------------------------------------------------------
// Permissions, arguments, IPC, environment (T20-T22)
// ---------------------------------------------------------------------------------------------

test('T20 SEC-02: auto mode allows .sparkaceharness/, ignores .DS_Store and lets missing workspace reads return ENOENT', async t => {
  const workspace = await tempDir(t)
  await fs.mkdir(path.join(workspace, '.sparkaceharness'), { recursive: true })
  await fs.writeFile(path.join(workspace, '.DS_Store'), 'x')
  await fs.writeFile(path.join(workspace, 'a.txt'), 'a')
  assert.equal(await approveTool({ mode: 'auto', name: 'write', input: { path: '.sparkaceharness/文件计划.json' }, workspace }), true, '.sparkaceharness/ writes must not prompt')
  assert.equal(await approveTool({ mode: 'auto', name: 'grep', input: { path: '.', pattern: 'a' }, workspace }), true, '.DS_Store must not block a workspace search')
  assert.equal(await approveTool({ mode: 'auto', name: 'read', input: { path: 'missing.txt' }, workspace }), true, 'a missing ordinary workspace path must reach the read tool and return ENOENT')
})

test('T21 EXE-01: argument repair returns the coerced arguments the bridge validator accepts', () => {
  const schema = { type: 'object', properties: { max_chars: { type: 'number' } }, required: ['max_chars'], additionalProperties: false }
  const prepared = prepareArguments('skills_op_edge_evidence_read', schema, { max_chars: '8000' })
  assert.equal(typeof prepared.max_chars, 'number', 'repaired arguments must be the coerced value that passed validation')
  const validate = new Ajv({ strict: false }).compile(schema)
  assert.equal(validate(prepared), true, 'the bridge validator (coerceTypes:false) must accept the returned arguments')
})

test('T22 SEC-03/SEC-05/ENG-03: 60KB bridge payloads work, turn-2 outputs regenerate, and TZ is preserved', async t => {
  // SEC-03: the tool bridge accepts a 60 KB argument payload (was capped at 50 KB).
  const controller = new AbortController()
  const bridge = await createToolBridge({ tools: [{ name: 'echo', inputSchema: { type: 'object' } }], call: async (name, args) => ({ length: args.text.length }), signal: controller.signal })
  t.after(() => controller.abort())
  const payload = { jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'echo', arguments: { text: 'x'.repeat(60000) } } }
  const response = await fetch(bridge.url, { method: 'POST', headers: { authorization: `Bearer ${bridge.token}`, 'content-type': 'application/json' }, body: JSON.stringify(payload) })
  assert.equal(response.status, 200, '60 KB tool arguments must be accepted, not rejected with 413')
  assert.equal(JSON.parse((await response.json()).result.content[0].text).length, 60000)

  // ENG-03: childEnvironment preserves TZ.
  const env = childEnvironment({}, { environment: { PATH: '/bin', TZ: 'Asia/Shanghai' } })
  assert.equal(env.TZ, 'Asia/Shanghai', 'TZ must survive childEnvironment()')

  // SEC-05: a Turn-1 output regenerated in Turn 2 is allowed (scope is the conversation, not the turn).
  const dir = await tempDir(t)
  const skillDir = path.join(dir, 'skill')
  await fs.mkdir(path.join(skillDir, 'scripts'), { recursive: true })
  await fs.writeFile(path.join(skillDir, 'SKILL.md'), '---\nname: edge-x\ndescription: test\nmetadata:\n  sparkaceharness-executor: operations.json\n---\n# x\n')
  await fs.writeFile(path.join(skillDir, 'operations.json'), JSON.stringify({
    version: 1, script: 'scripts/write.py',
    operations: { write: {
      description: 'write text', function: 'write_text',
      parameters: { type: 'object', properties: { output: { type: 'string' }, text: { type: 'string' } }, required: ['output', 'text'], additionalProperties: false },
      args: [{ parameter: 'text' }, { parameter: 'output' }], kwargs: {}, reads: [], writes: ['output'], dependencies: [], tool: 'op_write',
    } },
  }))
  await fs.writeFile(path.join(skillDir, 'scripts/write.py'), 'from pathlib import Path\ndef write_text(text, output):\n    Path(output).write_text(text, encoding="utf-8")\n    return {"wrote": output}\n')
  const workspace = path.join(dir, 'workspace')
  await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
  const skill = { id: 'edge-x', displayName: 'x', description: 'x', version: '1.0.0', route: { inputs: [], outputs: [], words: [] }, executor: 'operations.json', markdown: '---\nname: edge-x\ndescription: test\nmetadata:\n  sparkaceharness-executor: operations.json\n---\n# x\n', directory: skillDir, source: 'builtin',
    contract: JSON.parse(await fs.readFile(path.join(skillDir, 'operations.json'), 'utf8')) }
  const catalog = skillCatalog([skill])
  const turn1Start = Date.now() - 60000
  const target = path.join(workspace, 'output/result.txt')
  await fs.writeFile(target, 'turn 1 output')
  const past = new Date(Date.now() - 30000)
  await fs.utimes(target, past, past)
  const abort = new AbortController()
  const toolBridge = await openSkillBridge({ catalog, runtimeDirectory: path.join(resources, 'python'), python: PYTHON, environment: process.env, workspace, toolMode: 'full', signal: abort.signal, authorize: async () => {}, startedAt: turn1Start })
  t.after(async () => { abort.abort(); await toolBridge.close() })
  const call = await fetch(toolBridge.url, { method: 'POST', headers: { authorization: `Bearer ${toolBridge.token}`, 'content-type': 'application/json' }, body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'op_write', arguments: { output: 'output/result.txt', text: 'turn 2 output' } } }) })
  const result = (await call.json()).result
  assert.equal(result?.isError, undefined, `Turn-2 regeneration of a Turn-1 output failed: ${result?.content?.[0]?.text}`)
  assert.equal(await fs.readFile(target, 'utf8'), 'turn 2 output')
})

// ---------------------------------------------------------------------------------------------
// Leaks (T23-T24, T26)
// ---------------------------------------------------------------------------------------------

async function makeResources(t) {
  const dir = await tempDir(t)
  const root = path.join(dir, 'resources')
  await fs.mkdir(root, { recursive: true })
  for (const name of ['skills', 'python', 'local-model']) await fs.symlink(path.join(resources, name), path.join(root, name))
  await fs.mkdir(path.join(root, 'bin', `${process.platform}-${process.arch}`), { recursive: true })
  const uv = path.join(root, 'bin', `${process.platform}-${process.arch}`, 'uv')
  const candidates = [path.join(os.homedir(), '.local/bin/uv'), '/opt/homebrew/bin/uv', '/usr/local/bin/uv']
  let linked = false
  for (const candidate of candidates) { if (fsSync.existsSync(candidate)) { await fs.symlink(candidate, uv); linked = true; break } }
  if (!linked) await fs.writeFile(uv, '#!/bin/sh\nexit 1\n', { mode: 0o755 })
  return root
}

test('T23 #1/#24: breaking out of send() aborts the run, and close() awaits the kernel process', async t => {
  const dataDir = await tempDir(t)
  const resDir = await makeResources(t)
  const data = path.join(dataDir, 'data')
  await fs.mkdir(data, { recursive: true })
  // Reuse the prepared skill environment (lock marker matches the pinned requirements).
  const lockDigest = createHash('sha256').update(await fs.readFile(path.join(resources, 'python/requirements.lock'))).digest('hex')
  // Reuse the prepared skill environment the tests run with (venv root = two levels above bin/python).
  const realVenv = path.resolve(path.dirname(path.dirname(PYTHON)))
  if (fsSync.existsSync(path.join(realVenv, 'bin', 'python'))) {
    await fs.mkdir(path.join(data, 'runtime'), { recursive: true })
    await fs.symlink(realVenv, path.join(data, 'runtime/python'))
    await fs.writeFile(path.join(data, 'runtime/python/.sparkaceharness-lock.json'), JSON.stringify({ sha256: lockDigest }))
  }
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: 'working' } }] })}\n\n`)
      const timer = setInterval(() => {
        if (res.writableEnded) return
        res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: '.' } }] })}\n\n`)
      }, 100)
      res.on('close', () => clearInterval(timer))
    })
  })
  t.after(() => modelServer.close())
  const workspace = path.join(dataDir, 'workspace')
  await fs.mkdir(workspace, { recursive: true })
  await fs.writeFile(path.join(data, 'settings.json'), JSON.stringify({
    model: { source: 'custom', baseUrl: `${modelServer.url}/v1`, modelId: 'mock', contextWindow: 8192, outputTokenLimit: 4096 },
    toolMode: 'full', workspace, disabledSkills: [],
  }))
  const engine = await SparkACEHarness.open({ dataDir: data, resourcesDir: resDir })
  const children = () => {
    try {
      return execFileSync('ps', ['-A', '-o', 'pid=,ppid=,comm='], { encoding: 'utf8' }).split('\n')
        .map(line => line.trim().split(/\s+/)).filter(parts => Number(parts[1]) === process.pid && /node|pi/i.test(parts[2] || ''))
        .map(parts => Number(parts[0]))
    } catch { return [] }
  }
  t.after(() => { for (const pid of children()) { try { process.kill(pid, 'SIGKILL') } catch {} } })

  t.after(() => engine.close().catch(() => {}))

  // #1: break out of the event stream -> the run is aborted and cleaned up.
  const conversation = await engine.createConversation({ workspace })
  const run = engine.send({ conversationId: conversation.id, text: 'hello' })
  const first = await run.next()
  assert.equal(first.done, false)
  const activeRun = engine.runs.get(conversation.id)
  assert.ok(activeRun, 'the run is tracked while streaming')
  await run.return()
  const aborted = await waitFor(() => activeRun.controller.signal.aborted, { timeout: 1500 })
  const cleaned = await waitFor(() => !engine.runs.has(conversation.id), { timeout: 1500 })
  assert.equal(aborted, true, 'breaking out of send() must abort the run signal')
  assert.equal(cleaned, true, 'the run must be removed after breaking out of send()')

  // #24: close() mid-turn waits for the kernel child process to exit.
  const second = await engine.createConversation({ workspace })
  const stream = engine.send({ conversationId: second.id, text: 'long task' })
  const iterator = stream[Symbol.asyncIterator]()
  const pump = (async () => { try { while (true) { const { done } = await iterator.next(); if (done) break } } catch {} })()
  const started = await waitFor(() => children().length > 0, { timeout: 8000 })
  assert.equal(started, true, 'the kernel child process should be running mid-turn')
  await engine.close()
  const remaining = children()
  await pump
  assert.deepEqual(remaining, [], 'engine.close() must await the kernel child process before resolving')
})

test('T29 run cap: step/token/time ceilings stop runaway tool loops and report a failure, not success', async t => {
  // Pure verdicts for the step and token ceilings (defaults sit well above every baseline run).
  assert.equal(runLimitExceeded({ steps: 0, tokens: 0 }), null)
  assert.equal(runLimitExceeded({ steps: RUN_LIMITS.steps, tokens: 0 }).kind, 'steps')
  assert.equal(runLimitExceeded({ steps: 1, tokens: RUN_LIMITS.tokens }).kind, 'tokens')
  assert.equal(runLimitError(runLimitExceeded({ steps: RUN_LIMITS.steps, tokens: 0 })).code, 'HARNESS_RUN_LIMIT')
  // Integration: a response that keeps streaming is aborted at the wall-time ceiling and ends as a failure.
  const dataDir = await tempDir(t)
  const resDir = await makeResources(t)
  const data = path.join(dataDir, 'data')
  await fs.mkdir(data, { recursive: true })
  // Reuse the prepared skill environment so the run reaches the model stream instead of failing python setup.
  const lockDigest = createHash('sha256').update(await fs.readFile(path.join(resources, 'python/requirements.lock'))).digest('hex')
  const realVenv = path.resolve(path.dirname(path.dirname(PYTHON)))
  if (fsSync.existsSync(path.join(realVenv, 'bin', 'python'))) {
    await fs.mkdir(path.join(data, 'runtime'), { recursive: true })
    await fs.symlink(realVenv, path.join(data, 'runtime/python'))
    await fs.writeFile(path.join(data, 'runtime/python/.sparkaceharness-lock.json'), JSON.stringify({ sha256: lockDigest }))
  }
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      requests++
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: 'working' } }] })}\n\n`)
      const timer = setInterval(() => {
        if (res.writableEnded) return
        res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: '.' } }] })}\n\n`)
      }, 100)
      res.on('close', () => clearInterval(timer))
    })
  })
  t.after(() => modelServer.close())
  const workspace = path.join(dataDir, 'workspace')
  await fs.mkdir(workspace, { recursive: true })
  await fs.writeFile(path.join(data, 'settings.json'), JSON.stringify({
    model: { source: 'custom', baseUrl: `${modelServer.url}/v1`, modelId: 'mock', contextWindow: 8192, outputTokenLimit: 4096 },
    toolMode: 'full', workspace, disabledSkills: [],
  }))
  const engine = await SparkACEHarness.open({ dataDir: data, resourcesDir: resDir })
  t.after(() => engine.close().catch(() => {}))
  const conversation = await engine.createConversation({ workspace })
  const events = []
  for await (const event of engine.send({ conversationId: conversation.id, text: 'loop forever', limits: { wallMs: 10000 } })) events.push(event)
  assert.ok(requests >= 1, 'the capped run must reach the mocked streaming model endpoint')
  const finished = events.find(event => event.type === 'run.finished')
  assert.ok(finished?.error, 'a capped run must finish with an error, never as success')
  assert.equal(finished.code, 'HARNESS_RUN_LIMIT')
  assert.equal(finished.limit, 'time')
  assert.notEqual(finished.stopped, true, 'a capped run is a failure, not a user stop')
  assert.match(finished.error, /上限/)
})

test('T24 #14/#15: a missing uv rejects instead of hanging, and launchProtocol leaves no ref\'d timers', async t => {
  const dir = await tempDir(t)
  const env = new PythonEnvironment({ root: path.join(dir, 'root'), requirements: path.join(resources, 'python/requirements.lock'), uv: path.join(dir, 'no-such-uv') })
  const outcome = await Promise.race([
    env.prepare().then(() => 'resolved', error => `rejected: ${error.code || error.message}`),
    new Promise(resolve => setTimeout(() => resolve('hung'), 1500)),
  ])
  assert.notEqual(outcome, 'hung', 'PythonEnvironment.prepare() must reject when uv cannot be spawned')

  const timers = () => process.getActiveResourcesInfo().filter(kind => kind === 'Timeout').length
  const before = timers()
  const launched = launchProtocol({ executable: path.join(dir, 'no-such-binary'), args: [], timeoutMs: 600, responseTimeoutMs: 900 })
  const code = await launched.completion
  assert.equal(code, -1)
  const after = timers()
  // A ref'd 600ms watchdog timer would keep the event loop alive.
  assert.ok(after <= before, `launchProtocol leaked ${after - before} ref'd timer(s) on spawn error`)
  await new Promise(resolve => setTimeout(resolve, 800))
})

test('T26 #2/#3/#4/#6: coalesced saves, lightweight list(), released tool entries and bounded OutputTail', async t => {
  // #2/#3: patch the shared fs/promises functions to observe actual disk work.
  const writes = [], reads = []
  const originalWrite = fs.writeFile, originalRead = fs.readFile
  fs.writeFile = async (file, ...rest) => { if (String(file).includes('conversation.json')) writes.push(String(file)); return originalWrite.call(fs, file, ...rest) }
  fs.readFile = async (file, ...rest) => { if (String(file).includes('conversations')) reads.push(String(file)); return originalRead.call(fs, file, ...rest) }
  t.after(() => { fs.writeFile = originalWrite; fs.readFile = originalRead })
  const dir = await tempDir(t)
  const store = new ConversationStore(dir)
  const conversation = await store.create({ workspace: dir })
  writes.length = 0
  conversation.title = 'burst'
  for (let i = 0; i < 200; i++) { conversation.updatedAt = Date.now(); void store.save(conversation) }
  await new Promise(resolve => setTimeout(resolve, 200))
  await store.save(conversation)
  assert.ok(writes.length <= 2, `200 save() calls wrote ${writes.length} times; expected coalescing to <= 2`)
  // list() must use lightweight metadata, not read every full transcript.
  reads.length = 0
  const listed = await store.list()
  assert.equal(listed.length, 1)
  assert.equal(listed[0].id, conversation.id)
  assert.ok(!reads.some(file => file.endsWith('conversation.json')), `list() read full transcripts: ${reads.join(', ')}`)

  // #4: KernelEvents releases tool entries and previous messages' parts.
  const events = new KernelEvents('m0')
  events.apply({ type: 'message_start', message: { role: 'assistant' } })
  for (let i = 0; i < 100; i++) {
    const id = `call-${i}`
    if (i > 0) events.apply({ type: 'message_start', message: { role: 'assistant' } })
    events.apply({ type: 'message_update', assistantMessageEvent: { type: 'toolcall_end', contentIndex: 0, toolCall: { id, name: 'read', arguments: { path: 'a' } } } })
    events.apply({ type: 'message_end', message: { role: 'assistant', content: [{ type: 'toolCall', id, name: 'read', arguments: { path: 'a' } }], stopReason: 'toolUse' } })
    events.apply({ type: 'tool_execution_start', toolCallId: id, toolName: 'read' })
    events.apply({ type: 'tool_execution_end', toolCallId: id, toolName: 'read', isError: false, result: { content: [] } })
  }
  assert.equal(events.tools.size, 0, `tools map retained ${events.tools.size} finished entries`)
  assert.ok(events.parts.size <= 8, `parts map retained ${events.parts.size} entries across messages`)

  // #6: OutputTail stays bounded even for a single huge chunk.
  const tail = new OutputTail()
  tail.push(Buffer.alloc(10 * 1024 * 1024, 0x61))
  assert.ok(tail.size <= 16384, `OutputTail.size ${tail.size} exceeds 16384 after a 10 MB chunk`)
  assert.ok(tail.bytes <= 10 * 1024 * 1024)
})

// ---------------------------------------------------------------------------------------------
// Python-backed: files.plan (T14)
// ---------------------------------------------------------------------------------------------

test('T14 SKL-05: an English "name" column renames in place and preserves the parent directory', async t => {
  const dir = await tempDir(t)
  const root = path.join(dir, 'workspace')
  await fs.mkdir(path.join(root, 'inputs/photos/项目甲'), { recursive: true })
  await fs.writeFile(path.join(root, 'inputs/photos/项目甲/现场一.jpg'), 'jpg')
  const planFile = path.join(dir, 'plan.json')
  const result = await runPython(`import json, sys
sys.path.insert(0, sys.argv[1])
import files
spec = """| path | action | name | reason |
| --- | --- | --- | --- |
| inputs/photos/项目甲/现场一.jpg | rename | 项目甲_20261102_0905.jpg | 按规则重命名 |
"""
print(json.dumps(files.plan(sys.argv[2], spec, sys.argv[3]), ensure_ascii=False))
`, { args: [path.join(resources, 'skills/edge-files/scripts'), root, planFile] })
  const plan = JSON.parse(await fs.readFile(planFile, 'utf8'))
  assert.equal(plan.actions[0].target, 'inputs/photos/项目甲/项目甲_20261102_0905.jpg')
  assert.deepEqual(result.changes, ['Rename inputs/photos/项目甲/现场一.jpg → inputs/photos/项目甲/项目甲_20261102_0905.jpg'])
})
