import test from 'node:test'
import assert from 'node:assert/strict'
import os from 'node:os'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { applyEvent, emptyTranscript, validateSettings } from '../src/index.js'
import { loadSkillCatalog, skillMetadata } from '../src/skills/catalog.js'
import { openSkillBridge } from '../src/skills/bridge.js'
import { routeEdgeSkills } from '../src/policy/skill-routing.js'
import { requestFiles, stateCard, taskState, workspaceFiles } from '../src/policy/task-coach.js'
import { extractDates, spreadsheetArithmeticProblem, ungroundedDateProblem } from '../src/policy/delivery-check.js'
import { ATTACHMENTS } from '../src/policy/prompts.js'
import { AsyncQueue } from '../src/engine/queue.js'
import { noticeText, toolPreview } from '../src/locale.js'

const resources = fileURLToPath(new URL('../../../resources/', import.meta.url))

test('transcript rebuilds streamed parts and closes them when the run ends', () => {
  const state = emptyTranscript()
  applyEvent(state, { type: 'message.user', messageId: 'u', text: '你好' })
  applyEvent(state, { type: 'run.started', runId: 'r' })
  applyEvent(state, { type: 'part.snapshot', messageId: 'a', part: { id: 'p2', type: 'tool', name: 'read', order: 2, revision: 1, status: 'running', input: '{}' } })
  applyEvent(state, { type: 'part.snapshot', messageId: 'a', part: { id: 'p1', type: 'text', order: 1, revision: 1, status: 'running', text: '正在' } })
  applyEvent(state, { type: 'part.delta', messageId: 'a', partId: 'p1', text: '读取', revision: 2 })
  applyEvent(state, { type: 'run.finished', runId: 'r', error: '已停止' })
  const [, reply] = state.messages
  assert.deepEqual(reply.parts.map(part => part.id), ['p1', 'p2'])
  assert.equal(reply.parts[0].text, '正在读取')
  assert.deepEqual(reply.parts.map(part => part.status), ['failed', 'failed'])
  assert.equal(state.run, null)
  assert.equal(state.error.message, '已停止')
})

test('settings are validated, never patched up', () => {
  const base = { model: { source: 'local', id: 'spark-x2.6-1.7b' }, toolMode: 'auto', workspace: path.resolve('/work'), disabledSkills: ['edge-word'] }
  assert.deepEqual(validateSettings(base), base)
  assert.equal(validateSettings({ ...base, language: 'zh-CN' }).language, 'zh-CN')
  assert.throws(() => validateSettings({ ...base, language: 'invalid' }))
  assert.throws(() => validateSettings({ ...base, disabledSkills: 'edge-word' }))
  assert.deepEqual(validateSettings({ ...base, developerMode: false }), base)
  assert.throws(() => validateSettings({ ...base, toolMode: 'yolo' }))
  assert.throws(() => validateSettings({ ...base, workspace: 'relative' }))
  assert.throws(() => validateSettings({ ...base, model: { source: 'custom', baseUrl: 'http://127.0.0.1:8080/v1', modelId: 'm', contextWindow: 4096, outputTokenLimit: 4096 } }))
})

test('SKILL.md metadata carries routing declarations', () => {
  const metadata = skillMetadata('---\nname: demo\ndescription: d\nmetadata:\n  sparkaceharness-executor: operations.json\n  sparkaceharness-route-inputs: ".xlsx .CSV"\n---\n# Demo')
  assert.equal(metadata.executor, 'operations.json')
  assert.deepEqual(metadata.route.inputs, ['.xlsx', '.csv'])
  assert.throws(() => skillMetadata('# no frontmatter'))
})

test('bundled skills load with one tool per structured operation', async () => {
  const catalog = await loadSkillCatalog(path.join(resources, 'skills'))
  assert.deepEqual(catalog.skills.map(skill => skill.id), ['edge-evidence', 'edge-files', 'edge-tables', 'edge-word', 'edge-workbook'])
  const operations = catalog.tools.filter(tool => tool._meta)
  assert.ok(operations.length >= 10)
  assert.equal(new Set(catalog.tools.map(tool => tool.name)).size, catalog.tools.length)
  assert.match(catalog.prompt, /<Skills>/)
  assert.doesNotMatch(JSON.stringify([catalog.prompt, operations]), /\p{Script=Han}/u)
  const routed = routeEdgeSkills({ text: '汇总 销售.xlsx 各区域金额', files: ['销售.xlsx'], profiles: catalog.skills.map(skill => ({ name: skill.id, route: skill.route })) })
  assert.ok(routed.includes('edge-tables'))
})

test('Chinese and English tasks preload each built-in skill', async () => {
  const { skills } = await loadSkillCatalog(path.join(resources, 'skills'))
  const profiles = skills.map(skill => ({ name: skill.id, route: skill.route }))
  const cases = [
    ['edge-evidence', '根据政策原文引用出处', 'Cite the original policy'],
    ['edge-files', '清理临时文件并批量改名', 'Clean up temporary files and rename them'],
    ['edge-tables', '汇总各地区金额', 'Summarize amounts by region'],
    ['edge-word', '起草会议纪要', 'Draft meeting minutes'],
    ['edge-workbook', '调整工作簿的列宽和公式', 'Adjust formulas in the workbook'],
  ]
  for (const [skill, chinese, english] of cases) {
    assert.equal(routeEdgeSkills({ profiles, text: chinese })[0], skill)
    assert.equal(routeEdgeSkills({ profiles, text: english })[0], skill)
  }
  const mixed = '核对 Excel 台账，查清 worksheet 里的金额'
  const legacyProfiles = profiles.map(({ name, route: { englishWords, ...route } }) => ({ name, route }))
  assert.deepEqual(routeEdgeSkills({ profiles, text: mixed }), routeEdgeSkills({ profiles: legacyProfiles, text: mixed }))
  assert.ok(routeEdgeSkills({ profiles, text: 'Draft a report from 销售.csv' }).includes('edge-word'))
  assert.ok(!routeEdgeSkills({ profiles, text: 'Remember the cached value' }).includes('edge-files'))
  assert.equal(routeEdgeSkills({ profiles, text: 'Use the spreadsheet skill to calculate totals from sales.csv', files: ['sales.csv'] })[0], 'edge-tables')
  for (const text of ['Update the SOPs', 'Edit the sheets']) {
    assert.deepEqual(routeEdgeSkills({ profiles, text }), routeEdgeSkills({ profiles: legacyProfiles, text }))
  }
  const custom = { name: 'custom-skill', route: { words: ['sheet'] } }
  assert.ok(routeEdgeSkills({ profiles: [...profiles, custom], text: 'Check this spreadsheet' }).includes(custom.name))
})

test('task coach tracks attachment paths and preserves the user goal', async () => {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), 'sah-attachments-'))
  const attachment = '销售明细.csv'
  try {
    await fs.writeFile(path.join(workspace, attachment), 'region,amount\nEast,42\n')
    const request = '汇总数据并交付 report.xlsx'
    const full = request + ATTACHMENTS + attachment
    const files = requestFiles(full, workspace)
    assert.deepEqual(files, { inputs: [attachment], deliverables: ['report.xlsx'] })
    const state = taskState({ request: full, start: files, messages: [], cwd: workspace })
    assert.equal(state.goal, request + ' ' + ATTACHMENTS.trim() + ' ' + attachment)
    assert.deepEqual(state.inputs, [{ file: attachment, seen: false }])
  } finally { await fs.rm(workspace, { recursive: true }) }
})

test('skill bridge serves list, load and read_resource to the token holder only', async () => {
  const catalog = await loadSkillCatalog(path.join(resources, 'skills'))
  const controller = new AbortController()
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), 'sah-'))
  const bridge = await openSkillBridge({ catalog, runtimeDirectory: path.join(resources, 'python'), python: 'python3', environment: process.env, workspace, toolMode: 'auto', signal: controller.signal, authorize: async () => {} })
  const call = async (name, args, token = bridge.token) => {
    const response = await fetch(bridge.url, { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } }) })
    return response.status === 200 ? (await response.json()).result : response.status
  }
  try {
    assert.equal(await call('list', {}, 'wrong'), 403)
    const listed = JSON.parse((await call('list', {})).content[0].text)
    assert.equal(listed.length, catalog.skills.length)
    const searched = JSON.parse((await call('list', { query: '签认、生效、更正' })).content[0].text)
    assert.deepEqual(searched.map(skill => skill.id), ['edge-evidence'])
    const loaded = JSON.parse((await call('load', { id: 'edge-tables' })).content[0].text)
    assert.ok(Object.values(loaded.operations).every(item => item.tool.startsWith('skills_op_')))
    assert.doesNotMatch(JSON.stringify(loaded), /\p{Script=Han}/u)
    assert.match(loaded.markdown, /sparkaceharness-executor: operations\.json/)
    const page = JSON.parse((await call('read_resource', { id: 'edge-tables', path: 'SKILL.md', limit: 20 })).content[0].text)
    assert.equal(page.text.length, 20)
    assert.equal((await call('read_resource', { id: 'edge-tables', path: '../../package.json' })).isError, true)
    assert.equal((await call('load', { id: 'missing' })).isError, true)
  } finally { controller.abort(); await bridge.close(); await fs.rm(workspace, { recursive: true }) }
})

test('host diagnostics translate without translating third-party tool output', () => {
  assert.equal(noticeText('允许调用 MCP 服务 files 的工具 read？', 'en'), 'Allow tool read on MCP server files?')
  assert.equal(toolPreview('The user denied this tool call.', 'bash', 'zh-CN'), '用户拒绝了本次工具调用')
  assert.equal(toolPreview('The user denied this tool call.', 'mcp__files__read', 'zh-CN'), 'The user denied this tool call.')
})

test('async queue delivers in order and ends', async () => {
  const queue = new AsyncQueue()
  queue.push(1); setTimeout(() => { queue.push(2); queue.end() }, 5)
  const seen = []
  for await (const item of queue) seen.push(item)
  assert.deepEqual(seen, [1, 2])
})

test('task coach surfaces compact workspace source files when user omits filenames', async () => {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkaceharness-coach-ws-'))
  try {
    await fs.mkdir(path.join(workspace, 'inputs', '模板'), { recursive: true })
    await fs.mkdir(path.join(workspace, 'output'), { recursive: true })
    await fs.writeFile(path.join(workspace, 'inputs', 'brief.pptx'), 'x')
    await fs.writeFile(path.join(workspace, 'inputs', '模板', 'outline.docx'), 'x')
    await fs.writeFile(path.join(workspace, 'output', 'draft.docx'), 'x')
    const start = { ...requestFiles('请整理成一页汇报提纲', workspace), files: workspaceFiles(workspace), at: Date.now() }
    const card = stateCard(taskState({ request: '请整理成一页汇报提纲', start, messages: [], cwd: workspace }))
    assert.match(card, /inputs\/brief\.pptx/)
    assert.match(card, /inputs\/模板\/outline\.docx/)
    assert.doesNotMatch(card, /output\/draft\.docx/)
  } finally { await fs.rm(workspace, { recursive: true, force: true }) }
})

test('delivery check flags ungrounded dates while allowing source dates, year+month-day combinations, and today', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkaceharness-dates-'))
  try {
    const sources = extractDates('Meeting on 2026-11-10. Deadline 18:00 on 12 November, review on 11月16日.')
    assert.ok(sources.full.has('2026-11-10'))
    assert.ok(sources.monthDays.has('11-12'))
    assert.ok(sources.monthDays.has('11-16'))
    const okFile = path.join(dir, 'ok.md')
    await fs.writeFile(okFile, 'Deadline: 2026-11-12, follow-up: 2026-11-16, compiled: 2026-12-17')
    assert.equal(ungroundedDateProblem(okFile, sources, new Date('2026-12-17T12:00:00Z')), null)
    const badFile = path.join(dir, 'bad.md')
    await fs.writeFile(badFile, 'Deadline: 2026-12-12')
    assert.match(ungroundedDateProblem(badFile, sources, new Date('2026-12-17T12:00:00Z')), /2026-12-12/)
  } finally { await fs.rm(dir, { recursive: true, force: true }) }
})

test('pptx inputs route to edge-evidence', async () => {
  const catalog = await loadSkillCatalog(path.join(resources, 'skills'))
  const profiles = catalog.skills.map(skill => ({ name: skill.id, route: skill.route }))
  assert.ok(routeEdgeSkills({ text: '请整理这份简报', files: ['阶段简报.pptx'], profiles }).includes('edge-evidence'))
  assert.ok(routeEdgeSkills({ text: '请整理photos下6张图片的名称', files: ['图片登记.xlsx'], profiles }).includes('edge-files'))
})

test('task coach folds bulky leaf folders while keeping key workspace files visible', async () => {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkaceharness-coach-fold-'))
  try {
    await fs.mkdir(path.join(workspace, 'inputs', 'temp-data'), { recursive: true })
    await fs.writeFile(path.join(workspace, 'inputs', 'rules.pdf'), 'x')
    await fs.writeFile(path.join(workspace, 'inputs', 'register.xlsx'), 'x')
    for (let i = 1; i <= 12; i++) await fs.writeFile(path.join(workspace, 'inputs', 'temp-data', `f${i}.tmp`), 'x')
    const start = { ...requestFiles('请检查temp-data里的文件并按规则和登记表做预览', workspace), files: workspaceFiles(workspace), at: Date.now() }
    const card = stateCard(taskState({ request: '请检查temp-data里的文件并按规则和登记表做预览', start, messages: [], cwd: workspace }))
    assert.match(card, /inputs\/rules\.pdf/)
    assert.match(card, /inputs\/register\.xlsx/)
    assert.match(card, /inputs\/temp-data\/ \(12 files\)/)
  } finally { await fs.rm(workspace, { recursive: true, force: true }) }
})

test('casual chat in a populated workspace neither projects unread files nor preloads office skills', async () => {
  const { skills } = await loadSkillCatalog(path.join(resources, 'skills'))
  const profiles = skills.map(skill => ({ name: skill.id, route: skill.route }))
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkaceharness-casual-chat-'))
  try {
    await fs.mkdir(path.join(workspace, 'inputs'), { recursive: true })
    await fs.writeFile(path.join(workspace, 'inputs', 'rules.docx'), 'x')
    await fs.writeFile(path.join(workspace, 'inputs', 'ledger.xlsx'), 'x')
    await fs.writeFile(path.join(workspace, 'inputs', 'deck.pptx'), 'x')
    const start = { ...requestFiles('你好', workspace), files: workspaceFiles(workspace), at: Date.now() }
    assert.equal(stateCard(taskState({ request: '你好', start, messages: [], cwd: workspace })), null)
    assert.equal(stateCard(taskState({ request: '解释一下什么是端云非对称', start, messages: [], cwd: workspace })), null)
    assert.deepEqual(routeEdgeSkills({ text: '你好', files: [], workspaceFiles: ['rules.docx', 'ledger.xlsx', 'deck.pptx'], profiles }), [])
    assert.ok(routeEdgeSkills({ text: '把目录里的资料整理成汇报', files: [], workspaceFiles: ['rules.docx', 'ledger.xlsx', 'deck.pptx'], profiles }).length > 0)
  } finally { await fs.rm(workspace, { recursive: true, force: true }) }
})
