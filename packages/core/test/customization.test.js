import test from 'node:test'
import assert from 'node:assert/strict'
import os from 'node:os'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { applyEvent, emptyTranscript } from '../src/index.js'
import { McpServers, validateMcpServer } from '../src/mcp/servers.js'
import { SkillLibrary } from '../src/skills/library.js'
import { loadSkills, skillCatalog } from '../src/skills/catalog.js'
import { Instructions } from '../src/instructions/instructions.js'
import { PromptTemplates } from '../src/instructions/templates.js'
import { userResources } from '../src/harness/kernel.js'
import { contextUsage } from '../../web/src/components/composer/context-usage.js'

const resources = fileURLToPath(new URL('../../../resources/', import.meta.url))
const scratch = () => fs.mkdtemp(path.join(os.tmpdir(), 'sparkaceharness-test-'))

test('MCP servers keep the shared mcpServers format and default to direct exposure', async () => {
  const root = await scratch(), servers = new McpServers({ directory: path.join(root, 'mcp') })
  assert.equal(await servers.forRun(), null)
  await servers.save('files', { command: 'npx', args: ['-y', 'server'], env: { TOKEN: 'x' } })
  await servers.save('docs', { url: 'https://example.com/mcp', headers: { Authorization: 'Bearer y' }, exposure: 'deferred' })
  assert.deepEqual(JSON.parse(await fs.readFile(servers.file, 'utf8')).mcpServers.files, { command: 'npx', args: ['-y', 'server'], env: { TOKEN: 'x' }, exposure: 'direct' })
  await servers.save('documents', { url: 'https://example.com/mcp' }, 'docs')
  assert.deepEqual((await servers.list()).map(server => server.name), ['files', 'documents'])
  await servers.setEnabled('files', false)
  assert.equal((await servers.list())[0].enabled, false)
  const run = await servers.forRun()
  assert.deepEqual(JSON.parse(await fs.readFile(run.auth, 'utf8')), {})
  await servers.setEnabled('documents', false)
  assert.equal(await servers.forRun(), null)
  await servers.remove('files')
  assert.deepEqual((await servers.list()).map(server => server.name), ['documents'])
  assert.throws(() => validateMcpServer('bad name', { command: 'x' }), /服务名/)
  assert.throws(() => validateMcpServer('a', { command: 'x', url: 'https://x' }), /其中一项/)
  assert.throws(() => validateMcpServer('a', { url: 'https://x', type: 'sse' }), /SSE/)
  assert.throws(() => validateMcpServer('a', { url: 'ftp://x' }), /http/)
  assert.throws(() => validateMcpServer('a', { command: 'x', exposure: 'always' }), /exposure/)
})

test('user skills join the built-in catalog under their own names', async () => {
  const root = await scratch()
  const builtin = await loadSkills(path.join(resources, 'skills'), 'builtin')
  const library = new SkillLibrary({ directory: path.join(root, 'skills'), reserved: async () => builtin.map(skill => skill.id) })
  assert.deepEqual(await library.list(), [])
  await library.create({ name: 'weekly-report', description: '整理周报。用户要写周报时使用。', instructions: '先读记录，再生成 Word。' })
  await assert.rejects(library.create({ name: 'weekly-report', description: 'x', instructions: 'y' }), /已有/)
  await assert.rejects(library.create({ name: 'edge-tables', description: 'x', instructions: 'y' }), /内置技能/)
  await assert.rejects(library.create({ name: 'Bad_Name', description: 'x', instructions: 'y' }), /小写/)
  const source = path.join(root, 'shared', 'meeting-notes')
  await fs.mkdir(path.join(source, 'scripts'), { recursive: true })
  await fs.writeFile(path.join(source, 'SKILL.md'), '---\nname: meeting-notes\ndescription: 把会议录音稿整理成纪要。\n---\n\n运行 scripts/clean.py。\n')
  await fs.writeFile(path.join(source, 'scripts', 'clean.py'), 'print(1)\n')
  assert.equal(await library.install(source), 'meeting-notes')
  const mine = await library.list()
  assert.deepEqual(mine.map(skill => [skill.id, skill.source]), [['meeting-notes', 'user'], ['weekly-report', 'user']])
  await fs.stat(path.join(root, 'skills', 'meeting-notes', 'scripts', 'clean.py'))
  const catalog = skillCatalog([...builtin, ...mine])
  assert.ok(catalog.skills.some(skill => skill.id === 'weekly-report'))
  assert.match(catalog.prompt, /meeting-notes/)
  await library.remove('weekly-report')
  assert.deepEqual((await library.list()).map(skill => skill.id), ['meeting-notes'])
  assert.throws(() => skillCatalog([...builtin, { ...builtin[0], source: 'user' }]), /重名/)
})

test('instructions and prompt templates are plain files the kernel reads', async () => {
  const root = await scratch()
  const instructions = new Instructions({ file: path.join(root, 'AGENTS.md') })
  assert.equal(await instructions.get(), '')
  assert.equal(await instructions.save('金额保留两位小数\n\n'), '金额保留两位小数\n')
  assert.equal(await instructions.save('  '), '')
  const templates = new PromptTemplates({ directory: path.join(root, 'prompts') })
  assert.equal(await templates.forRun(), null)
  await templates.save({ name: 'weekly', description: '写周报', argumentHint: '[文件]', body: '读取 ${1:-记录.xlsx}，写周报。' })
  assert.equal(await fs.readFile(path.join(root, 'prompts', 'weekly.md'), 'utf8'), '---\ndescription: 写周报\nargument-hint: "[文件]"\n---\n读取 ${1:-记录.xlsx}，写周报。\n')
  await templates.save({ name: 'report', body: '写报告' }, 'weekly')
  assert.deepEqual(await templates.list(), [{ name: 'report', description: '写报告', argumentHint: '', body: '写报告' }])
  assert.equal(await templates.forRun(), templates.directory)
  await assert.rejects(templates.save({ name: '../x', body: 'y' }), /命令名/)
})

test('a run without user resources starts the kernel without MCP; configured ones are placed in its agent directory', async () => {
  const root = await scratch(), agent = path.join(root, 'conversation')
  await fs.mkdir(agent)
  assert.deepEqual(await userResources(agent, {}), { args: ['--no-mcp'], tools: [] })
  const servers = new McpServers({ directory: path.join(root, 'mcp') })
  await servers.save('files', { command: 'npx' })
  const { args, tools } = await userResources(agent, { mcp: await servers.forRun(), instructions: '用中文回答', promptTemplates: path.join(root, 'prompts') })
  assert.deepEqual(args, ['--extension', 'builtin:mcp', '--extension', 'builtin:codemode', '--extension', 'builtin:tool-search', '--prompt-template', path.join(root, 'prompts')])
  // Direct servers need neither codemode nor tool_search; a deferred server brings tool_search.
  assert.deepEqual(tools, ['mcp__*', 'list_mcp_resources', 'list_mcp_resource_templates', 'read_mcp_resource'])
  assert.equal(await fs.readFile(path.join(agent, 'AGENTS.md'), 'utf8'), '用中文回答')
  await servers.save('docs', { url: 'https://example.com/mcp', exposure: 'deferred' })
  assert.ok((await userResources(agent, { mcp: await servers.forRun() })).tools.includes('tool_search'))
  // OAuth credentials are one file shared by every run: a token the kernel refreshes reaches all of them.
  await fs.writeFile(path.join(agent, 'mcp-auth.json'), '{"token":1}')
  assert.equal(await fs.readFile(servers.authFile, 'utf8'), '{"token":1}')
  assert.deepEqual((await userResources(agent, {})).args, ['--no-mcp'])
  await assert.rejects(fs.stat(path.join(agent, 'AGENTS.md')), { code: 'ENOENT' })
  await assert.rejects(fs.stat(path.join(agent, 'mcp.json')), { code: 'ENOENT' })
})

test('the transcript keeps the model of the latest run and when that run started and ended', () => {
  const state = emptyTranscript()
  applyEvent(state, { type: 'run.started', runId: 'r' }, 1000)
  applyEvent(state, { type: 'run.model', model: { id: 'm', name: 'M', contextWindow: 4096 } })
  applyEvent(state, { type: 'run.finished', runId: 'r' }, 4000)
  assert.deepEqual(state.model, { id: 'm', name: 'M', contextWindow: 4096 })
  assert.deepEqual(state.lastRun, { startedAt: 1000, finishedAt: 4000 })
})

test('context usage keeps the measured window when the next turn switches models', () => {
  const chat = emptyTranscript()
  const reply = messageId => applyEvent(chat, { type: 'message.usage', messageId, usage: { inputTokens: 2000, outputTokens: 48, totalTokens: 2048 } })
  applyEvent(chat, { type: 'run.model', model: { id: 'first', contextWindow: 8192 } })
  reply('first-reply')
  applyEvent(chat, { type: 'message.user', messageId: 'next', text: '继续' })
  applyEvent(chat, { type: 'run.model', model: { id: 'second', contextWindow: 4096 } })
  assert.equal(contextUsage(chat).percent, 25)
  delete chat.messages[0].usage.contextWindow // Older transcripts have no per-reply capacity.
  assert.equal(contextUsage(chat).percent, null)
  reply('second-reply')
  assert.equal(contextUsage(chat).percent, 50)
})

test('auto mode lets skills read and write ordinary workspace files by absolute path, and asks for anything else', async () => {
  const { approveTool } = await import('../src/harness/tool-approval.js')
  const workspace = await fs.realpath(await scratch())
  await fs.writeFile(path.join(workspace, '销售.csv'), 'a,b\n')
  const check = (name, target) => approveTool({ mode: 'auto', name, input: { path: target }, workspace })
  assert.equal(await check('read', path.join(workspace, '销售.csv')), true)
  assert.equal(await check('write', path.join(workspace, 'output', '汇总.xlsx')), true)
  assert.equal(await check('grep', workspace), true)
  await fs.writeFile(path.join(workspace, '.env'), 'TOKEN=x')
  assert.equal(await check('grep', workspace), false)
  assert.equal(await check('read', path.join(os.homedir(), '.ssh', 'id_rsa')), false)
  assert.equal(await check('write', path.join(path.dirname(workspace), 'outside.xlsx')), false)
})
