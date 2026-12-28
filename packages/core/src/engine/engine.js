import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { AgentKernel } from '../harness/kernel.js'
import { createEdgeModelGateway } from '../model/edge-model-gateway.js'
import { LocalModelService } from '../model/local-model-service.js'
import { ModelStorage } from '../model/model-storage.js'
import { LlamaRuntime } from '../model/llama-runtime.js'
import { loadSkills, skillCatalog, structuredSkillGuide } from '../skills/catalog.js'
import { builtinSkillChinese } from '../skills/display.js'
import { SkillLibrary } from '../skills/library.js'
import { McpServers } from '../mcp/servers.js'
import { Instructions } from '../instructions/instructions.js'
import { PromptTemplates } from '../instructions/templates.js'
import { openSkillBridge } from '../skills/bridge.js'
import { PythonEnvironment } from '../skills/python-env.js'
import { routeEdgeSkills, workspaceFileNames } from '../policy/skill-routing.js'
import { kernelTokenScale } from '../policy/context-budget.js'
import { questionDecision } from '../policy/questions.js'
import { ATTACHMENTS, systemPrompt } from '../policy/prompts.js'
import { ConversationStore, readJson, writeJson } from './store.js'
import { KnowledgeService } from '../knowledge/service.js'
import { applyEvent } from './transcript.js'
import { AsyncQueue } from './queue.js'
import { resolveResources } from './resources.js'

export const TOOL_MODES = ['confirm', 'auto', 'full']
const SAMPLING_KEYS = ['temperature', 'topP', 'topK', 'presencePenalty']
const DEFAULT_SETTINGS = Object.freeze({ model: { source: 'local', id: 'spark-x2.6-1.7b' }, toolMode: 'auto', workspace: path.join(os.homedir(), 'SparkACEHarness'), disabledSkills: [] })
// Durable transcript writes while streaming; every run boundary is written at once.
const SAVE_EVERY_MS = 1000
// A run-level ceiling for endless tool loops that keep making progress (and therefore never trip the
// idle/response watchdogs). Defaults sit above the 60-run OfficeBench baseline maxima (35 tool calls,
// 600 s per turn, ~437K cumulative tokens) and the local smoke's longest legitimate run (23.4 min,
// 26 steps, 221K tokens), while stopping a 10-hour loop: 30 min wall, 60 model steps, 1.5M cumulative
// input+output tokens. A capped run ends as a failed run, never as success.
export const RUN_LIMITS = Object.freeze({ wallMs: 30 * 60 * 1000, steps: 60, tokens: 1_500_000 })
export function runLimitExceeded({ steps = 0, tokens = 0 }, limits = RUN_LIMITS) {
  if (steps >= limits.steps) return { kind: 'steps', message: `运行步数达到上限（${limits.steps} 步），本轮已停止` }
  if (tokens >= limits.tokens) return { kind: 'tokens', message: `运行 token 用量达到上限（${limits.tokens} tokens），本轮已停止` }
  return null
}
export function runLimitError(verdict) {
  const error = new Error(verdict.message)
  error.code = 'HARNESS_RUN_LIMIT'
  error.limit = verdict.kind
  return error
}

export function validateSettings(value) {
  const { model, toolMode, workspace, disabledSkills, language } = value
  if (language !== undefined && language !== 'en' && language !== 'zh-CN') throw new Error('Invalid interface language')
  if (!Array.isArray(disabledSkills) || disabledSkills.some(id => typeof id !== 'string')) throw new Error('disabledSkills 必须是技能 ID 列表')
  if (!TOOL_MODES.includes(toolMode)) throw new Error(`toolMode 必须是 ${TOOL_MODES.join(' / ')}`)
  if (typeof workspace !== 'string' || !path.isAbsolute(workspace)) throw new Error('默认工作目录必须是绝对路径')
  if (model?.source === 'local') { if (typeof model.id !== 'string') throw new Error('请选择本地模型') }
  else if (model?.source === 'custom') {
    new URL(model.baseUrl)
    for (const key of ['contextWindow', 'outputTokenLimit']) if (!Number.isSafeInteger(model[key]) || model[key] <= 0) throw new Error(`${key} 必须为正整数`)
    if (model.outputTokenLimit >= model.contextWindow) throw new Error('最大输出必须小于上下文窗口')
    if (typeof model.modelId !== 'string' || !model.modelId.trim()) throw new Error('请填写模型 ID')
    if (model.sampling !== undefined && (typeof model.sampling !== 'object' || Object.entries(model.sampling).some(([key, value]) => !SAMPLING_KEYS.includes(key) || typeof value !== 'number'))) throw new Error(`sampling 只接受数值的 ${SAMPLING_KEYS.join(' / ')}`)
  } else throw new Error('model.source 必须是 local 或 custom')
  return { model: structuredClone(model), toolMode, workspace, disabledSkills: [...new Set(disabledSkills)], ...(language && { language }) }
}

/**
 * One SparkACEHarness installation under `dataDir`: settings, local models, conversations, and what
 * the user adds to the agent — skills (skills/), MCP servers (mcp/), standing instructions (AGENTS.md)
 * and prompt templates (prompts/). `send()` runs one user turn and yields its events; the web UI is
 * a thin client of this class.
 */
export class SparkACEHarness {
  static async open({ dataDir, resourcesDir, onModelsChange = () => {} }) {
    const resources = await resolveResources(resourcesDir)
    const engine = new SparkACEHarness({ dataDir, resources, onModelsChange })
    await engine.initialize()
    return engine
  }
  constructor({ dataDir, resources, onModelsChange }) {
    Object.assign(this, { dataDir, resources })
    this.settingsFile = path.join(dataDir, 'settings.json')
    this.conversations = new ConversationStore(dataDir)
    this.python = new PythonEnvironment({ root: path.join(dataDir, 'runtime'), requirements: path.join(resources.pythonRuntime, 'requirements.lock'), uv: resources.uv })
    this.knowledge = new KnowledgeService(this)
    this.harness = new AgentKernel()
    this.mcp = new McpServers({ directory: path.join(dataDir, 'mcp') })
    this.skillLibrary = new SkillLibrary({ directory: path.join(dataDir, 'skills'), reserved: async () => this.builtinSkills.map(skill => skill.id) })
    this.instructions = new Instructions({ file: path.join(dataDir, 'AGENTS.md') })
    this.templates = new PromptTemplates({ directory: path.join(dataDir, 'prompts') })
    this.runs = new Map(); this.interactions = new Map()
    const localModelsFile = path.join(dataDir, 'local-models.json')
    const modelRoot = path.resolve(dataDir, 'local-model')
    const storage = ['win32', 'darwin'].includes(process.platform) ? new ModelStorage(modelRoot) : null
    this.models = new LocalModelService({ root: modelRoot, storage, catalog: resources.catalog, onChange: onModelsChange,
      runtime: new LlamaRuntime({ directory: resources.llamaDirectory, root: path.join(modelRoot, 'process'), pin: resources.llamaPin }),
      settings: { read: () => readJson(localModelsFile, {}), write: value => writeJson(localModelsFile, value) } })
  }
  async initialize() {
    await fs.mkdir(this.dataDir, { recursive: true, mode: 0o700 })
    this.builtinSkills = await loadSkills(this.resources.skills, 'builtin')
    this.current = validateSettings({ ...DEFAULT_SETTINGS, ...await readJson(this.settingsFile, {}) })
    await this.catalog()
    await this.models.initialize()
    await this.knowledge.initialize()
  }
  /**
   * Prepares the skill Python environment in the background, so the first task does not wait for it.
   * A failure is kept for `pythonState()`; the next run prepares again and reports it.
   */
  warmUp() {
    this.pythonStatus = { state: 'preparing', detail: '' }
    void this.python.prepare({ onProgress: detail => { this.pythonStatus = { state: 'preparing', detail } } })
      .then(() => { this.pythonStatus = { state: 'ready' } }, error => { this.pythonStatus = { state: 'failed', detail: error.message } })
  }
  /** The skills a run sees: built-in and user skills, minus the ones turned off in settings. */
  async catalog() {
    return skillCatalog([...this.builtinSkills, ...await this.skillLibrary.list()].filter(skill => !this.current.disabledSkills.includes(skill.id)))
  }
  settings() { return structuredClone(this.current) }
  async updateSettings(patch) {
    const save = (this.settingsWrite ?? Promise.resolve()).then(async () => {
      const next = validateSettings({ ...this.current, ...patch })
      await writeJson(this.settingsFile, next)
      this.current = next
      return this.settings()
    })
    this.settingsWrite = save.catch(() => {})
    return save
  }
  /** Downloads (or reuses, or imports `from`) a catalog model, enables it with this machine's recommended settings and makes it current. */
  async installModel(id, { from } = {}) {
    const state = (await this.models.state()).models.find(model => model.id === id)
    if (!state) throw new Error('没有这个模型：' + id)
    if (!state.installed) {
      await (from ? this.models.importFile(id, from) : state.reusable ? this.models.reuse(id) : this.models.download(id))
      const error = this.models.errors.get(id)
      if (error) throw new Error(error)
    }
    if (!state.settings) await this.models.configure(id, state.recommended)
    return this.updateSettings({ model: { source: 'local', id } })
  }
  /** Every skill with where it comes from and whether runs use it. */
  async skills() {
    const all = [...this.builtinSkills, ...await this.skillLibrary.list()]
    skillCatalog(all)
    return all.map(({ id, displayName, description, version, route, source, directory, contract }) => ({ id, name: displayName, description, version, route, source, directory, enabled: !this.current.disabledSkills.includes(id),
      ...(source === 'builtin' && builtinSkillChinese[id] && { chinese: builtinSkillChinese[id] }),
      operations: contract ? Object.entries(contract.operations).map(([name, operation]) => ({ name, description: operation.description })) : [] }))
  }
  async setSkillEnabled(id, enabled) {
    if (!(await this.skills()).some(skill => skill.id === id)) throw new Error('没有这个技能：' + id)
    const disabled = this.current.disabledSkills.filter(item => item !== id)
    return this.updateSettings({ disabledSkills: enabled ? disabled : [...disabled, id] })
  }
  async installSkill(source) { const id = await this.skillLibrary.install(source); await this.catalog(); return id }
  async createSkill(skill) { return this.skillLibrary.create(skill) }
  async removeSkill(id) {
    await this.skillLibrary.remove(id)
    if (this.current.disabledSkills.includes(id)) await this.updateSettings({ disabledSkills: this.current.disabledSkills.filter(item => item !== id) })
  }

  async createConversation({ workspace = this.current.workspace } = {}) {
    if (!path.isAbsolute(workspace)) throw new Error('工作目录必须是绝对路径')
    await fs.mkdir(workspace, { recursive: true })
    return this.conversations.create({ workspace: await fs.realpath(workspace) })
  }

  async renameConversation(id, title) {
    const value = typeof title === 'string' ? title.replace(/\s+/g, ' ').trim() : ''
    if (!value || value.length > 80) throw new Error('标题需要 1 到 80 个字符')
    // A running turn saves its in-memory copy; the new title must be in it, or the next save undoes it.
    const run = this.runs.get(id)
    if (run) { run.conversation.title = value; await this.conversations.save(run.conversation) }
    else await this.conversations.rename(id, value)
  }

  /** The profile of the configured model, served through the edge gateway for this run. */
  endpoint() {
    const model = this.current.model
    if (model.source === 'local') return this.models.endpoint(model.id)
    return { modelId: model.modelId, modelName: model.modelId, baseUrl: model.baseUrl, providerKey: model.apiKey || 'local', contextWindow: model.contextWindow, outputTokenLimit: model.outputTokenLimit, sampling: model.sampling }
  }

  /** Copies attached files into the workspace root (never overwriting) and returns their names there. */
  async attach(workspace, files) {
    const names = []
    for (const source of files) {
      const parsed = path.parse(source)
      let name = parsed.base, index = 1
      while (await fs.stat(path.join(workspace, name)).then(() => true, error => { if (error.code === 'ENOENT') return false; throw error })) name = `${parsed.name} (${index++})${parsed.ext}`
      await fs.copyFile(source, path.join(workspace, name), fs.constants.COPYFILE_EXCL)
      names.push(name)
    }
    return names
  }

  // A live transcript may be newer than the throttled disk writes. Clone
  // before returning so a later delta cannot change the snapshot in flight.
  async snapshot(id) {
    const live = this.runs.get(id)
    if (live) return structuredClone(live.conversation)
    await this.conversations.pendingWrites.get(id)
    const saved = await this.conversations.get(id)
    const started = this.runs.get(id)
    if (started) return structuredClone(started.conversation)
    if (saved.run) {
      // After a restart there is no kernel left to answer an old interaction.
      applyEvent(saved, { type: 'run.finished', error: '执行已中断，请检查结果后再继续。' })
    }
    return saved
  }

  /**
   * Runs one user turn. Yields run events (engine/transcript.js) as they happen; the transcript is
   * saved along the way. Interactions (`interaction.requested`) wait for `respond()`.
   */
  async *send({ conversationId, text, files = [], limits = {} }) {
    if (this.runs.has(conversationId)) throw new Error('这个对话正在执行，请等待完成或先停止')
    const conversation = await this.snapshot(conversationId)
    if (this.runs.has(conversationId)) throw new Error('这个对话正在执行，请等待完成或先停止')
    const controller = new AbortController(), queue = new AsyncQueue(), runId = randomUUID()
    const run = { controller, queue, steer: null, requests: new Map(), emit: null, conversation }
    this.runs.set(conversationId, run)
    const runLimits = { ...RUN_LIMITS, ...limits }
    const usage = { steps: 0, tokens: 0 }
    let saved = 0, error = null, limitError = null, wallTimer = null
    const tripLimit = failure => {
      if (limitError) return
      limitError = failure
      controller.abort(failure)
    }
    const checkLimits = () => {
      const verdict = runLimitExceeded(usage, runLimits)
      if (verdict) tripLimit(runLimitError(verdict))
    }
    const startWallTimer = () => {
      if (wallTimer || controller.signal.aborted || !Number.isFinite(runLimits.wallMs)) return
      wallTimer = setTimeout(() => tripLimit(runLimitError({ kind: 'time', message: `运行时长达到上限（${Math.round(runLimits.wallMs / 1000)} 秒），本轮已停止` })), runLimits.wallMs)
      wallTimer.unref?.()
    }
    const emit = event => {
      if (event.type === 'interaction.requested') run.requests.set(event.interaction.id, event.interaction)
      if (event.type === 'message.usage') {
        usage.tokens += (event.usage.inputTokens || 0) + (event.usage.outputTokens || 0)
        checkLimits()
      }
      applyEvent(conversation, event)
      conversation.sequence = (conversation.sequence ?? 0) + 1
      queue.push({ ...event, sequence: conversation.sequence })
      if (!/delta$/.test(event.type) || Date.now() - saved > SAVE_EVERY_MS) { saved = Date.now(); void this.conversations.save(conversation) }
    }
    run.emit = emit
    const work = (async () => {
      const attached = await this.attach(conversation.workspace, files)
      // `/skill:<id>` at the start of a message loads that skill's guide for the run, whatever routing picks;
      // the model receives the request without the command.
      const command = /^\/skill:([a-z0-9-]+)(?:\s+|$)/.exec(text), forced = command?.[1]
      const request = forced ? text.slice(command[0].length).trim() || `Use the ${forced} skill.` : text
      const prompt = attached.length ? `${request}${ATTACHMENTS}${attached.join('、')}` : request
      if (!conversation.messages.length) emit({ type: 'conversation.title', title: text.replace(/\s+/g, ' ').slice(0, 40) || '新对话' })
      emit({ type: 'message.user', messageId: randomUUID(), text, files: attached })
      emit({ type: 'run.started', runId })
      const signal = controller.signal
      const localModel = this.current.model.source === 'local'
      if (conversation.localOnly && !localModel) throw new Error('这个会话使用过仅限本机的 MCP 服务。请切回本地模型或新建会话。')
      const endpoint = this.endpoint()
      emit({ type: 'run.phase', phase: 'routing' })
      const catalog = await this.catalog()
      const mcp = await this.mcp.forRun({ localModel })
      if (mcp?.localOnly && !conversation.localOnly) {
        conversation.localOnly = true
        await this.conversations.save(conversation)
      }
      const resources = { mcp, instructions: await this.instructions.get(), promptTemplates: await this.templates.forRun() }
      const workspaceFiles = await workspaceFileNames(conversation.workspace)
      if (forced && !catalog.skills.some(skill => skill.id === forced)) throw new Error(`没有启用的技能 ${forced}`)
      const routed = [...new Set([...(forced ? [forced] : []), ...routeEdgeSkills({ text: request, files: attached, workspaceFiles, profiles: catalog.skills.map(skill => ({ name: skill.id, route: skill.route })) })])]
      if (await this.python.ready() !== true) {
        emit({ type: 'run.phase', phase: 'python', detail: '准备技能运行环境' })
        await this.python.prepare({ onProgress: detail => emit({ type: 'run.phase', phase: 'python', detail }) })
      }
      signal.throwIfAborted()
      // Wall-budget boundary: start the execution timer only after one-time shared Python setup
      // finishes. Shared preparation has its own lifecycle and is not aborted by a single run's
      // signal, so the per-run wall cap covers agent execution only (gateway, skill bridge, kernel).
      startWallTimer()
      emit({ type: 'run.phase', phase: 'model', detail: '连接模型' })
      emit({ type: 'run.model', model: { id: endpoint.modelId, name: endpoint.modelName, contextWindow: endpoint.contextWindow } })
      const gateway = await createEdgeModelGateway({ profile: { baseUrl: endpoint.baseUrl }, key: endpoint.providerKey, sampling: endpoint.sampling, signal,
        onRunaway: verdict => console.warn('[gateway] 截断失控输出：', verdict.kind) })
      let bridge
      try {
        bridge = await openSkillBridge({ catalog, runtimeDirectory: this.resources.pythonRuntime, python: this.python.pythonExecutable, environment: { ...process.env, ...this.python.environment() }, workspace: conversation.workspace, toolMode: this.current.toolMode, signal,
          authorize: async details => {
            const interaction = { id: randomUUID(), kind: 'permission', title: details.confirmation ? '确认执行已预览的文件操作？' : '允许技能访问这些文件？', details: JSON.stringify(details, null, 2) }
            if (await this.#ask(run, emit, interaction) !== 'allow') throw new Error('The user denied the skill operation.')
          } })
        const userText = conversation.messages.filter(message => message.role === 'user').map(message => message.parts[0].text).join('\n')
        const events = this.harness.run({
          directory: this.conversations.directory(conversationId), workspace: conversation.workspace, signal, text: prompt, messageId: randomUUID(),
          profile: { modelId: endpoint.modelId, modelName: endpoint.modelName, baseUrl: gateway.profile.baseUrl, contextWindow: endpoint.contextWindow, outputTokenLimit: endpoint.outputTokenLimit, toolMode: this.current.toolMode },
          providerKey: gateway.providerKey, tokenScale: kernelTokenScale(userText), runtimeEnvironment: this.python.environment(),
          systemPrompt: `${systemPrompt()}\n\n${catalog.prompt}`,
          skillBridge: { url: bridge.url, token: bridge.token, tools: catalog.tools, preloaded: routed,
            guides: catalog.skills.filter(skill => skill.source === 'builtin' || routed.includes(skill.id))
              .map(skill => skill.source === 'builtin' && skill.contract
                ? { ...structuredSkillGuide(skill), source: skill.source }
                : { id: skill.id, markdown: skill.markdown, source: skill.source }) },
          resources,
          waitForInteraction: id => this.#wait(run, id),
          onPhase: phase => emit({ type: 'run.phase', phase }),
          onModelTurn: ({ stopReason } = {}) => {
            usage.steps += 1
            // A final `stop` answer completes the run on this turn, so reaching the cap with it is
            // success. Any other stop reason (toolUse/length) expects another model turn and trips.
            if (stopReason !== 'stop') checkLimits()
          },
          attachSteering: steer => { run.steer = steer },
        })
        for await (const event of events) emit(event)
      } finally {
        await bridge?.close()
        await gateway.close()
      }
    })().catch(failure => { error = failure }).finally(async () => {
      clearTimeout(wallTimer)
      const stopped = !limitError && controller.signal.aborted
      const failure = limitError || error
      emit({ type: 'run.finished', runId, ...(failure ? { error: stopped ? '已停止' : failure.message, ...(stopped ? { stopped: true } : {}), ...(limitError ? { code: limitError.code, limit: limitError.limit } : {}) } : {}) })
      for (const id of run.requests.keys()) this.interactions.get(id)?.reject(new Error('执行已结束'))
      this.runs.delete(conversationId)
      await this.conversations.save(conversation)
      queue.end()
    })
    yield* queue
    await work
  }
  #ask(run, emit, interaction) {
    emit({ type: 'interaction.requested', interaction })
    return this.#wait(run, interaction.id)
  }
  #wait(run, id) {
    return new Promise((resolve, reject) => {
      this.interactions.set(id, { resolve, reject, run })
    }).finally(() => { this.interactions.delete(id); run.requests.delete(id); run.emit({ type: 'interaction.resolved', id }) })
  }
  /** Answers an interaction: 'allow' | 'deny' for a permission, one answer array per question (or null to skip) for questions. */
  respond(id, value) {
    const pending = this.interactions.get(id)
    if (!pending) throw new Error('这个请求已过期')
    const interaction = pending.run.requests.get(id)
    if (interaction.kind === 'permission' && !['allow', 'deny'].includes(value)) throw new Error('权限请求只接受 allow 或 deny')
    pending.resolve(interaction.kind === 'question' ? questionDecision(interaction.details, value) : value)
  }
  async steer(conversationId, text) {
    const run = this.runs.get(conversationId)
    if (!run?.steer) throw new Error('当前没有可以插话的执行')
    return run.steer(text)
  }
  stop(conversationId) { this.runs.get(conversationId)?.controller.abort(new Error('已停止')) }
  async close() {
    for (const run of this.runs.values()) run.controller.abort(new Error('应用退出'))
    await this.knowledge.close()
    await this.models.close()
  }
}
