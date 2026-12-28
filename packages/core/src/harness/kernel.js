import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'
import { KernelEvents } from './events.js'
import { reportPartProgress, reportKernelProgress } from './progress.js'
import { childEnvironment, launchProtocol } from './process.js'
import { kernelModelError } from './model-error.js'
import { kernelCompactionSettings } from './budget.js'
import { kernelCheckpoint } from './session-history.js'
import { bundledKernel, validateKernelSession, validateKernelState } from './kernel-runtime.js'
import { approveTool, sensitiveToolCall } from './tool-approval.js'
import { windowsShell } from './windows-shell.js'
import { PROGRESS_TIMEOUT_MS, RESPONSE_TIMEOUT_MS } from './progress-timeout.js'
import { KERNEL_PROVIDER, KERNEL_RPC_MODE, KERNEL_VERSION, GATE_READY_COMMAND, PERMISSION_TITLE, QUESTION_TITLE } from './protocol.js'
import { modelTokenLimits, contextBudget } from '../policy/context-budget.js'
import { MAX_MODEL_IMAGE_BYTES } from '../policy/artifacts.js'

// Protocol verified against the pinned kernel (packages/core/package.json) with patches/ applied.
// Native the kernel compacts and continues between tool batches. Only agent_settled ends a host run;
// agent_end may still be followed by compaction or recovery.
const KERNEL_ABORT_ID = 'sparkaceharness-abort'
// The kernel's abort cancels the stream and tools, then waits for idle; it normally settles in milliseconds.
const KERNEL_ABORT_GRACE_MS = 3000
const KERNEL_NATIVE_TOOLS = ['read', 'bash', 'edit', 'write', 'grep', 'find', 'ls']
// The kernel's MCP resource tools; it registers them only when a connected server offers resources.
const MCP_RESOURCE_TOOLS = ['list_mcp_resources', 'list_mcp_resource_templates', 'read_mcp_resource']
const EXTENSION = fileURLToPath(new URL('../extension/index.js', import.meta.url))
const messageText = message => typeof message?.content === 'string' ? message.content : (message?.content || []).filter(block => block.type === 'text').map(block => block.text).join('')
// A local model service that is still loading answers 503; the kernel retries from 4 s for about two minutes.
const PROVIDER_RETRY = Object.freeze({ enabled: true, maxRetries: 5, baseDelayMs: 4000 })

/**
 * The user's resources for one run, placed where the kernel looks for them in its agent directory:
 * MCP servers (config copy, OAuth credentials hard-linked so token refreshes reach every run),
 * standing instructions (AGENTS.md) and prompt templates. Each one stays off unless configured, so a
 * run without them starts the kernel exactly as before.
 */
export async function userResources(directory, { mcp = null, instructions = '', promptTemplates = null } = {}) {
  const agentFile = name => path.join(directory, name)
  const args = [], tools = []
  await Promise.all(['mcp.json', 'mcp-auth.json', 'AGENTS.md'].map(name => fs.rm(agentFile(name), { force: true })))
  if (mcp) {
    await fs.writeFile(agentFile('mcp.json'), JSON.stringify(mcp.config), { flag: 'wx', mode: 0o600 })
    await fs.link(mcp.auth, agentFile('mcp-auth.json'))
    args.push('--extension', 'builtin:mcp', '--extension', 'builtin:codemode', '--extension', 'builtin:tool-search')
    // The run's tool allowlist must name MCP tools, or the kernel keeps them out of the model's tool set.
    // codemode and tool_search are allowed only for the exposures that need them.
    tools.push('mcp__*', ...MCP_RESOURCE_TOOLS, ...(mcp.exposures.includes('codemode') ? ['codemode'] : []), ...(mcp.exposures.includes('deferred') ? ['tool_search'] : []))
  } else args.push('--no-mcp')
  if (instructions.trim()) await fs.writeFile(agentFile('AGENTS.md'), instructions, { mode: 0o600 })
  if (promptTemplates) args.push('--prompt-template', promptTemplates)
  return { args, tools }
}

/**
 * One user turn of a conversation, run by a fresh the kernel RPC process on the conversation's native
 * session file. Yields the product events of events.js plus `interaction.requested` for tool
 * permissions and questions; `waitForInteraction(id)` resolves them.
 *
 * input: { directory, workspace, profile, providerKey, text, images, messageId, signal, skillBridge,
 *          systemPrompt, waitForInteraction, attachmentPaths, tokenScale, onPhase, onModelTurn, attachSteering, resources }
 * resources: { mcp: { config, auth, exposures } | null, instructions, promptTemplates } (see userResources)
 * profile: { modelId, modelName, baseUrl, contextWindow, outputTokenLimit, thinkingLevel, toolMode }
 */
export class AgentKernel {
  async *run(input) {
    const { profile, signal, text, images = [], messageId, waitForInteraction, directory, workspace } = input
    const toolsEnabled = ['confirm', 'auto', 'full'].includes(profile.toolMode)
    if (toolsEnabled && profile.toolMode !== 'full' && typeof waitForInteraction !== 'function') throw new Error('SparkACEHarness 工具确认通道未连接')
    const mapper = new KernelEvents(messageId)
    await fs.mkdir(path.join(directory, 'sessions'), { recursive: true, mode: 0o700 })
    const sessionFile = path.join(directory, 'sessions', 'conversation.jsonl')
    const limits = modelTokenLimits(profile), budget = contextBudget(limits)
    const expectedSession = await fs.stat(sessionFile).then(() => validateKernelSession(sessionFile), error => { if (error.code === 'ENOENT') return null; throw error })
    const model = { id: profile.modelId, name: profile.modelName || profile.modelId, reasoning: profile.thinkingLevel !== undefined, input: ['text'], contextWindow: budget.window, ...(limits.output ? { maxTokens: limits.output } : {}),
      ...(profile.thinkingLevel !== undefined ? { thinkingLevelMap: { off: 'none' }, compat: { supportsReasoningEffort: true, thinkingFormat: 'openai' } } : {}),
      // The kernel can re-encode attachments and tool images when storing history. Its limit counts base64 bytes.
      inputLimits: { images: { resize: { maxWidth: 2048, maxHeight: 2048, maxBytes: Math.floor(MAX_MODEL_IMAGE_BYTES / 3) * 4 } } } }
    const models = { providers: { [KERNEL_PROVIDER]: { baseUrl: profile.baseUrl.replace(/\/+$/, ''), api: 'openai-completions', apiKey: '${SPARKACEHARNESS_PROVIDER_KEY}', models: [model] } } }
    await fs.writeFile(path.join(directory, 'models.json'), JSON.stringify(models, null, 2), { mode: 0o600 })
    const shellPath = await windowsShell()
    await fs.writeFile(path.join(directory, 'settings.json'), JSON.stringify({ retry: PROVIDER_RETRY, compaction: kernelCompactionSettings(budget, input.tokenScale), ...(shellPath ? { shellPath } : {}) }), { mode: 0o600 })
    // The kernel's official --system-prompt replaces its coding-agent preamble with the SparkACEHarness identity.
    const systemPromptFile = path.join(directory, 'system-prompt.md')
    await fs.writeFile(systemPromptFile, input.systemPrompt, { mode: 0o600 })
    const bridge = input.skillBridge
    if (bridge) {
      await fs.writeFile(path.join(directory, 'skill-tools.json'), JSON.stringify(bridge.tools), { mode: 0o600 })
      await fs.writeFile(path.join(directory, 'skill-guides.json'), JSON.stringify(bridge.guides || []), { mode: 0o600 })
    }
    const resources = await userResources(directory, input.resources)
    const tools = toolsEnabled ? [...KERNEL_NATIVE_TOOLS, 'question', 'artifact', ...(bridge ? bridge.tools.map(tool => `skills_${tool.name}`) : []), ...resources.tools] : ['question']
    const commands = [
      { id: 'gate-check', type: 'get_commands' },
      { id: 'state-check', type: 'get_state' },
      { id: 'retry', type: 'set_auto_retry', enabled: true },
      { id: 'compaction', type: 'set_auto_compaction', enabled: true },
      { id: 'prompt', type: 'prompt', message: text, images: images.map(({ type, data, mimeType }) => ({ type, data, mimeType })) },
    ]
    // Stop is delivered to the kernel as its native abort once the prompt is accepted; `halt` ends the
    // process only after the kernel settles or the grace period runs out.
    const halt = new AbortController()
    const process = launchProtocol({ executable: bundledKernel(),
      args: ['--mode', 'rpc', '--session', sessionFile, '--provider', KERNEL_PROVIDER, '--model', profile.modelId, ...(profile.thinkingLevel !== undefined ? ['--thinking', profile.thinkingLevel] : []), '--system-prompt', systemPromptFile,
        '--tools', tools.join(','), '--extension', EXTENSION, '--no-extensions', '--no-skills', '--no-prompt-templates', '--no-themes', ...resources.args],
      cwd: workspace,
      env: childEnvironment({ ...input.runtimeEnvironment, PI_CODING_AGENT_DIR: directory, SPARKACEHARNESS_RPC_MODE: KERNEL_RPC_MODE, SPARKACEHARNESS_PROVIDER_KEY: input.providerKey || 'local',
        SPARKACEHARNESS_BASH_DEFAULT_TIMEOUT: String(PROGRESS_TIMEOUT_MS / 1000), SPARKACEHARNESS_BASH_MAX_TIMEOUT: String(RESPONSE_TIMEOUT_MS / 1000),
        ...(shellPath ? { SPARKACEHARNESS_BASH_SHELL_PATH: shellPath } : {}),
        ...(bridge ? { SPARKACEHARNESS_SKILL_BRIDGE_URL: bridge.url, SPARKACEHARNESS_SKILL_BRIDGE_TOKEN: bridge.token, SPARKACEHARNESS_SKILL_TOOLS_FILE: path.join(directory, 'skill-tools.json'), SPARKACEHARNESS_SKILL_GUIDES_FILE: path.join(directory, 'skill-guides.json'), SPARKACEHARNESS_SKILL_PRELOADED: (bridge.preloaded || []).join(',') } : {}) }),
      signal: halt.signal, input: JSON.stringify(commands[0]) + '\n', closeInput: false, trackOutput: false,
    })
    let stage = 0, completed = false, accepted = false, lastError = null, retrying = false
    // Before the prompt is accepted there is nothing to save, so Stop ends the process at once.
    // After it, the kernel aborts natively: tools get their abort signal, finished results stay in the
    // session file, and the run is drained in `finally` until the kernel acknowledges the abort.
    let abortRequested = false, abortTimer
    const requestAbort = () => {
      if (completed || halt.signal.aborted) return
      if (!accepted) { halt.abort(signal.reason); return }
      if (abortRequested) return
      abortRequested = true
      process.write(JSON.stringify({ id: KERNEL_ABORT_ID, type: 'abort' }) + '\n')
      abortTimer = setTimeout(() => halt.abort(signal.reason), KERNEL_ABORT_GRACE_MS)
    }
    signal?.addEventListener('abort', requestAbort, { once: true })
    if (signal?.aborted) requestAbort()
    // Every bash call carries its own deadline, so the idle watchdog does not race it.
    const boundedTools = new Set()
    // Steering is shown only when the kernel actually delivers it into the transcript.
    const steerRequests = new Map(), queuedSteers = []
    const steer = text => {
      if (completed) return Promise.reject(new Error('执行已结束，插话未送达'))
      const id = `steer-${randomUUID()}`
      const pending = new Promise((resolve, reject) => steerRequests.set(id, { resolve, reject, text }))
      process.write(JSON.stringify({ id, type: 'steer', message: text }) + '\n')
      return pending
    }
    const interact = async function* (event, interaction, decide) {
      process.pauseTimeout()
      try {
        yield { type: 'interaction.requested', interaction }
        // Stop must end the wait itself: while it lasts nobody reads the kernel's output, so the
        // process cannot finish closing and its completion alone would never settle.
        let onAbort
        const stopped = new Promise((_, reject) => {
          onAbort = () => reject(signal.reason ?? new Error('已停止'))
          if (signal?.aborted) onAbort()
          else signal?.addEventListener('abort', onAbort, { once: true })
        })
        const value = await Promise.race([waitForInteraction(interaction.id), stopped, process.completion.then(() => { throw new Error('SparkACEHarness 已退出，请求已过期') })])
          .finally(() => signal?.removeEventListener('abort', onAbort))
        signal?.throwIfAborted()
        process.write(JSON.stringify({ type: 'extension_ui_response', id: event.id, value: decide(value) }) + '\n')
      } finally { process.resumeTimeout() }
    }
    // Iterated by hand so that returning this generator does not close the process before
    // `finally` has drained the kernel's native abort.
    const records = process.records
    try {
      for (let next = await records.next(); !next.done; next = await records.next()) {
        const event = next.value
        signal?.throwIfAborted()
        if (event.type === 'response' && steerRequests.has(event.id)) {
          const request = steerRequests.get(event.id)
          steerRequests.delete(event.id)
          if (!event.success) { request.reject(new Error(event.error || 'SparkACEHarness 未接受插话')); continue }
          if (event.data?.disposition === 'queued') queuedSteers.push(request.text)
          request.resolve({ disposition: event.data?.disposition })
          continue
        }
        if (event.type === 'message_start' && event.message?.role === 'user' && queuedSteers.length && messageText(event.message) === queuedSteers[0]) {
          yield { type: 'message.steered', messageId: randomUUID(), text: queuedSteers.shift() }
          continue
        }
        if (event.type === 'response') {
          if (!event.success) throw new Error(`智能体内核拒绝执行请求：${event.error || '未知原因'}（支持 ${KERNEL_VERSION}）`)
          if (event.id === 'gate-check' && !event.data?.commands?.some(command => command.name === GATE_READY_COMMAND && command.source === 'extension')) throw new Error('SparkACEHarness 扩展未加载，已阻止发送')
          if (event.id === 'state-check') await validateKernelState(event.data, expectedSession)
          if (event.id === commands[stage]?.id) {
            stage++
            if (stage < commands.length) {
              if (commands[stage].type === 'prompt') { process.waitForResponse(); input.onPhase?.('model') }
              process.write(JSON.stringify(commands[stage]) + '\n')
            } else { accepted = true; input.onPhase?.('model'); input.attachSteering?.(steer) }
          }
        }
        if (event.type === 'tool_execution_start' && event.toolName === 'bash' && !boundedTools.has(event.toolCallId)) { boundedTools.add(event.toolCallId); process.pauseTimeout() }
        if (event.type === 'tool_execution_end' && boundedTools.delete(event.toolCallId)) process.resumeTimeout()
        if (event.type === 'compaction_start') process.waitForResponse()
        if (event.type === 'message_start' && event.message?.role === 'assistant') {
          process.waitForResponse()
          if (retrying) { retrying = false; input.onPhase?.('model') }
        }
        // The failed attempt is already out of the kernel's model context; the retry is a new request.
        if (event.type === 'auto_retry_start') {
          retrying = true; process.waitForResponse(); input.onPhase?.('retrying')
          for (const projected of mapper.retry()) yield projected
        }
        reportKernelProgress(event, process, { responseWindow: true })
        // The checkpoint: The kernel's summary and how many of the latest user turns it kept verbatim.
        const checkpointed = event.type === 'compaction_end' && event.result && !event.aborted ? { ...event, checkpoint: await kernelCheckpoint(sessionFile) } : event
        for (const projected of mapper.apply(checkpointed)) { reportPartProgress(projected, process, { responseWindow: true }); yield projected }
        if (event.type === 'extension_ui_request' && event.method === 'input' && event.title === QUESTION_TITLE) {
          yield* interact(event, mapper.question(event), value => value)
          continue
        }
        if (event.type === 'extension_ui_request' && ['confirm', 'select', 'input', 'editor'].includes(event.method)) {
          if (!toolsEnabled || event.method !== 'input' || event.title !== PERMISSION_TITLE) throw new Error('SparkACEHarness 返回了不支持的交互请求')
          const payload = JSON.parse(event.placeholder)
          if (await approveTool({ mode: profile.toolMode, name: payload.toolName, input: payload.input, workspace, excludesGit: true, attachmentPaths: input.attachmentPaths || [] })) {
            process.write(JSON.stringify({ type: 'extension_ui_response', id: event.id, value: JSON.stringify({ decision: 'allow', reason: '' }) }) + '\n')
            continue
          }
          const interaction = { ...mapper.permission(event), kind: 'permission', sensitive: sensitiveToolCall(payload.toolName, payload.input) }
          yield* interact(event, interaction, decision => JSON.stringify({ decision: decision === 'allow' ? 'allow' : 'deny', reason: decision === 'allow' ? '' : 'The user denied this tool call.' }))
        }
        if (event.type === 'compaction_end' && (event.aborted || !event.result)) {
          // Overflow recovery runs because the last model request failed. When it gives up, the kernel
          // reports only its own "recovery failed" text, so the failure that started it is the cause.
          const cause = event.reason === 'overflow' && lastError ? lastError : kernelModelError({ stopReason: 'error', errorMessage: event.errorMessage }, profile)
          cause.message = `SparkACEHarness 上下文自动压缩${event.aborted ? '已中止' : '失败'}。${cause.message}`
          throw cause
        }
        if (event.type === 'compaction_end') process.waitForResponse()
        if (event.type === 'message_end' && event.message?.role === 'assistant') {
          lastError = ['stop', 'toolUse'].includes(event.message.stopReason) ? null : kernelModelError(event.message, profile)
          // Count completed model turns independently of provider token usage (providers that omit
          // usage or return an all-zero placeholder do not emit `message.usage`).
          if (['stop', 'toolUse', 'length'].includes(event.message.stopReason)) {
            input.onModelTurn?.({ stopReason: event.message.stopReason })
            signal?.throwIfAborted()
          }
        }
        if (event.type === 'agent_settled') {
          if (event.aborted) throw new Error('SparkACEHarness 执行已中止')
          if (lastError) throw lastError
          if (!accepted || mapper.lastStop !== 'stop') throw new Error('SparkACEHarness 未返回正常完成的助手消息')
          completed = true
          process.finish()
        }
      }
      // A window that never filled must still land before the run closes.
      for (const projected of mapper.flush()) { reportPartProgress(projected, process); yield projected }
      if (!completed) throw new Error('SparkACEHarness 提前退出，未返回执行终态')
    } catch (error) {
      // A window still open when the turn failed must not lose its text. A generator cannot
      // yield from `finally`, so it is drained here before the failure propagates.
      for (const projected of mapper.flush()) { reportPartProgress(projected, process); yield projected }
      throw error
    } finally {
      signal?.removeEventListener('abort', requestAbort)
      try {
        if (abortRequested) {
          try {
            for (let next = await records.next(); !next.done; next = await records.next())
              if (next.value.type === 'response' && next.value.id === KERNEL_ABORT_ID) break
          } catch { /* The kernel exited or the grace period ended it. */ }
        }
      } finally {
        clearTimeout(abortTimer)
        await records.return().catch(() => {})
        await process.close()
      }
      for (const request of steerRequests.values()) request.reject(new Error('执行已结束，插话未送达'))
      steerRequests.clear()
    }
  }
}
