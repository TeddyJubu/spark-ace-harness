import { createGrepToolDefinition } from '@earendil-works/pi-coding-agent'
import { registerToolSchemaCompatibility } from './tool-schema.js'
import { registerBashTool } from './bash-tool.js'
import { registerReadTool } from './read-tool.js'
import { registerRepeatErrorReminder } from './repeat-error-reminder.js'
import { registerStreamGuard } from './stream-guard.js'
import { registerDeliveryGate } from './delivery-gate.js'
import { registerTaskCoach } from './task-coach.js'
import { registerContextOffload } from './context-offload.js'
import { registerImageRetention } from './image-retention.js'
import { registerSkillTools } from './skill-tools.js'
import { registerTaskContinuity } from './continuity.js'
import { registerToolGuidelines } from './prompt-sections.js'
import { registerArtifactTool } from './artifact-tool.js'
import { GATE_READY_COMMAND, PERMISSION_TITLE, QUESTION_TITLE } from '../harness/protocol.js'

const skillToolName = name => /^skills_(?:list|load|read_resource|op_[a-z0-9_]+)$/.test(name)

// Loaded only as an explicit, application-owned kernel extension (--no-extensions). Every tool call
// is gated, including reads; the host approval policy decides each invocation.
export default function sparkACEHarnessExtension(kernel) {
  registerToolSchemaCompatibility(kernel)
  registerBashTool(kernel)
  registerReadTool(kernel)
  kernel.registerTool(createGrepToolDefinition(process.cwd()))
  registerRepeatErrorReminder(kernel)
  registerStreamGuard(kernel)
  registerDeliveryGate(kernel)
  registerTaskCoach(kernel)
  registerContextOffload(kernel)
  registerImageRetention(kernel)
  registerSkillTools(kernel)
  registerTaskContinuity(kernel)
  registerToolGuidelines(kernel)
  registerArtifactTool(kernel)
  kernel.registerTool({
    name: 'question', label: 'Question', description: 'Ask the user questions to clarify preferences or requirements. Supports single choice, multiple choices and custom answers. Every question is optional; an empty answer array means the user skipped that question, not consent or a selected default.',
    parameters: { type: 'object', properties: { questions: { type: 'array', minItems: 1, maxItems: 12, items: { type: 'object', properties: { question: { type: 'string' }, header: { type: 'string' }, multiple: { type: 'boolean' }, custom: { type: 'boolean' }, options: { type: 'array', items: { type: 'object', properties: { label: { type: 'string' }, description: { type: 'string' } }, required: ['label'] } } }, required: ['question', 'options'] } } }, required: ['questions'] },
    async execute(toolCallId, input, signal, onUpdate, ctx) {
      if (!ctx.hasUI || signal?.aborted) throw new Error('Question UI unavailable')
      const payload = JSON.stringify({ toolCallId, input })
      if (payload.length > 50000) throw new Error('Questions exceed preview limit')
      // Stop aborts the kernel natively; an unanswered question must not hold that abort open.
      const value = await ctx.ui.input(QUESTION_TITLE, payload, { signal })
      if (signal?.aborted) throw new Error('Question cancelled')
      const answers = value ? JSON.parse(value).answers : null
      return { content: [{ type: 'text', text: answers === null ? 'The user skipped the questions.' : JSON.stringify({ answers }) }], details: { answers } }
    },
  })
  kernel.registerCommand(GATE_READY_COMMAND, { description: 'SparkACEHarness tool permission bridge v1', handler: async () => {} })
  kernel.on('tool_call', async (event, ctx) => {
    // Skill operations are authorized by the host skill bridge, which asks before writing.
    if (skillToolName(event.toolName) && process.env.SPARKACEHARNESS_SKILL_BRIDGE_URL) return
    if (event.toolName === 'question' || event.toolName === 'artifact') return
    if (!ctx.hasUI || !ctx.signal || ctx.signal.aborted) return { block: true, reason: 'Tool approval is unavailable or the call was cancelled.' }
    const payload = JSON.stringify({ toolCallId: event.toolCallId, toolName: event.toolName, input: event.input })
    if (payload.length > 50000) return { block: true, reason: 'Tool arguments exceed the permission preview limit' }
    const value = await ctx.ui.input(PERMISSION_TITLE, payload, { signal: ctx.signal })
    if (ctx.signal.aborted) return { block: true, reason: 'The tool call was cancelled.' }
    let result
    try { result = JSON.parse(value) } catch { /* Missing responses never authorize a tool. */ }
    if (result?.decision !== 'allow') return { block: true, reason: result?.reason || 'Tool approval failed. The call was blocked.' }
  })
}
