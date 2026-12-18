import { requestFiles, stateCard, taskState, workspaceFiles } from '../policy/task-coach.js'

const appendCard = (message, card) => {
  const content = typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : [...(message.content || [])]
  return { ...message, content: [...content, { type: 'text', text: `\n\n${card}` }] }
}

// The static digest (goal, inputs, deliverables, workspace snapshot) is computed once when the task
// starts and attached identically to the first user message on every request: an immutable prefix
// the KV cache keeps. A small dynamic delta is appended to the newest message only on a phase
// transition (a file changed, a deliverable was published, a new error appeared), never every step.
export function registerTaskCoach(kernel, { cwd = () => process.cwd() } = {}) {
  let request = '', start = { inputs: [], deliverables: [] }, staticCard = null, lastDelta = ''
  kernel.on('before_agent_start', event => {
    if (event.messageType !== 'user' || !event.prompt) return
    request = event.prompt
    start = { ...requestFiles(request, cwd()), files: workspaceFiles(cwd()), at: Date.now() }
    staticCard = stateCard(taskState({ request, start, messages: [], cwd: cwd() }))
    lastDelta = ''
  })
  kernel.on('context', event => {
    // The card tracks tool work; a run without tools has none to track.
    if (!request || !kernel.getActiveTools?.().length) return
    const messages = [...event.messages]
    const userIndex = messages.findIndex(message => message.role === 'user')
    if (userIndex >= 0 && staticCard) messages[userIndex] = appendCard(messages[userIndex], staticCard)
    const state = taskState({ request, start, messages: event.messages, cwd: cwd() })
    const delta = stateCard({ ...state, goal: '', inputs: [], deliverables: [], minutes: 0 })
    if (delta && delta !== lastDelta) {
      lastDelta = delta
      const last = messages.at(-1)
      if (last && ['toolResult', 'user', 'custom'].includes(last.role)) messages[messages.length - 1] = appendCard(last, delta)
    }
    if (messages.some((message, index) => message !== event.messages[index])) return { messages }
  })
}
