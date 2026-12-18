import { requestFiles, stateCard, taskState, workspaceFiles } from '../policy/task-coach.js'

// Recomputes the task state before every model request and appends the card
// to the last message of that request (a tool result, or the user's turn and its context message),
// not as a separate user message: injected user messages read as new requests to small models.
// The context event is request-local; nothing is written to the session.
export function registerTaskCoach(kernel, { cwd = () => process.cwd() } = {}) {
  let request = '', start = { inputs: [], deliverables: [] }
  // A user prompt starts the task; runs started by corrections (custom messages) keep it.
  kernel.on('before_agent_start', event => {
    if (event.messageType !== 'user' || !event.prompt) return
    request = event.prompt
    start = { ...requestFiles(request, cwd()), files: workspaceFiles(cwd()), at: Date.now() }
  })
  kernel.on('context', event => {
    // The card tracks tool work; a run without tools has none to track.
    if (!request || !kernel.getActiveTools?.().length) return
    const card = stateCard(taskState({ request, start, messages: event.messages, cwd: cwd() }))
    const last = event.messages.at(-1)
    if (!card || !last || !['toolResult', 'user', 'custom'].includes(last.role)) return
    const content = typeof last.content === 'string' ? [{ type: 'text', text: last.content }] : [...(last.content || [])]
    return { messages: [...event.messages.slice(0, -1), { ...last, content: [...content, { type: 'text', text: `\n\n${card}` }] }] }
  })
}
