// The conversation as the user sees it, rebuilt from the run events of harness/events.js plus the
// engine's own events. Pure and dependency-free: the engine persists it and the web UI
// applies the same events while they stream.
//
// message: { id, role: 'user' | 'assistant', parts: Part[], usage?, createdAt, files? }
// part: { id, type: 'text' | 'reasoning' | 'tool' | 'context-compaction', order, revision, status, ... }

const sortParts = parts => parts.sort((a, b) => a.order - b.order)

function upsertMessage(messages, id, at) {
  let message = messages.find(item => item.id === id)
  if (!message) { message = { id, role: 'assistant', parts: [], createdAt: at }; messages.push(message) }
  return message
}

/** Applies one event to `state` ({ messages, interactions, run }) in place and returns it. */
export function applyEvent(state, event, at = Date.now()) {
  const { messages } = state
  switch (event.type) {
    case 'message.user':
      messages.push({ id: event.messageId, role: 'user', parts: [{ id: 'text', type: 'text', order: 0, revision: 1, status: 'completed', text: event.text }], files: event.files || [], createdAt: at })
      break
    case 'message.steered':
      messages.push({ id: event.messageId, role: 'user', parts: [{ id: 'text', type: 'text', order: 0, revision: 1, status: 'completed', text: event.text }], steered: true, createdAt: at })
      break
    case 'message.created':
      upsertMessage(messages, event.messageId, at)
      break
    case 'part.snapshot': {
      const message = upsertMessage(messages, event.messageId, at)
      const index = message.parts.findIndex(part => part.id === event.part.id)
      if (index >= 0) message.parts[index] = { ...event.part }
      else { message.parts.push({ ...event.part }); sortParts(message.parts) }
      break
    }
    case 'part.delta':
    case 'part.input.delta': {
      const message = upsertMessage(messages, event.messageId, at)
      const part = message.parts.find(item => item.id === event.partId)
      if (!part) break
      const field = event.type === 'part.input.delta' ? 'input' : 'text'
      part[field] = (part[field] || '') + event.text
      part.revision = event.revision
      break
    }
    case 'message.usage':
      upsertMessage(messages, event.messageId, at).usage = { ...event.usage, contextWindow: state.model?.contextWindow }
      break
    case 'interaction.requested':
      state.interactions = [...(state.interactions || []).filter(item => item.id !== event.interaction.id), event.interaction]
      break
    case 'interaction.resolved':
      state.interactions = (state.interactions || []).filter(item => item.id !== event.id)
      break
    case 'run.started':
      state.run = { id: event.runId, phase: 'starting', startedAt: at }
      break
    case 'conversation.title':
      state.title = event.title
      break
    case 'run.model':
      // The model a run talks to; the context indicator measures usage against its window.
      state.model = event.model
      break
    case 'run.phase':
      if (state.run) state.run = { ...state.run, phase: event.phase, detail: event.detail }
      break
    case 'run.finished':
      if (state.run) state.lastRun = { startedAt: state.run.startedAt, finishedAt: at }
      state.run = null
      state.interactions = []
      // Parts still marked running when the run ended were cut off by the stop or the failure.
      for (const message of messages) for (const part of message.parts) if (['running', 'pending'].includes(part.status)) part.status = event.error ? 'failed' : 'cancelled'
      if (event.error) state.error = { message: event.error, at, ...(event.stopped ? { stopped: true } : {}), ...(event.code ? { code: event.code } : {}), ...(event.limit ? { limit: event.limit } : {}) }
      else delete state.error
      break
  }
  return state
}

export const emptyTranscript = () => ({ messages: [], interactions: [], run: null })
