// Transport heartbeats, empty blocks and repeated snapshots are not model progress.
// Adapters call this only for changed product parts from their native mappers.
const runningTools = new WeakMap()

function activeTools(watchdog) {
  let active = runningTools.get(watchdog)
  if (!active) { active = new Set(); runningTools.set(watchdog, active) }
  return active
}

export function hasRunningTools(watchdog) {
  return Boolean(runningTools.get(watchdog)?.size)
}

function reportStreamingProgress(watchdog) {
  // Never downgrade a 10m response wait to 2m idle while a tool is still running.
  if (!hasRunningTools(watchdog)) watchdog.reportProgress()
}

// `responseWindow` as in reportKernelProgress: streaming text keeps the response window. Without it
// here, a text snapshot reset the edge run to the 2-minute idle window and a long tool call that
// Ollama holds back until complete stopped the run (PC-01, round 2 of 20261119).
export function reportPartProgress(event, watchdog, { responseWindow = false } = {}) {
  if (event.type !== 'part.snapshot') return
  const part = event.part
  const toolKey = part.id || '__anonymous_tool__'
  if (part.type === 'tool' && part.status === 'running') {
    activeTools(watchdog).add(toolKey)
    watchdog.waitForResponse()
    return
  }
  if (part.type === 'tool' && ['completed', 'failed', 'cancelled', 'interrupted'].includes(part.status)) {
    runningTools.get(watchdog)?.delete(toolKey)
    watchdog.waitForResponse()
    return
  }
  // Completed text/reasoning snapshots mark end-of-part, not active token streaming;
  // OpenCode can emit them right after a tool enters `running`.
  if ((['text', 'reasoning'].includes(part.type) && (!part.status || part.status === 'running') && part.text)
    || (part.type === 'tool' && (!part.status || part.status === 'pending') && part.input && part.input !== '{}')) {
    if (responseWindow) (watchdog.reportStreaming ?? watchdog.waitForResponse).call(watchdog); else reportStreamingProgress(watchdog)
  }
}

// The kernel does not publish a tool part until its arguments are complete. Its native
// argument deltas still prove progress while a large tool input is streaming.
// `responseWindow`: model output renews the response window instead of the short idle one. Local
// model services such as Ollama send a tool call only once its arguments are complete, so a long
// write after a sentence of text is minutes of normal silence, not a stalled kernel (PC-02 lost a
// run 2 minutes into one). The edge gateway caps the length of one response instead.
export function reportKernelProgress(event, watchdog, { responseWindow = false } = {}) {
  const update = event.assistantMessageEvent
  if (event.type === 'message_update' && (!event.message || event.message.role === 'assistant') && ['text_delta', 'thinking_delta', 'toolcall_delta'].includes(update?.type) && typeof update.delta === 'string' && update.delta.length) {
    if (responseWindow) (watchdog.reportStreaming ?? watchdog.waitForResponse).call(watchdog); else reportStreamingProgress(watchdog)
  }
}
