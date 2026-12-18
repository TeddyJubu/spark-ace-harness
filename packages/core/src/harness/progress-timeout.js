export const PROGRESS_TIMEOUT_MS = 120000
export const RESPONSE_TIMEOUT_MS = 600000
export const STREAM_STALL_MS = 90000
const HEARTBEAT_MS = 1000
const FROZEN_GAP_MS = 5000

// One owner for the run watchdog. Output renews the budget; approvals can nest.
// Budgets count only time this process could run. Windows timers keep counting while the
// machine sleeps (modern standby sends no suspend event), so a deadline can expire the moment
// it wakes. A heartbeat gap the process could not have run through is frozen time, not a stall.
export function progressTimeout({ timeoutMs = PROGRESS_TIMEOUT_MS, responseTimeoutMs = RESPONSE_TIMEOUT_MS, stallMs = STREAM_STALL_MS, onTimeout }) {
  for (const value of [timeoutMs, responseTimeoutMs]) if (!Number.isSafeInteger(value) || value < 1) throw new Error('内核超时参数无效')
  let timer, paused = 0, closed = false, waiting = false, streaming = false, frozen = 0, last = performance.now()
  const sample = () => {
    const now = performance.now()
    if (now - last > FROZEN_GAP_MS) frozen += now - last - HEARTBEAT_MS
    last = now
  }
  const heartbeat = setInterval(sample, HEARTBEAT_MS)
  heartbeat.unref?.()
  const clear = () => { clearTimeout(timer); timer = null }
  const stop = () => { closed = true; clear(); clearInterval(heartbeat) }
  const arm = () => {
    clear()
    if (closed || paused) return
    sample()
    const duration = streaming ? stallMs : waiting ? responseTimeoutMs : timeoutMs, started = performance.now(), frozenBefore = frozen
    const expire = () => {
      sample()
      const slept = frozen - frozenBefore, remaining = duration - (performance.now() - started - slept)
      if (slept && remaining > 0) { timer = setTimeout(expire, remaining); return }
      stop()
      const seconds = Math.ceil(duration / 1000), time = seconds >= 60 && seconds % 60 === 0 ? `${seconds / 60} 分钟` : `${seconds} 秒`
      const error = new Error(`${streaming ? '模型输出停滞超时' : waiting ? '等待模型或工具响应超时' : '内核无进展超时'}（连续 ${time} 未收到新进展），本轮已停止`)
      error.code = 'HARNESS_IDLE_TIMEOUT'
      onTimeout(error)
    }
    timer = setTimeout(expire, duration)
    timer.unref?.()
  }
  arm()
  return {
    reportProgress() { waiting = false; streaming = false; arm() },
    waitForResponse() { waiting = true; streaming = false; arm() },
    // While model tokens are flowing, a stalled stream is caught by the shorter stall budget.
    reportStreaming() { waiting = true; streaming = true; arm() },
    pauseTimeout() { paused++; clear() },
    resumeTimeout() { if (!paused) return; if (--paused === 0) { waiting = true; streaming = false; arm() } },
    close: stop,
  }
}
