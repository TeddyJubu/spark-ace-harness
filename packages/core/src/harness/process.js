import { spawn, execFile } from 'node:child_process'
import path from 'node:path'
import { progressTimeout, PROGRESS_TIMEOUT_MS, RESPONSE_TIMEOUT_MS } from './progress-timeout.js'
import { LineFrames } from './line-frames.js'
import { diagnosticDetail, windowsEnvironment } from '../util/environment.js'

export function childEnvironment(extra = {}, { platform = process.platform, environment = process.env } = {}) {
  const inherited = platform === 'win32' ? windowsEnvironment(environment, { user: true }) : {}
  for (const key of ['PATH','HOME','TMPDIR','TEMP','TMP','LANG','LC_ALL','TZ']) if (environment[key]) inherited[key] = environment[key]
  // Do not inherit model keys, proxy configuration or unrelated runtime overrides.
  const env = { ...inherited, ...extra }
  if (platform === 'win32') {
    // Without .EXE, PowerShell can open native commands in a separate window
    // instead of running them with stdout and stderr attached to the tool.
    const overrides = Object.keys(extra).filter(key => key.toUpperCase() === 'PATHEXT')
    const override = overrides[0]
    const pathExt = extra.PATHEXT ?? (override && extra[override]) ?? environment.PATHEXT ?? environment.PathExt ?? ''
    const extensions = pathExt.split(';').map(value => value.trim()).filter(Boolean)
    const configured = new Set(extensions.map(value => value.toUpperCase()))
    for (const extension of ['.COM', '.EXE', '.BAT', '.CMD']) if (!configured.has(extension)) extensions.push(extension)
    for (const key of overrides) delete env[key]
    env.PATHEXT = extensions.join(';')
    // Python 3.13 on Windows reads/writes pipes and open() in the ANSI code page (GBK on Chinese
    // systems). Scripts the agent writes would print bytes the host decodes as UTF-8 and save
    // Chinese files no other tool reads back. UTF-8 mode is the Python 3.15 default (PEP 686).
    env.PYTHONUTF8 ??= '1'
  }
  return env
}
export function launchProtocol({ executable, launcher, spawnProcess = spawn, args, cwd, env, signal, timeoutMs = PROGRESS_TIMEOUT_MS, responseTimeoutMs = RESPONSE_TIMEOUT_MS, input, closeInput = true, format = 'json', trackOutput = true, beforeStop, onTimeout }) {
  signal?.throwIfAborted()
  for (const value of [timeoutMs, responseTimeoutMs]) if (!Number.isSafeInteger(value) || value < 1) throw new Error('内核超时参数无效')
  const isScript = /\.(?:mjs|cjs|js)$/i.test(executable)
  const command = isScript ? process.execPath : executable
  const commandArgs = isScript ? [executable, ...args] : args
  const commandEnv = env
  // The protocol owns the progress watchdog; a backend wall clock must not kill
  // a healthy long conversation. Direct backend callers retain their time limit.
  const launched = launcher?.({ executable: command, args: commandArgs, cwd, env: commandEnv, signal, timeoutMs, timeoutMode: 'external' })
  const child = launcher ? launched?.child || launched : spawnProcess(command, commandArgs, {
    cwd, env: commandEnv,
    windowsHide: true, detached: process.platform !== 'win32', stdio: ['pipe','pipe','pipe'],
  })
  if (!child?.stdout || typeof child.once !== 'function') throw new Error('受限启动器未返回有效进程，已停止执行')
  let error = null, closed = false, timedOut = null, killTimer, watchdog
  const stderr = new OutputTail()
  const completion = new Promise(resolve => {
    child.once('error', () => { error = new Error('无法启动内核，请检查可执行文件路径及运行依赖'); closed = true; watchdog?.close(); clearTimeout(killTimer); resolve(-1) })
    child.once('close', code => {
      closed = true; watchdog?.close(); clearTimeout(killTimer); resolve(code)
    })
  })
  // Keep the end of stderr for diagnostics and the failure message; it is drained either way so
  // the kernel never blocks on a full pipe.
  child.stderr.on('data', bytes => stderr.push(bytes))
  child.stderr.on('error', () => {})
  child.stdin.on('error', () => {})
  const kill = sig => {
    if (closed || !child.pid) return
    try {
      if (process.platform === 'win32') execFile('taskkill', ['/pid', String(child.pid), '/T', '/F'], () => {})
      else process.kill(-child.pid, sig)
    } catch { /* process already exited */ }
  }
  let stopping = false
  const stop = () => {
    if (stopping || closed) return
    stopping = true
    const terminate = () => {
      if (launched?.terminate) { launched.terminate(); return }
      kill('SIGTERM'); killTimer ??= setTimeout(() => kill('SIGKILL'), 1000); killTimer.unref()
    }
    // Some runtimes detach tool processes; ask the native session to abort before killing its server.
    if (beforeStop) Promise.resolve().then(beforeStop).catch(() => {}).finally(terminate)
    else terminate()
  }
  watchdog = progressTimeout({ timeoutMs, responseTimeoutMs, onTimeout: timeout => { timedOut = timeout; onTimeout?.(timeout); stop() } })
  // Boot and first response are not streaming stalls. Switch to the shorter
  // idle budget only after actual protocol progress has arrived.
  watchdog.waitForResponse()
  const abort = () => stop()
  signal?.addEventListener('abort', abort, { once: true })
  if (signal?.aborted) stop()
  if (closeInput) child.stdin.end(input ?? '')
  else child.stdin.write(input ?? '')
  let closing
  const close = () => {
    if (!closing) {
      watchdog.close(); signal?.removeEventListener('abort', abort)
      stop()
      closing = completion.then(() => {})
    }
    return closing
  }
  async function* records() {
    const frames = new LineFrames()
    try {
      for await (const chunk of child.stdout) {
        for (const bytes of frames.push(chunk)) {
          const line = bytes.toString('utf8').replace(/\r$/, '')
          if (!line.trim()) continue
          if (format === 'lines') { yield line; continue }
          let event
          try { event = JSON.parse(line) } catch { throw new Error('内核返回了无效的 JSON 协议') }
          if (trackOutput) watchdog.reportProgress()
          yield event
        }
      }
      const code = await completion
      signal?.throwIfAborted()
      if (error) throw error
      if (timedOut) throw timedOut
      if (frames.takeRemainder().toString('utf8').trim()) throw new Error('内核返回了不完整的事件')
      if (code !== 0) throw new Error(`内核异常退出（${code ?? 'signal'}）${stderr.lastError() ? `：${stderr.lastError()}` : ''}`)
    } finally {
      await close()
    }
  }
  return { records: records(), completion, close, pauseTimeout: watchdog.pauseTimeout, resumeTimeout: watchdog.resumeTimeout, reportProgress: watchdog.reportProgress, waitForResponse: watchdog.waitForResponse, write: data => child.stdin.write(data), finish: () => child.stdin.end() }
}

// The last bytes a process wrote to stderr. Bounded, and never throws.
const TAIL_BYTES = 16 * 1024
export class OutputTail {
  constructor() { this.chunks = []; this.size = 0; this.bytes = 0 }
  push(bytes) {
    try {
      this.bytes += bytes.length
      if (bytes.length >= TAIL_BYTES) {
        // One large chunk is sliced to the tail instead of being kept whole.
        this.chunks = [bytes.subarray(bytes.length - TAIL_BYTES)]; this.size = TAIL_BYTES
        return
      }
      this.chunks.push(bytes); this.size += bytes.length
      while (this.size > TAIL_BYTES && this.chunks.length > 1) this.size -= this.chunks.shift().length
    } catch { /* Diagnostics must not interrupt a run. */ }
  }
  text() {
    try { return Buffer.concat(this.chunks).subarray(-TAIL_BYTES).toString('utf8') } catch { return '' }
  }
  // The line naming the failure, e.g. "Error: EPERM: operation not permitted, lstat 'C:\\'".
  lastError() {
    const lines = this.text().split(/\r?\n/).map(line => line.trim()).filter(Boolean)
    const line = lines.findLast(value => /^(?:\w*Error|Uncaught|FATAL|panic)\b|Error:/.test(value)) || lines.at(-1) || ''
    return diagnosticDetail(line.slice(0, 300)) || ''
  }
}
