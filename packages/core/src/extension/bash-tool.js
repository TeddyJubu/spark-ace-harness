import { createBashToolDefinition, createPowerShellToolDefinition } from '@earendil-works/pi-coding-agent'
import { execFile } from 'node:child_process'

// The kernel's bash has no default deadline. The host supplies the budget so every call
// is bounded by the tool itself; execution, streaming and process-tree cleanup
// stay in the kernel's official implementation.
export function bashBudget(env = process.env) {
  const defaultSeconds = Number(env.SPARKACEHARNESS_BASH_DEFAULT_TIMEOUT), maxSeconds = Number(env.SPARKACEHARNESS_BASH_MAX_TIMEOUT)
  if (!Number.isSafeInteger(defaultSeconds) || !Number.isSafeInteger(maxSeconds) || defaultSeconds < 1 || maxSeconds < defaultSeconds) throw new Error('The SparkACEHarness Bash timeout budget is missing')
  return { defaultSeconds, maxSeconds }
}

// SparkACEHarness gives a 1.7B model a shell on the user's own computer. In the 20261122 basic round a
// generated script appended to the sheet it was iterating and grew to 74 GB, freezing the machine
// for every other application. Any process the run started is stopped once it holds more than
// this much memory, and the model is told why; what the command does is never inspected.
export const MEMORY_LIMIT_MB = 4096
const MEMORY_CHECK_MS = 1000

/** Processes below `root` and their resident memory in KB, from one `ps` listing. */
export function descendants(listing, root) {
  const rows = listing.trim().split('\n').map(line => line.trim().split(/\s+/).map(Number)).filter(row => row.length >= 3 && row.every(Number.isFinite))
  const children = new Map()
  for (const [pid, ppid, rss] of rows) children.set(ppid, [...(children.get(ppid) || []), { pid, rss }])
  const found = [], queue = [root]
  while (queue.length) for (const child of children.get(queue.shift()) || []) { found.push(child); queue.push(child.pid) }
  return found
}

/** Watches the processes this harness started and stops any above `limitMb`; returns what it stopped. */
// The same `pid ppid rss-in-KB` rows on every platform: `ps` on macOS and Linux, a CIM query on Windows.
const WINDOWS_PROCESSES = 'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId) $($_.ParentProcessId) $([math]::Floor($_.WorkingSetSize / 1024))" }'
export const listProcesses = (platform = process.platform) => platform === 'win32'
  ? done => execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', WINDOWS_PROCESSES], { windowsHide: true }, done)
  : done => execFile('ps', ['-A', '-o', 'pid=,ppid=,rss='], { timeout: 5000 }, done)

export function watchMemory({ limitMb = MEMORY_LIMIT_MB, root = process.pid, every = MEMORY_CHECK_MS, list = listProcesses() } = {}) {
  const stopped = []
  let checking = false, closed = false
  const timer = setInterval(() => {
    if (checking || closed) return
    checking = true
    const check = (error, stdout) => {
      checking = false
      // A late ps callback after stop() must never signal a recycled PID.
      if (error || closed) return
      for (const { pid, rss } of descendants(stdout, root)) if (rss > limitMb * 1024) {
        try { process.kill(pid, 'SIGKILL'); stopped.push(Math.round(rss / 1024)) } catch { /* already gone */ }
      }
    }
    // The system can refuse a new process (spawn EPERM under load, basic round 3). That only
    // skips one check; thrown here it would end the whole kernel, which it did three times.
    try { list(check) } catch (error) { check(error) }
  }, every)
  timer.unref?.()
  return { stopped, stop: () => { closed = true; clearInterval(timer) } }
}

const size = mb => mb >= 1024 ? `${Math.round(mb / 1024)} GB` : `${mb} MB`
const memoryNote = (stopped, limitMb) => `\n\nA process used about ${size(Math.max(...stopped))}, exceeding the ${size(limitMb)} memory limit, and was stopped. Check for unbounded loops (such as appending to a collection while iterating over it) or loading too much data at once.`

export function registerBashTool(kernel, { cwd = process.cwd(), env = process.env, platform = process.platform, memoryLimitMb = MEMORY_LIMIT_MB } = {}) {
  // Windows commands run in the user's Git Bash (harness/windows-shell.js). Without it the same tool run through the kernel's PowerShell implementation:
  // the name stays `bash` so approval and blocked-command policies keep applying, and the
  // description tells the model to write PowerShell syntax.
  const { defaultSeconds, maxSeconds } = bashBudget(env)
  const windows = platform === 'win32', powershell = windows && !env.SPARKACEHARNESS_BASH_SHELL_PATH
  const native = powershell ? { ...createPowerShellToolDefinition(cwd), name: 'bash', label: 'bash' } : createBashToolDefinition(cwd, { shellPath: env.SPARKACEHARNESS_BASH_SHELL_PATH })
  const shellNote = powershell ? ' Bash is not available on this Windows machine: write PowerShell syntax (no heredoc, head, tail or grep; save multi-line scripts to a file and run it).'
    : windows ? ' Commands run in Git Bash on Windows: write paths with forward slashes (C:/Users/name/file.txt), never backslashes, and not as /c/Users/... the way pwd prints them: Python and other Windows programs cannot open /c/ paths.' : ''
  kernel.registerTool({
    ...native,
    description: `${native.description}${shellNote} Set timeout to the expected run time in seconds for every call. Without it the command stops after ${defaultSeconds} seconds; the maximum is ${maxSeconds} seconds.`,
    parameters: {
      ...native.parameters,
      properties: {
        ...native.parameters.properties,
        timeout: { type: 'number', exclusiveMinimum: 0, maximum: maxSeconds, description: `Timeout in seconds. Defaults to ${defaultSeconds}; maximum ${maxSeconds}.` },
      },
    },
    async execute(toolCallId, params, signal, onUpdate, ctx) {
      const run = () => native.execute(toolCallId, { ...params, timeout: params.timeout ?? defaultSeconds }, signal, onUpdate, ctx)
      if (platform === 'win32') return run()
      const memory = watchMemory({ limitMb: memoryLimitMb })
      try {
        const result = await run()
        if (memory.stopped.length) result.content = [...result.content, { type: 'text', text: memoryNote(memory.stopped, memoryLimitMb) }]
        return result
      } catch (error) {
        if (memory.stopped.length) error.message += memoryNote(memory.stopped, memoryLimitMb)
        throw error
      } finally {
        memory.stop()
      }
    },
  })
}
