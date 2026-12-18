import { spawn } from 'node:child_process'

// Bounded output: a runaway script cannot exhaust memory before it is killed (leak #9).
export const MAX_STDOUT_BYTES = 16 * 1024 * 1024
export const MAX_STDERR_BYTES = 1024 * 1024

function killGroup(child, signal) {
  if (!child.pid) return
  try {
    if (process.platform === 'win32') child.kill(signal)
    else process.kill(-child.pid, signal)
  } catch { /* already exited */ }
}

// One JSON request on stdin, one JSON result on stdout; stderr carries the failure.
// The child runs in its own process group so a script that exits early cannot leave orphaned
// grandchildren behind (leak #25); EPIPE on stdin is expected and never rejects the result.
export async function pythonProcess({ python, args, directory, environment, signal }, input = '') {
  signal?.throwIfAborted()
  const child = spawn(python, ['-I', '-B', '-X', 'utf8', ...args], {
    cwd: directory, env: environment, signal, windowsHide: true,
    detached: process.platform !== 'win32', stdio: ['pipe', 'pipe', 'pipe'],
  })
  const stdout = [], stderr = []
  let stdoutBytes = 0, stderrBytes = 0, overflow = false
  child.stdout.on('data', bytes => {
    stdoutBytes += bytes.length
    if (stdoutBytes > MAX_STDOUT_BYTES) { overflow = true; killGroup(child, 'SIGKILL'); return }
    stdout.push(bytes)
  })
  child.stderr.on('data', bytes => {
    stderrBytes += bytes.length; stderr.push(bytes)
    while (stderrBytes > MAX_STDERR_BYTES && stderr.length > 1) stderrBytes -= stderr.shift().length
  })
  const closed = new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('exit', (code) => {
      // The process itself ended; stop anything it left in its process group, then let stdio close.
      killGroup(child, 'SIGTERM')
      const timer = setTimeout(() => killGroup(child, 'SIGKILL'), 150)
      timer.unref?.()
      const settle = () => { clearTimeout(timer); killGroup(child, 'SIGKILL'); resolve(code) }
      if (child.exitCode !== null && child.stdout.readableEnded && child.stderr.readableEnded) settle()
      else child.once('close', settle)
    })
  })
  child.stdin.on('error', () => { /* EPIPE: the child exited without reading its input */ })
  child.stdin.end(input)
  const code = await closed
  signal?.throwIfAborted()
  if (overflow) throw new Error(`Python execution produced more than ${MAX_STDOUT_BYTES} bytes of output and was stopped`)
  if (code !== 0) throw new Error(Buffer.concat(stderr).toString('utf8') || 'Python execution failed: ' + code)
  return Buffer.concat(stdout).toString('utf8')
}
