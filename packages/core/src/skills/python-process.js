import { spawn } from 'node:child_process'

// One JSON request on stdin, one JSON result on stdout; stderr carries the failure.
export async function pythonProcess({ python, args, directory, environment, signal }, input = '') {
  signal?.throwIfAborted()
  const child = spawn(python, ['-I', '-B', '-X', 'utf8', ...args], { cwd: directory, env: environment, signal, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })
  const stdout = [], stderr = []
  child.stdout.on('data', bytes => stdout.push(bytes))
  child.stderr.on('data', bytes => stderr.push(bytes))
  const completion = new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('close', code => resolve(code))
    child.stdin.on('error', reject)
  })
  child.stdin.end(input)
  const code = await completion
  signal?.throwIfAborted()
  if (code !== 0) throw new Error(Buffer.concat(stderr).toString('utf8') || 'Python execution failed: ' + code)
  return Buffer.concat(stdout).toString('utf8')
}
