import { execFile, spawn } from 'node:child_process'
import fsSync from 'node:fs'
import { createServer } from 'node:http'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

export const resources = fileURLToPath(new URL('../../../../resources/', import.meta.url))
export const repoRoot = fileURLToPath(new URL('../../../../', import.meta.url))
const exec = promisify(execFile)

// The prepared skill environment (openpyxl, duckdb, python-docx, pypdf, markdown-it-py, jsonschema).
const localVenv = path.join(os.homedir(), '.sparkaceharness', 'runtime', 'python', 'bin', 'python')
export const PYTHON = process.env.SPARKACEHARNESS_TEST_PYTHON || (fsSync.existsSync(localVenv) ? localVenv : ['/usr/bin/python3', '/usr/local/bin/python3'].find(candidate => fsSync.existsSync(candidate)) || 'python3')

export async function tempDir(t, prefix = 'm5-') {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix))
  t.after(() => fs.rm(dir, { recursive: true, force: true }))
  return dir
}

/** Runs a Python script file with the skill environment, returning parsed JSON stdout. */
export async function runPython(script, { cwd, env = {}, args = [], raw = false, timeout = 120000 } = {}) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'm5-py-'))
  const file = path.join(dir, 'script.py')
  await fs.writeFile(file, script, 'utf8')
  try {
    const { stdout } = await exec(PYTHON, ['-I', '-B', '-X', 'utf8', file, ...args], {
      cwd, env: { ...process.env, PYTHONIOENCODING: 'utf-8', ...env }, maxBuffer: 32 * 1024 * 1024, timeout,
    })
    return raw ? stdout : JSON.parse(stdout.trim().split('\n').pop())
  } finally {
    await fs.rm(dir, { recursive: true, force: true })
  }
}

/** Runs Python with -W always::ResourceWarning and returns { stdout, stderr, code }. */
export function runPythonWarnings(script, { cwd, env = {}, args = [] } = {}) {
  return new Promise(async (resolve, reject) => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'm5-pyw-'))
    const file = path.join(dir, 'script.py')
    await fs.writeFile(file, script, 'utf8')
    const child = spawn(PYTHON, ['-I', '-B', '-X', 'utf8', '-W', 'always::ResourceWarning', file, ...args], {
      cwd, env: { ...process.env, PYTHONIOENCODING: 'utf-8', ...env }, stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stdout = '', stderr = ''
    child.stdout.on('data', b => { stdout += b })
    child.stderr.on('data', b => { stderr += b })
    child.once('error', reject)
    child.once('close', code => {
      fs.rm(dir, { recursive: true, force: true }).finally(() => resolve({ stdout, stderr, code }))
    })
  })
}

export async function startServer(handler) {
  const server = createServer(handler)
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve) })
  const url = `http://127.0.0.1:${server.address().port}`
  return { url, server, close: () => new Promise(resolve => { server.closeAllConnections?.(); server.close(resolve) }) }
}

export async function waitFor(check, { timeout = 4000, interval = 25 } = {}) {
  const deadline = Date.now() + timeout
  while (Date.now() < deadline) {
    if (await check()) return true
    await new Promise(resolve => setTimeout(resolve, interval))
  }
  return false
}

/** A fake kernel object for register* tests: records handlers and tools. */
export function fakeKernel({ activeTools = [] } = {}) {
  const handlers = new Map()
  const tools = new Map()
  const calls = { setActiveTools: [], appendEntry: [] }
  let active = [...activeTools]
  return {
    handlers, tools, calls,
    on(event, handler) { handlers.set(event, [...(handlers.get(event) || []), handler]) },
    emit(event, payload) { return (handlers.get(event) || []).map(handler => handler(payload, { sessionManager: { getBranch: () => [] } })) },
    registerTool(tool) { tools.set(tool.name, tool) },
    getActiveTools() { return [...active] },
    setActiveTools(names) { calls.setActiveTools.push(names); active = [...names] },
    appendEntry(customType, data) { calls.appendEntry.push({ customType, data }) },
  }
}
