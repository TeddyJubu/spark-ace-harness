
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { PythonEnvironment } from '../src/skills/python-env.js'

async function fixture(t) {
  const root = await fs.mkdtemp(path.join(process.env.SPARKACE_TEST_TMP || os.tmpdir(), 'privacy-python-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const requirements = path.join(root, 'requirements.lock')
  await fs.writeFile(requirements, '# synthetic test lock\n')
  const preload = path.join(root, 'fake-uv.cjs')
  await fs.writeFile(preload, [
    "const fs = require('node:fs')",
    "const path = require('node:path')",
    "const args = [path.basename(process.argv[1]), ...process.argv.slice(2)]",
    "if (process.env.UV_FAKE_BLOCK === 'yes') Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 4000)",
    "const { UV_CACHE_DIR: cache, UV_PYTHON_INSTALL_DIR: managed } = process.env",
    "fs.appendFileSync(process.env.UV_FAKE_TRACE, JSON.stringify({ args, cache, managed }) + '\\n')",
    "if (args[0] === 'venv') {",
    "  const exe = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'",
    "  const file = path.join(args[1], exe)",
    "  fs.mkdirSync(path.dirname(file), { recursive: true })",
    "  fs.writeFileSync(file, '')",
    "}",
    "console.log('synthetic uv output')",
    "process.exit(0)",
  ].join('\n'))
  const trace = path.join(root, 'trace.jsonl')
  const options = {
    root: path.join(root, 'privacy-dependencies'), requirements, uv: process.execPath,
    uvEnv: { NODE_OPTIONS: '--require=' + JSON.stringify(preload), UV_FAKE_TRACE: trace },
  }
  return { root, requirements, trace, options }
}

test('shares managed interpreter and cache while retaining a distinct venv and lock marker', async t => {
  const { root, requirements, trace, options } = await fixture(t)
  const shared = path.join(root, 'runtime')
  const setup = new PythonEnvironment({ ...options, uvStorageRoot: shared })
  const phases = [], raw = []
  const [first, second] = await Promise.all([
    setup.prepare({ onPhase: phase => phases.push(phase), onProgress: detail => raw.push(detail) }),
    setup.prepare(),
  ])
  assert.equal(first, setup)
  assert.equal(second, setup)
  assert.deepEqual(phases, ['python_runtime', 'python_dependencies'])
  assert.ok(raw.some(line => line.includes('synthetic uv output')))
  const calls = (await fs.readFile(trace, 'utf8')).trim().split('\n').map(line => JSON.parse(line))
  assert.equal(calls.length, 2)
  for (const call of calls) {
    assert.equal(call.managed, path.join(shared, 'uv-python'))
    assert.equal(call.cache, path.join(shared, 'uv-cache'))
  }
  assert.equal(calls[0].args[1], path.join(options.root, 'python'))
  assert.ok(calls[1].args.includes('--require-hashes'))
  const marker = JSON.parse(await fs.readFile(path.join(options.root, 'python', '.sparkaceharness-lock.json'), 'utf8'))
  assert.equal(marker.sha256, createHash('sha256').update(await fs.readFile(requirements)).digest('hex'))
  await setup.prepare()
  assert.equal((await fs.readFile(trace, 'utf8')).trim().split('\n').length, 2)
})

test('preparation timeout cancels uv and a later prepare gets its own timer', async t => {
  const { options } = await fixture(t)
  options.uvEnv.UV_FAKE_BLOCK = 'yes'
  const setup = new PythonEnvironment({ ...options, prepareTimeoutMs: 2000 })
  await assert.rejects(setup.prepare(), { name: 'TimeoutError' })
  options.uvEnv.UV_FAKE_BLOCK = 'no'
  assert.equal(await setup.prepare(), setup)
})

test('parent abort cancels preparation even when its optional timeout is disabled', async t => {
  const { options } = await fixture(t)
  options.uvEnv.UV_FAKE_BLOCK = 'yes'
  const abort = new AbortController()
  const setup = new PythonEnvironment({ ...options, signal: abort.signal })
  const preparing = setup.prepare()
  abort.abort()
  await assert.rejects(preparing, { name: 'AbortError' })
})

test('ignores a PyPI simple index mistakenly configured as UV_PYTHON_INSTALL_MIRROR', async t => {
  const { root, options } = await fixture(t)
  const mirrorTrace = path.join(root, 'mirror.txt')
  const preload = path.join(root, 'fake-uv-mirror.cjs')
  await fs.writeFile(preload, [
    "const fs = require('node:fs')",
    "const path = require('node:path')",
    "const args = [path.basename(process.argv[1]), ...process.argv.slice(2)]",
    "fs.appendFileSync(process.env.UV_MIRROR_TRACE, String(process.env.UV_PYTHON_INSTALL_MIRROR || '') + '\\n')",
    "if (args[0] === 'venv') {",
    "  const exe = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'",
    "  const file = path.join(args[1], exe)",
    "  fs.mkdirSync(path.dirname(file), { recursive: true })",
    "  fs.writeFileSync(file, '')",
    "}",
    "process.exit(0)",
  ].join('\n'))
  const setup = new PythonEnvironment({
    ...options,
    uvEnv: {
      NODE_OPTIONS: '--require=' + JSON.stringify(preload),
      UV_MIRROR_TRACE: mirrorTrace,
      UV_PYTHON_INSTALL_MIRROR: 'https://mirrors.aliyun.com/pypi/simple/',
    },
  })
  await setup.prepare()
  const lines = (await fs.readFile(mirrorTrace, 'utf8')).trim().split('\n')
  assert.ok(lines.every(line => line === ''), 'PyPI /simple/ URL must be stripped from UV_PYTHON_INSTALL_MIRROR')
})
