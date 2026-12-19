import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import fsSync from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:http'
import { SparkACEHarness, RUN_LIMITS, runLimitExceeded, runLimitError } from '../src/engine/engine.js'

const resources = fileURLToPath(new URL('../../../resources/', import.meta.url))

async function startServer(handler) {
  const server = createServer(handler)
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve) })
  return { url: `http://127.0.0.1:${server.address().port}`, close: () => new Promise(resolve => { server.closeAllConnections?.(); server.close(resolve) }) }
}

async function tempDir(t) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'run-limits-'))
  t.after(() => fs.rm(dir, { recursive: true, force: true }))
  return dir
}

async function preparedEngine(t, modelServer) {
  const dir = await tempDir(t)
  const resourcesDir = path.join(dir, 'resources')
  await fs.mkdir(path.join(resourcesDir, 'bin', `${process.platform}-${process.arch}`), { recursive: true })
  for (const name of ['skills', 'python', 'local-model']) await fs.symlink(path.join(resources, name), path.join(resourcesDir, name))
  await fs.writeFile(path.join(resourcesDir, 'bin', `${process.platform}-${process.arch}`, 'uv'), '#!/bin/sh\nexit 1\n', { mode: 0o755 })
  const dataDir = path.join(dir, 'data')
  const pythonDir = path.join(dataDir, 'runtime/python')
  await fs.mkdir(path.join(pythonDir, 'bin'), { recursive: true })
  const python = execFileSync('python3', ['-c', 'import sys; print(sys.executable)'], { encoding: 'utf8' }).trim()
  await fs.symlink(python, path.join(pythonDir, 'bin/python'))
  const lock = await fs.readFile(path.join(resources, 'python/requirements.lock'))
  await fs.writeFile(path.join(pythonDir, '.sparkaceharness-lock.json'), JSON.stringify({ sha256: createHash('sha256').update(lock).digest('hex') }))
  const workspace = path.join(dir, 'workspace')
  await fs.mkdir(workspace, { recursive: true })
  await fs.writeFile(path.join(dataDir, 'settings.json'), JSON.stringify({
    model: { source: 'custom', baseUrl: `${modelServer.url}/v1`, modelId: 'mock', contextWindow: 8192, outputTokenLimit: 4096 },
    toolMode: 'full', workspace, disabledSkills: [],
  }))
  return SparkACEHarness.open({ dataDir, resourcesDir })
}

test('run limit verdicts cover steps and cumulative tokens with generous defaults', () => {
  assert.deepEqual(RUN_LIMITS, { wallMs: 30 * 60 * 1000, steps: 60, tokens: 1_500_000 })
  assert.equal(runLimitExceeded({ steps: 0, tokens: 0 }), null)
  assert.equal(runLimitExceeded({ steps: RUN_LIMITS.steps, tokens: 0 }).kind, 'steps')
  assert.equal(runLimitExceeded({ steps: 1, tokens: RUN_LIMITS.tokens }).kind, 'tokens')
  const error = runLimitError(runLimitExceeded({ steps: RUN_LIMITS.steps, tokens: 0 }))
  assert.equal(error.code, 'HARNESS_RUN_LIMIT')
  assert.equal(error.limit, 'steps')
})

test('a streaming response is stopped at the wall-time ceiling and reported as a failed run', async t => {
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      requests++
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: 'working' } }] })}\n\n`)
      const timer = setInterval(() => {
        if (res.writableEnded) return
        res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { content: '.' } }] })}\n\n`)
      }, 100)
      res.on('close', () => clearInterval(timer))
    })
  })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })
  const conversation = await engine.createConversation({ workspace })
  const events = []
  for await (const event of engine.send({ conversationId: conversation.id, text: 'loop forever', limits: { wallMs: 10000 } })) events.push(event)
  assert.ok(requests >= 1, 'the capped run must reach the mocked streaming model endpoint')
  const finished = events.find(event => event.type === 'run.finished')
  assert.ok(finished?.error, 'a capped run must finish with an error, never as success')
  assert.equal(finished.code, 'HARNESS_RUN_LIMIT')
  assert.equal(finished.limit, 'time')
  assert.notEqual(finished.stopped, true, 'a capped run is a failure, not a user stop')
  assert.match(finished.error, /上限/)
})
