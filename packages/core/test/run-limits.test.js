import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:http'
import { SparkACEHarness, RUN_LIMITS, runLimitExceeded, runLimitError } from '../src/engine/engine.js'

const resources = fileURLToPath(new URL('../../../resources/', import.meta.url))
const delay = ms => new Promise(resolve => setTimeout(resolve, ms))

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
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'run-limits-'))
  let engine = null
  t.after(async () => {
    try { await engine?.close().catch(() => {}) } finally { await fs.rm(dir, { recursive: true, force: true }) }
  })
  const resourcesDir = path.join(dir, 'resources')
  const binDir = path.join(resourcesDir, 'bin', `${process.platform}-${process.arch}`)
  await fs.mkdir(binDir, { recursive: true })
  const linkType = process.platform === 'win32' ? 'junction' : 'dir'
  for (const name of ['skills', 'python', 'local-model']) await fs.symlink(path.join(resources, name), path.join(resourcesDir, name), linkType)
  await fs.writeFile(path.join(binDir, process.platform === 'win32' ? 'uv.exe' : 'uv'), '', { mode: 0o755 })
  const dataDir = path.join(dir, 'data')
  const pythonDir = path.join(dataDir, 'runtime/python')
  const pythonBin = path.join(pythonDir, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
  await fs.mkdir(path.dirname(pythonBin), { recursive: true })
  await fs.writeFile(pythonBin, '', { mode: 0o755 })
  const lock = await fs.readFile(path.join(resources, 'python/requirements.lock'))
  await fs.writeFile(path.join(pythonDir, '.sparkaceharness-lock.json'), JSON.stringify({ sha256: createHash('sha256').update(lock).digest('hex') }))
  const workspace = path.join(dir, 'workspace')
  await fs.mkdir(workspace, { recursive: true })
  await fs.writeFile(path.join(dataDir, 'settings.json'), JSON.stringify({
    model: { source: 'custom', baseUrl: `${modelServer.url}/v1`, modelId: 'mock', contextWindow: 131072, outputTokenLimit: 4096 },
    toolMode: 'full', workspace, disabledSkills: [],
  }))
  engine = await SparkACEHarness.open({ dataDir, resourcesDir })
  return engine
}

function sendSse(res, chunks) {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' })
  for (const chunk of chunks) res.write(`data: ${JSON.stringify(chunk)}\n\n`)
  res.end('data: [DONE]\n\n')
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

test('a multi-turn tool loop trips the step limit even when the provider emits no usage', async t => {
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      const turn = ++requests
      const callId = `call_${turn}`
      // Turn 1 omits `usage` completely; turn 2 sends an all-zero placeholder. In both cases
      // KernelEvents omits `message.usage`, so the step cap must count completed model turns directly.
      sendSse(res, [
        {
          id: `chatcmpl-${turn}`, object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: callId, type: 'function', function: { name: 'ls', arguments: '{}' } }] }, finish_reason: null }],
        },
        {
          id: `chatcmpl-${turn}`, object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }],
          ...(turn === 2 ? { usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 } } : {}),
        },
      ])
    })
  })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })
  const conversation = await engine.createConversation({ workspace })
  const events = []
  for await (const event of engine.send({ conversationId: conversation.id, text: 'keep listing workspace', limits: { steps: 2 } })) events.push(event)
  assert.equal(requests, 2, 'the run must stop after reaching the 2-step limit instead of continuing to turn 3')
  assert.equal(events.filter(event => event.type === 'message.usage').length, 0, 'the mock provider emits no usage')
  const finished = events.find(event => event.type === 'run.finished')
  assert.ok(finished?.error, 'a step-capped run must finish with an error')
  assert.equal(finished.code, 'HARNESS_RUN_LIMIT')
  assert.equal(finished.limit, 'steps')
  assert.notEqual(finished.stopped, true, 'a step-capped run is a failure, not a user stop')
  assert.match(finished.error, /步数/)
})

test('a normal final answer on the last allowed step succeeds instead of tripping the step limit', async t => {
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      requests++
      sendSse(res, [
        {
          id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: { role: 'assistant', content: 'done' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          usage: { prompt_tokens: 40, completion_tokens: 5, total_tokens: 45 },
        },
      ])
    })
  })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })
  const conversation = await engine.createConversation({ workspace })
  const events = []
  for await (const event of engine.send({ conversationId: conversation.id, text: 'answer once', limits: { steps: 1 } })) events.push(event)
  assert.equal(requests, 1)
  const finished = events.find(event => event.type === 'run.finished')
  assert.equal(finished?.error, undefined, 'a final stop on the last allowed step must complete successfully')
  assert.equal(finished?.code, undefined)
})

test('a tool call on the last allowed step trips the step limit because another turn is required', async t => {
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      const turn = ++requests
      sendSse(res, [
        {
          id: `chatcmpl-${turn}`, object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: `call_${turn}`, type: 'function', function: { name: 'ls', arguments: '{}' } }] }, finish_reason: null }],
        },
        {
          id: `chatcmpl-${turn}`, object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }],
        },
      ])
    })
  })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })
  const conversation = await engine.createConversation({ workspace })
  const events = []
  for await (const event of engine.send({ conversationId: conversation.id, text: 'keep listing workspace', limits: { steps: 1 } })) events.push(event)
  assert.equal(requests, 1, 'the run must not make a second model request after a tool call on the last allowed step')
  const finished = events.find(event => event.type === 'run.finished')
  assert.ok(finished?.error, 'a tool loop that needs another model turn must finish with an error')
  assert.equal(finished.code, 'HARNESS_RUN_LIMIT')
  assert.equal(finished.limit, 'steps')
  assert.notEqual(finished.stopped, true, 'a step-capped run is a failure, not a user stop')
  assert.match(finished.error, /步数/)
})

test('completed model turns are not double-counted when the provider also reports usage', async t => {
  let requests = 0
  const modelServer = await startServer((req, res) => {
    req.resume()
    req.on('end', () => {
      const turn = ++requests
      if (turn === 1) {
        sendSse(res, [
          {
            id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: 'mock',
            choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'ls', arguments: '{}' } }] }, finish_reason: null }],
          },
          {
            id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: 'mock',
            choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }],
            usage: { prompt_tokens: 40, completion_tokens: 10, total_tokens: 50 },
          },
        ])
        return
      }
      sendSse(res, [
        {
          id: 'chatcmpl-2', object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: { role: 'assistant', content: 'done' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-2', object: 'chat.completion.chunk', created: 1, model: 'mock',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          usage: { prompt_tokens: 50, completion_tokens: 10, total_tokens: 60 },
        },
      ])
    })
  })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })
  const conversation = await engine.createConversation({ workspace })
  const events = []
  // 2 model turns with usage reported on both: if steps were counted on both message_end and
  // message.usage, 2 turns would count as 4 steps and prematurely trip steps: 3.
  for await (const event of engine.send({ conversationId: conversation.id, text: 'list once and finish', limits: { steps: 3, tokens: 10_000 } })) events.push(event)
  assert.equal(requests, 2)
  assert.equal(events.filter(event => event.type === 'message.usage').length, 2)
  const finished = events.find(event => event.type === 'run.finished')
  assert.equal(finished?.error, undefined, 'two completed turns with usage must not trip a 3-step limit')
})

test('wall budget starts after shared Python preparation completes and still enforces the execution cap', async t => {
  const modelServer = await startServer((req, res) => { req.resume(); res.writeHead(200); res.end() })
  t.after(() => modelServer.close())
  const engine = await preparedEngine(t, modelServer)
  t.after(() => engine.close().catch(() => {}))
  const workspace = path.join(await tempDir(t), 'ws')
  await fs.mkdir(workspace, { recursive: true })

  // Simulate one-time shared Python preparation taking longer than the execution wall cap (260 ms > 150 ms).
  let prepareCalls = 0, prepareFinishedAt = 0
  engine.python.ready = async () => 'pending-digest'
  engine.python.prepare = async ({ onProgress } = {}) => {
    prepareCalls++
    onProgress?.('preparing test python')
    await delay(260)
    prepareFinishedAt = Date.now()
    return engine.python
  }

  // 1) Setup exceeds wallMs (260 ms > 150 ms), yet fast execution (30 ms) completes cleanly without burning budget.
  let seenAbortedAtStart = null
  engine.harness = {
    async *run({ signal }) {
      seenAbortedAtStart = signal.aborted
      await delay(30)
      signal.throwIfAborted()
    },
  }
  const conv1 = await engine.createConversation({ workspace })
  const events1 = []
  for await (const event of engine.send({ conversationId: conv1.id, text: 'fast execution after slow setup', limits: { wallMs: 150 } })) events1.push(event)
  assert.equal(prepareCalls, 1)
  assert.equal(seenAbortedAtStart, false, 'execution must start with an un-aborted signal even when setup exceeded wallMs')
  assert.equal(events1.find(event => event.type === 'run.finished')?.error, undefined, 'setup time must not fail a fast execution turn')

  // 2) Setup again takes 260 ms, then a stalled execution loop is stopped after ~150 ms of execution time.
  let abortedDuringExecution = false
  seenAbortedAtStart = null
  engine.harness = {
    async *run({ signal }) {
      seenAbortedAtStart = signal.aborted
      await new Promise((_, reject) => {
        if (signal.aborted) return reject(signal.reason)
        signal.addEventListener('abort', () => { abortedDuringExecution = true; reject(signal.reason) }, { once: true })
      })
    },
  }
  const conv2 = await engine.createConversation({ workspace })
  const events2 = []
  const startedAt = Date.now()
  for await (const event of engine.send({ conversationId: conv2.id, text: 'stalled execution after slow setup', limits: { wallMs: 150 } })) events2.push(event)
  const endedAt = Date.now()
  const finished2 = events2.find(event => event.type === 'run.finished')
  assert.equal(prepareCalls, 2)
  assert.equal(seenAbortedAtStart, false, 'wall timer must not fire before execution begins')
  assert.equal(abortedDuringExecution, true, 'wall timer must abort execution once the execution budget expires')
  assert.ok(endedAt - prepareFinishedAt >= 120, `expected execution wall cap to run after setup (got ${endedAt - prepareFinishedAt} ms)`)
  assert.ok(endedAt - startedAt >= 360, `expected setup + execution wall budget (got ${endedAt - startedAt} ms)`)
  assert.equal(finished2?.code, 'HARNESS_RUN_LIMIT')
  assert.equal(finished2?.limit, 'time')
  assert.notEqual(finished2?.stopped, true)
})
