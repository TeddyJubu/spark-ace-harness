import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'
import { LlamaRuntime } from '../src/model/llama-runtime.js'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { inferenceArguments, inferenceLayouts, localModelSettings } from '../src/model/local-model.js'
import { registerStreamGuard } from '../src/extension/stream-guard.js'
import { createEdgeModelGateway } from '../src/model/edge-model-gateway.js'
import { downloadModelFile } from '../src/model/model-files.js'
import { LocalModelGateway } from '../src/model/local-gateway.js'
import { LocalModelService, parseDevices } from '../src/model/local-model-service.js'

const model = { id: 'spark-x2.6-1.7b', files: [{ name: 'main.gguf', size: 4, sha256: createHash('sha256').update('main').digest('hex') }] }
const settings = { device: 'Vulkan0', gpuLayers: 'auto', contextWindow: 32768, outputTokenLimit: 8192, threads: 'auto', idleSeconds: 600 }
const listing = 'Vulkan0: Arc (8000 MiB, 6000 MiB free)\nVulkan1: other (8000 MiB, 6000 MiB free)'
const devices = parseDevices(listing + '\nspark-kv Vulkan0 vendor=8086 pci=7d55 driver=1660862 q8=1 v8=1 dspark=1\nspark-kv Vulkan1 vendor=1002 pci=13c0 driver=8388961 q8=1 v8=1 dspark=0')

test('KV options follow the selected adapters, runtime generation, and explicit settings', () => {
  const layouts = overrides => inferenceLayouts(model, { ...settings, ...overrides }, devices).layouts
  assert.deepEqual(layouts({}), ['token32', 'q8', 'default'])
  assert.deepEqual(layouts({ device: 'Vulkan1' }), ['token32', 'q8', 'default'])
  assert.deepEqual(layouts({ device: 'Vulkan1', kvCache: 'token32' }), ['token32', 'q8', 'default'])
  assert.deepEqual(layouts({ device: 'Vulkan0,Vulkan1' }), ['token32', 'q8', 'default'])
  assert.deepEqual(layouts({ device: 'Vulkan0,Vulkan2' }), ['default'])
  assert.deepEqual(layouts({ device: 'Vulkan2', kvCache: 'q8' }), ['default'])
  assert.deepEqual(layouts({ device: 'none', gpuLayers: 0 }), ['default'])
  assert.deepEqual(layouts({ kvCache: 'f16' }), ['default'])
  assert.deepEqual(inferenceLayouts(model, settings, parseDevices(listing)).layouts, ['default'])
  assert.equal(inferenceLayouts({ id: 'other-local-model' }, settings, devices).layouts[0], 'token32')
  assert.deepEqual(layouts({ kvCache: 'q8' }), ['q8', 'default'])
  assert.deepEqual(layouts({ contextWindow: 1048577 }), ['q8', 'default'])
  const withDraft = { ...model, draft: {} }
  const plan = (device, adapters = devices) => inferenceLayouts(withDraft, { ...settings, device }, adapters)
  assert.equal(plan('Vulkan0').draftDevice, 'Vulkan0')
  assert.equal(plan('Vulkan1').draftDevice, null)
  assert.equal(plan('Vulkan0,Vulkan1').draftDevice, null)
  for (const vendor of ['8086', '10de', '1002', 'ffff']) {
    const listed = caps => parseDevices(`${listing}\nspark-kv Vulkan1 vendor=${vendor} pci=aaaa driver=43 ${caps}`)
    assert.deepEqual(plan('Vulkan1', listed('q8=1 v8=1 dspark=0')).layouts, ['token32', 'q8', 'default'])
    assert.deepEqual(plan('Vulkan1', listed('q8=1 v8=0 dspark=0')).layouts, ['q8', 'default'])
    assert.deepEqual(plan('Vulkan1', listed('q8=0 v8=0 dspark=0')).layouts, ['default'])
    const legacy = plan('Vulkan1', listed('q8=1 v8=1 auto_v8=1'))
    assert.deepEqual(legacy.layouts, ['q8', 'default'])
    assert.equal(legacy.draftDevice, null)
    assert.equal(legacy.driver, '43')
  }
  // Apple Metal (MTL0): flash attention + Q8 KV instead of the runtime default.
  assert.deepEqual(plan('MTL0', [{ id: 'MTL0' }]).layouts, ['q8', 'default'])
  const mixed = structuredClone(devices)
  mixed[0].kv.v8 = false
  assert.deepEqual(plan('Vulkan0,Vulkan1', mixed).layouts, ['q8', 'default'])
  assert.deepEqual(plan('Vulkan1', mixed).layouts, ['token32', 'q8', 'default'])
  assert.deepEqual(inferenceArguments('q8').slice(6), ['--cache-type-k-swa', 'f16', '--cache-type-v-swa', 'f16', '--no-kv-v-token32'])
})

test('warmup requires both V8 dispatches on the selected device and remembers an engine Q8 downgrade', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-warmup-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  let logs
  const runtime = new LlamaRuntime({ root, directory: root,
    spawnImpl: () => {
      const child = new EventEmitter()
      child.stdout = new PassThrough()
      child.stderr = new PassThrough()
      child.kill = () => child.emit('close', 0)
      queueMicrotask(() => { for (const chunk of logs) child.stderr.write(chunk) })
      return child
    },
    fetchImpl: async () => Response.json({ total_slots: 1, default_generation_settings: { n_ctx: settings.contextWindow } }),
  })
  runtime.executable = async () => 'llama-server'
  t.after(() => runtime.stop())
  const start = () => runtime.start({ model, filename: 'main.gguf', settings: { ...settings, device: 'Vulkan1' }, layout: 'token32' })
  const pack = 'token32 V8 enabled\nVulkan1: dispatched VPLANE_PACK_V8\n'
  const noise = 'diagnostic line\n'.repeat(2000)
  logs = [pack, 'Vulkan0: dispatched flash_attn_vplane_q8 (f16)\n']
  await assert.rejects(start(), /打包和注意力/)
  assert.equal(runtime.current, null)
  logs = [pack, noise, 'Vulkan1 KV buffer size = 256 MiB\nVulkan1: dispatched flash_attn_', 'vplane_q8 (f16)\n']
  assert.equal((await start()).layout, 'token32')
  assert.equal(runtime.snapshot().device, 'Vulkan1')
  await runtime.stop()
  logs = ['token32 unavailable for context, cache types, or layer placement\n', noise]
  const downgraded = await start()
  assert.equal(downgraded.layout, 'q8')
  assert.match(downgraded.kvFallback, /层放置/)
})

test('the edge gateway preserves sampling, output limits and tools for every turn', async t => {
  const received = []
  const upstream = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    received.push(JSON.parse(Buffer.concat(chunks).toString()))
    res.setHeader('content-type', 'application/json')
    res.end('{}')
  })
  await new Promise(resolve => upstream.listen(0, '127.0.0.1', resolve))
  t.after(() => upstream.close())
  const profile = { baseUrl: 'http://127.0.0.1:' + upstream.address().port + '/v1' }
  const relay = await createEdgeModelGateway({ profile })
  t.after(() => relay.close())
  const tools = [{ type: 'function', function: { name: 'read' } }]
  for (const message of [{ role: 'user', content: 'Write a 1,500-word story.' }, { role: 'tool', content: 'Tool result' }]) {
    const res = await fetch(relay.profile.baseUrl + '/chat/completions', {
      method: 'POST', headers: { authorization: 'Bearer ' + relay.providerKey },
      body: JSON.stringify({ messages: [message], tools, temperature: 0, max_tokens: 64 }),
    })
    assert.equal(res.status, 200)
    await res.text()
  }
  for (const body of received) {
    assert.deepEqual(body.tools, tools)
    assert.equal(body.temperature, 0)
    assert.equal(body.max_tokens, 64)
    assert.equal(body.reasoning_effort, undefined)
  }
  assert.deepEqual(received.map(body => body.messages[0].role), ['user', 'tool'])
  assert.throws(() => localModelSettings({ ...settings, generationAcceleration: 'false' }))
})

test('the stream guard ends text-only replies at the output cap', () => {
  const events = new Map()
  let tools = []
  registerStreamGuard({ getActiveTools: () => tools, on: (name, handler) => events.set(name, handler) })
  const message = { role: 'assistant', stopReason: 'length', content: [{ type: 'text', text: 'A complete paragraph.' }] }
  events.get('message_end')({ message })
  assert.equal(events.get('agent_before_settle')({ entries: [] }), undefined)
  tools = ['read']
  events.get('message_end')({ message })
  assert.equal(events.get('agent_before_settle')({ entries: [] }).continue, true)
})

test('the gateway retries a stream that fails before its first bytes', async t => {
  let attempts = 0, released = false
  const body = 'data: {"choices":[]}\n\ndata: [DONE]\n\n'
  const gateway = new LocalModelGateway({
    acquire: async () => ({
      runtime: { baseURL: 'http://127.0.0.1:1/v1', token: 'stub' },
      retry: async () => attempts === 1,
      release: () => { released = true },
    }),
    fetchImpl: async () => ++attempts === 1
      ? new Response(new ReadableStream({ start: controller => controller.error(new Error('GPU worker stopped')) }))
      : new Response(body, { headers: { 'content-type': 'text/event-stream' } }),
  })
  const endpoint = await gateway.start()
  t.after(() => gateway.stop())
  const response = await fetch(endpoint.baseURL + '/chat/completions', {
    method: 'POST', headers: { authorization: 'Bearer ' + endpoint.token }, body: JSON.stringify({ model: model.id }),
  })
  assert.equal(response.status, 200)
  assert.equal(await response.text(), body)
  assert.equal(attempts, 2)
  assert.equal(released, true)
})

test('draft startup failure and an upstream failure fall back before releasing the model lease', async t => {
  t.mock.method(os, 'freemem', () => 2048 * 1024 ** 2)
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-inference-test-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const file = { name: 'draft.gguf', size: 5, sha256: createHash('sha256').update('draft').digest('hex') }
  const withDraft = { ...model, draft: { file } }
  const calls = []
  const runtime = {
    quantizer: true, current: null, reclaim: async () => {}, stop: async () => { runtime.current = null },
    start: async ({ layout, draft }) => {
      calls.push([layout, Boolean(draft)])
      if (draft) throw new Error('draft does not fit')
      return (runtime.current = { layout, draft: false, modelId: model.id, settings })
    },
  }
  const service = new LocalModelService({ root, catalog: { models: [withDraft] }, runtime, settings: { read: async () => ({ [model.id]: settings }) } })
  service.devices = async () => devices
  await fs.mkdir(path.dirname(service.draftPath(withDraft)), { recursive: true })
  await fs.writeFile(service.filename(model), 'main')
  await fs.writeFile(service.draftPath(withDraft), 'draft')
  await service.initialize()
  t.after(() => service.close())
  const lease = await service.acquire(model.id)
  try {
    assert.equal(lease.runtime.layout, 'token32')
    assert.equal(await lease.retry(), true)
    assert.equal(lease.runtime.layout, 'q8')
  } finally { lease.release() }
  const next = await service.acquire(model.id)
  try { assert.equal(next.runtime.layout, 'q8') } finally { next.release() }
  assert.deepEqual(calls, [['token32', true], ['token32', false], ['q8', false]])

  await fs.writeFile(service.draftPath(withDraft), 'other')
  service.prepareDraft = async () => assert.fail('Inference must not download a missing or corrupt asset')
  const corrupt = await service.acquire(model.id)
  try { assert.equal(corrupt.runtime.draft, false) } finally { corrupt.release() }
  await fs.rm(service.draftPath(withDraft))
  const missing = await service.acquire(model.id)
  try { assert.equal(missing.runtime.draft, false) } finally { missing.release() }

  await fs.writeFile(service.draftPath(withDraft), 'draft')
  os.freemem.mock.mockImplementation(() => 100 * 1024 ** 2)
  const memory = await service.acquire(model.id)
  try { assert.equal(memory.runtime.draft, false) } finally { memory.release() }
  assert.equal(calls.filter(([, draft]) => draft).length, 1)
})

test('main download prepares the draft, while import waits for the independent download action', async t => {
  t.mock.method(os, 'freemem', () => 2048 * 1024 ** 2)
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-draft-test-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const asset = (name, data) => ({ name, path: name, size: data.length, sha256: createHash('sha256').update(data).digest('hex'), url: 'https://example.test/' + name })
  const source = asset('source.gguf', 'source'), file = asset('draft.gguf', 'draft')
  const withDraft = { ...model, memoryMiB: 6400, files: [asset('main.gguf', 'main')], draft: { repository: 'pinned/draft', source, file } }
  const local = path.join(root, 'import.gguf')
  await fs.writeFile(local, 'main')
  for (const imported of [false, true]) {
    let stored = {}, fetched = [], boots = 0
    const runtime = {
      current: null, quantizer: true, reclaim: async () => {}, executable: async () => {}, snapshot: () => ({}), stop: async () => { runtime.current = null },
      start: async ({ layout, draft, settings }) => { boots++; return (runtime.current = { layout, draft: Boolean(draft), modelId: model.id, settings }) },
      quantizeDraft: async (_input, output) => fs.writeFile(output, 'draft'),
    }
    const service = new LocalModelService({ root: path.join(root, String(imported)), home: root, env: {}, catalog: { models: [withDraft] }, runtime,
      settings: { read: async () => stored, write: async next => { stored = next } },
      fetchImpl: async url => { const name = new URL(url).pathname; fetched.push(name); return new Response(name === '/main.gguf' ? 'main' : 'source') },
    })
    service.devices = async () => devices
    await service.initialize()
    try {
      const phase = async () => (await service.state()).models[0].draftStatus.phase
      const run = async expected => { const lease = await service.acquire(model.id); try { assert.equal(lease.runtime.draft, expected) } finally { lease.release() } }
      if (imported) {
        await service.importFile(model.id, local)
        await service.configure(model.id, { ...settings, generationAcceleration: false })
        assert.equal(await phase(), 'missing')
        await run(false)
        assert.deepEqual(fetched, [])
        await service.downloadDraft(model.id)
        await service.draftJobs.get(model.id)?.promise
        assert.equal(await phase(), 'ready')
        await run(false)
        assert.deepEqual(fetched, ['/source.gguf'])
      } else {
        await service.download(model.id)
        await service.draftJobs.get(model.id)?.promise
        assert.deepEqual(fetched.sort(), ['/main.gguf', '/source.gguf'])
        assert.equal(await phase(), 'ready')
      }
      await service.configure(model.id, settings)
      const before = boots
      await run(true); await run(true)
      assert.equal(boots, before + 1)
    } finally { await service.close() }
  }
})

test('retry downloads a fresh asset after a complete transfer fails its checksum', async t => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-draft-retry-'))
  t.after(() => fs.rm(directory, { recursive: true, force: true }))
  const filename = path.join(directory, 'main.gguf')
  const file = model.files[0]
  await assert.rejects(downloadModelFile(filename, file, { fetchImpl: async () => new Response('oops') }), /校验失败/)
  await downloadModelFile(filename, file, { fetchImpl: async () => new Response('main') })
  assert.equal(await fs.readFile(filename, 'utf8'), 'main')
})

test('selected GPU fallback survives restart and is reconsidered after a driver, runtime or settings change', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-kv-retry-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const selected = { ...settings, device: 'Vulkan1' }
  const calls = []
  let driver = 42, engine = 1, failQ8 = false, probeFailed = false
  const runtime = {
    current: null, reclaim: async () => {}, executable: async () => {}, snapshot: () => ({}),
    revision: async () => engine, stop: async () => { runtime.current = null },
    devices: async () => {
      if (probeFailed) throw new Error('probe failed')
      return `${listing}\nspark-kv Vulkan1 vendor=1002 pci=13c0 driver=${driver} q8=1 v8=1 dspark=0`
    },
    start: async ({ layout, draft, settings }) => {
      assert.equal(settings.device, 'Vulkan1')
      assert.ok(!draft)
      calls.push(layout)
      if (layout === 'token32' && driver === 42) throw new Error('warmup failed')
      if (layout === 'q8' && failQ8) throw new Error('Q8 unsupported')
      return (runtime.current = { layout, modelId: model.id, settings })
    },
  }
  const service = new LocalModelService({ root, catalog: { models: [model] }, runtime,
    settings: { read: async () => ({ [model.id]: selected }), write: async () => {} },
    fetchImpl: async () => new Response('data: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } }),
  })
  await fs.mkdir(path.dirname(service.filename(model)), { recursive: true })
  await fs.writeFile(service.filename(model), 'main')
  await service.initialize()
  t.after(() => service.close())
  const request = async expected => {
    const endpoint = service.endpoint(model.id)
    const response = await fetch(endpoint.baseUrl + '/chat/completions', {
      method: 'POST', headers: { authorization: 'Bearer ' + endpoint.providerKey }, body: JSON.stringify({ model: model.id }),
    })
    assert.equal(response.status, 200)
    assert.equal(await response.text(), 'data: [DONE]\n\n')
    assert.equal(runtime.current.layout, expected)
  }
  await request('q8')
  assert.equal(runtime.current.preferredLayout, 'token32')
  assert.match(runtime.current.kvFallback, /V8/)
  await request('q8')
  await runtime.stop()
  await request('q8')
  assert.deepEqual(calls, ['token32', 'q8', 'q8'])
  driver++
  await runtime.stop()
  await request('token32')
  assert.equal(runtime.current.driver, '43')
  driver = 42
  engine++
  failQ8 = true
  await request('default')
  assert.deepEqual(calls.slice(-3), ['token32', 'q8', 'default'])
  failQ8 = false
  await service.configure(model.id, { ...selected, contextWindow: 16384 })
  await request('q8')
  assert.deepEqual(calls.slice(-2), ['token32', 'q8'])
  probeFailed = true
  await runtime.stop()
  await request('default')
  assert.match(runtime.current.kvFallback, /未探测/)
})

test('an interrupted response after the first tool event is never replayed', async t => {
  let attempts = 0, retries = 0, interrupt
  const gateway = new LocalModelGateway({
    acquire: async () => ({ runtime: { baseURL: 'http://127.0.0.1:1/v1', token: 'stub' }, release() {},
      retry: async () => { retries++; return false } }),
    fetchImpl: async () => {
      attempts++
      return new Response(new ReadableStream({ start(controller) {
        controller.enqueue(Buffer.from('data: {"tool_calls":[{"id":"one"}]}\n\n'))
        interrupt = () => controller.error(new Error('worker exit'))
      } }))
    },
  })
  const endpoint = await gateway.start()
  t.after(() => gateway.stop())
  const response = await fetch(endpoint.baseURL + '/chat/completions', {
    method: 'POST', headers: { authorization: 'Bearer ' + endpoint.token }, body: JSON.stringify({ model: model.id }),
  })
  const reader = response.body.getReader()
  assert.match(new TextDecoder().decode((await reader.read()).value), /tool_calls/)
  interrupt()
  await assert.rejects(reader.read())
  assert.equal(attempts, 1)
  assert.equal(retries, 0)
})

test('first import auto-enables the local model with hardware-recommended settings', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'spark-auto-enable-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const bytes = Buffer.from('hello-model')
  const sha256 = createHash('sha256').update(bytes).digest('hex')
  const pinned = { ...model, memoryMiB: 6400, files: [{ role: 'model', path: 'main.gguf', name: 'main.gguf', size: bytes.length, sha256, url: 'http://example.invalid/main.gguf' }] }
  const local = path.join(root, 'main.gguf')
  await fs.writeFile(local, bytes)
  let stored = {}
  const runtime = {
    current: null, quantizer: false, reclaim: async () => {}, executable: async () => {}, snapshot: () => ({}), stop: async () => {},
  }
  const service = new LocalModelService({
    root: path.join(root, 'store'), home: root, env: {}, catalog: { models: [pinned] }, runtime,
    settings: { read: async () => stored, write: async next => { stored = next } },
  })
  service.devices = async () => [{ id: 'MTL0', name: 'Apple M4 Pro', totalMiB: 32768, freeMiB: 32768 }]
  await service.initialize()
  t.after(() => service.close())
  await service.importFile(pinned.id, local)
  const snapshot = await service.state()
  assert.equal(snapshot.models[0].installed, true)
  assert.ok(snapshot.models[0].settings, 'expected auto-enabled settings after first import')
  assert.equal(snapshot.models[0].settings.device, 'MTL0')
  assert.equal(service.endpoint(pinned.id).modelId, pinned.id)
})
