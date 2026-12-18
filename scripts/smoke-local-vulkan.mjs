import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { parseArgs } from 'node:util'
import { fileURLToPath } from 'node:url'
import { SparkACEHarness } from '../packages/core/src/index.js'
import { localModelAssets } from './local-model-assets.mjs'

const { values, positionals } = parseArgs({
  options: { device: { type: 'string' }, 'expect-layout': { type: 'string' }, 'fail-v8': { type: 'boolean' } },
  allowPositionals: true,
})
const [dataPath, modelFile, draftSource, cases] = positionals
if (!dataPath || !modelFile) throw new Error('Usage: node scripts/smoke-local-vulkan.mjs <new-data-directory> <main-gguf> [upstream-draft-gguf] [case-directories] [--device Vulkan1] [--expect-layout token32] [--fail-v8]')
const dataDir = path.resolve(dataPath)
const root = fileURLToPath(new URL('../', import.meta.url))
await localModelAssets({ root, platform: process.platform, arch: process.arch })
await fs.mkdir(dataDir)
const app = await SparkACEHarness.open({ dataDir, resourcesDir: path.join(root, 'resources') })
const id = 'spark-x2.6-1.7b'

async function chat(body) {
  const endpoint = app.models.endpoint(id)
  const res = await fetch(endpoint.baseUrl + '/chat/completions', {
    method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + endpoint.providerKey },
    body: JSON.stringify({ model: id, stream: true, messages: [{ role: 'user', content: 'Write a numbered list of practical tips for growing tomatoes.' }], seed: 42, ...body }),
  })
  const sse = await res.text()
  assert.equal(res.status, 200, sse)
  assert.match(sse, /data: \[DONE\]/)
  return sse
}

try {
  const devices = await app.models.devices()
  console.log('devices', JSON.stringify(devices))
  const asset = app.models.model(id)
  if (draftSource && draftSource !== 'download') {
    const src = app.models.draftPath(asset, asset.draft.source)
    await fs.mkdir(path.dirname(src), { recursive: true })
    await fs.copyFile(draftSource, src)
  }
  await app.installModel(id, { from: modelFile })
  const recommended = app.models.settings[id]
  console.log('recommended', recommended)
  const settings = values.device ? { ...recommended, device: values.device, gpuLayers: values.device === 'none' ? 0 : 'auto' } : recommended
  if (values.device) await app.models.configure(id, settings)
  let failedStarts = 0
  if (values['fail-v8']) {
    // Only the V8 launch fails. The real server must finish the same request in Q8.
    const runtime = app.models.runtime
    const spawn = runtime.spawnImpl
    runtime.spawnImpl = (file, args, options) => {
      if (args.includes('--kv-v-token32')) {
        failedStarts++
        args.push('--smoke-invalid-v8-option')
      }
      return spawn(file, args, options)
    }
  }
  const started = performance.now()
  const ordinary = await chat({ max_tokens: 32 })
  const snapshot = app.models.runtime.snapshot()
  console.log('cold request', JSON.stringify({ elapsedMs: performance.now() - started, ...snapshot }))
  await fs.writeFile(path.join(dataDir, 'ordinary.sse'), ordinary)
  assert.equal(snapshot.settings.device, settings.device)
  if (values['expect-layout']) assert.equal(snapshot.layout, values['expect-layout'])
  if (snapshot.layout === 'token32') {
    assert.equal(snapshot.preferredLayout, 'token32')
  } else {
    assert.equal(snapshot.draft, false)
    assert.ok(snapshot.kvFallback)
  }
  const initial = app.models.runtime.current
  await chat({ max_tokens: 8 })
  assert.equal(app.models.runtime.current, initial)

  if (values['fail-v8']) {
    assert.equal(snapshot.layout, 'q8')
    assert.equal(snapshot.preferredLayout, 'token32')
    assert.match(snapshot.kvFallback, /V8/)
    await app.models.stop()
    await chat({ max_tokens: 8 })
    assert.equal(app.models.runtime.snapshot().layout, 'q8')
    assert.equal(failedStarts, 1)
  }
  const selected = devices.find(device => device.id === settings.device)
  if (draftSource && selected?.kv?.dspark && snapshot.layout === 'token32') {
    // Preparing the asset is independent of whether generation acceleration is enabled.
    await app.models.configure(id, { ...settings, generationAcceleration: false })
    await app.models.downloadDraft(id)
    await app.models.draftJobs.get(id)?.promise
    const modelState = () => app.models.state().then(state => state.models.find(item => item.id === id))
    assert.equal((await modelState()).draftStatus.phase, 'ready')
    await chat({ max_tokens: 16 })
    assert.equal(app.models.runtime.snapshot().draft, false)
    await app.models.configure(id, settings)
    const greedy = await chat({ max_tokens: 32, ignore_eos: true, temperature: 0 })
    await fs.writeFile(path.join(dataDir, 'dspark-greedy.sse'), greedy)
    const runtime = app.models.runtime.current
    assert.equal(runtime.draft, true)
    assert.doesNotMatch(greedy, /"draft_n":[1-9]/)
    const short = await chat({ max_tokens: 32, ignore_eos: true, temperature: 1 })
    await fs.writeFile(path.join(dataDir, 'dspark-short.sse'), short)
    assert.match(short, /"draft_n":[1-9]/)
    assert.equal(app.models.runtime.current, runtime)
    const long = await chat({ max_tokens: 1024, ignore_eos: true, temperature: 1, timings_per_token: true })
    await fs.writeFile(path.join(dataDir, 'dspark.sse'), long)
    assert.equal(app.models.runtime.snapshot().draft, true)
    assert.equal(app.models.runtime.current, runtime)
    assert.match(long, /"draft_n":[1-9]/)
    await chat({ max_tokens: 32 })
    assert.equal(app.models.runtime.current, runtime)
  } else {
    assert.equal(snapshot.draft, false)
  }

  if (cases) {
    await app.models.configure(id, { ...settings, contextWindow: 33792, outputTokenLimit: 8192 })
    await app.python.prepare({ onProgress: detail => console.info(detail) })
    for (const entry of await fs.readdir(cases, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue
      const workspace = path.resolve(dataDir, 'cases', entry.name)
      await fs.cp(path.join(cases, entry.name), workspace, { recursive: true })
      const conversation = await app.createConversation({ workspace })
      const events = []
      for await (const event of app.send({ conversationId: conversation.id, text: (await fs.readFile(path.join(workspace, 'case.md'), 'utf8')).split('## 来源与版本')[0], files: [] })) {
        events.push(event)
        if (event.type === 'interaction.requested') app.respond(event.interaction.id, event.interaction.kind === 'permission' ? 'deny' : null)
      }
      await fs.writeFile(path.join(workspace, 'events.jsonl'), events.map(event => JSON.stringify(event)).join('\n') + '\n')
      console.log(entry.name, events.at(-1), await fs.readdir(path.join(workspace, 'output')).catch(() => []))
    }
  }

  const cpu = { ...settings, device: 'none', gpuLayers: 0, contextWindow: 8192, outputTokenLimit: 1024 }
  await app.models.configure(id, cpu)
  await fs.writeFile(path.join(dataDir, 'cpu.sse'), await chat({ max_tokens: 12 }))
  assert.equal(app.models.runtime.snapshot().layout, 'default')
  assert.equal(app.models.runtime.snapshot().draft, false)
} finally { await app.close() }
