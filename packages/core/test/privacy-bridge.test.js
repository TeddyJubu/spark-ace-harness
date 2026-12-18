import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { mkdtemp, mkdir, rmdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { PassThrough } from 'node:stream'
import test from 'node:test'
import { createPrivacyService } from '../../web/server/privacy.js'

function fixture(options = {}) {
  const children = [], requests = [], launches = []
  const spawnWorker = (executable, args, settings) => {
    const child = new EventEmitter()
    child.stdin = new PassThrough()
    child.stdout = new PassThrough()
    const close = () => queueMicrotask(() => child.emit('close', 0))
    child.stdin.on('finish', close)
    child.stdin.on('data', chunk => requests.push({ child, ...JSON.parse(chunk.toString()) }))
    child.kill = close
    children.push(child)
    launches.push({ executable, args, settings })
    return child
  }
  const env = {
    SPARKACE_PRIVACY_BASE_MODEL: process.execPath,
    SPARKACE_PRIVACY_MODEL_PACKAGE: process.cwd(),
    ...options.env,
  }
  const service = createPrivacyService({ spawnWorker, timeoutMs: 1000, ...options, env })
  const reply = body => {
    const { child, requestId } = requests.at(-1)
    child.stdout.write(JSON.stringify({ requestId, ...body }) + '\n')
  }
  const submit = input => service.redact(input && { revision: service.readSettings().revision, ...input })
  return { service, submit, launches, requests, children, reply }
}

test('validates the Unicode code point limit and formats before launching', async () => {
  const { service, submit, launches, requests, reply } = fixture()
  const limit = '😀'.repeat(10000)
  for (const input of [null, { text: '  ', format: 'txt' }, { text: '值', format: 'html' },
    { text: limit + '😀', format: 'md' }, { text: '\uD800', format: 'txt' }]) {
    assert.deepEqual(await submit(input), { status: 'invalid_input' })
  }
  assert.equal(launches.length, 0)
  const result = submit({ text: limit, format: 'md' })
  assert.equal(requests.at(-1).text, limit)
  assert.equal(requests.at(-1).format, 'md')
  reply({ status: 'ok', text: '脱敏结果', counts: { person: 1 }, replacement_map: { secret: 'original' } })
  assert.deepEqual(await result, { status: 'ok', text: '脱敏结果', counts: { person: 1 } })
  await service.close()
})

test('returns busy during chat or in-flight work and reuses the process', async () => {
  let chatBusy = true
  const { service, submit, launches, requests, reply } = fixture({
    isChatBusy: () => chatBusy,
    env: { SPARKACE_PRIVACY_PYTHON: 'test-python' },
  })
  const input = { text: '一行', format: 'txt' }
  assert.deepEqual(await submit(input), { status: 'busy' })
  assert.equal(launches.length, 0)
  chatBusy = false
  const first = submit(input)
  assert.deepEqual(await submit(input), { status: 'busy' })
  reply({ status: 'ok', text: '一行', counts: {} })
  assert.deepEqual(await first, { status: 'ok', text: '一行', counts: {} })
  const second = submit(input)
  reply({ status: 'structure_changed', message: 'private error detail' })
  assert.deepEqual(await second, { status: 'structure_changed' })
  assert.equal(launches.length, 1)
  assert.notEqual(requests[0].requestId, requests[1].requestId)
  assert.equal(launches[0].executable, 'test-python')
  assert.deepEqual(launches[0].args, ['-B', '-u', '-X', 'utf8', '-m', 'privacy_gateway.web_worker'])
  assert.equal(launches[0].settings.env.SPARKACE_PRIVACY_DEVICE, 'auto')
  await service.close()
})

test('times out a stopped worker and permits a new worker for a retry', async () => {
  const { service, submit, launches, reply } = fixture({ timeoutMs: 20 })
  const input = { text: '一行', format: 'txt' }
  assert.deepEqual(await submit(input), { status: 'timeout' })
  await new Promise(resolve => setImmediate(resolve))
  const retry = submit(input)
  reply({ status: 'assets_missing', detail: 'private diagnostics' })
  assert.deepEqual(await retry, { status: 'assets_missing' })
  assert.equal(launches.length, 2)
  await service.close()
})

test('rejects malformed worker responses and resolves pending requests on close', async () => {
  const { service, submit, children, reply } = fixture()
  const input = { text: '一行', format: 'txt' }
  const invalid = submit(input)
  reply({ status: 'ok', text: '返回内容', counts: { person: -1 } })
  assert.deepEqual(await invalid, { status: 'failed' })
  await new Promise(resolve => setImmediate(resolve))
  const pending = submit(input)
  assert.equal(children.length, 2)
  await service.close()
  assert.deepEqual(await pending, { status: 'failed' })
  assert.deepEqual(await submit(input), { status: 'failed' })
})

test('reuses the configured API model and applies the pure-model limit on either backend', async () => {
  const originalApi = { status: 'ok', baseUrl: 'http://127.0.0.1:8129/v1', model: 'sparktest', protocol: 'chat_completions', apiKey: 'key-a', revisionKey: 'api-a' }
  let api = originalApi
  const { service, submit, launches, reply } = fixture({
    resolveApi: () => api, checkApi: async () => { assert.fail('Chat route must not probe the entities endpoint') },
  })
  const original = service.readSettings()
  const local = await service.saveSettings({ ...original.settings, pipeline: 'model_only' })
  assert.equal(local.status, 'ok')
  assert.deepEqual(await submit({ text: '😀'.repeat(2001), format: 'txt' }), { status: 'invalid_input' })

  const saved = await service.saveSettings({ ...local.settings, backend: 'api' })
  assert.equal(saved.status, 'ok')
  assert.equal(saved.apiModel, 'sparktest')
  assert.notEqual(saved.revision, original.revision)
  assert.deepEqual(await service.redact({ text: '私密文本', format: 'txt', revision: original.revision }), { status: 'settings_changed' })
  assert.equal(launches.length, 0)
  assert.deepEqual(await submit({ text: '😀'.repeat(2001), format: 'txt' }), { status: 'invalid_input' })
  const result = submit({ text: '😀'.repeat(2000), format: 'txt' })
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(launches.at(-1).settings.env.SPARKACE_PRIVACY_BACKEND, 'api')
  assert.equal(launches.at(-1).settings.env.SPARKACE_PRIVACY_PIPELINE, 'model_only')
  assert.equal(launches.at(-1).settings.env.SPARKACE_PRIVACY_API_BASE_URL, originalApi.baseUrl)
  assert.equal(launches.at(-1).settings.env.PRIVACY_GATEWAY_LOCAL_LLM_API_KEY, 'key-a')
  reply({ status: 'ok', text: '脱敏结果', counts: { sensitive: 1 } })
  assert.deepEqual(await result, { status: 'ok', text: '脱敏结果', counts: { sensitive: 1 } })

  api = { ...originalApi, model: 'newtest', revisionKey: 'api-b' }
  assert.deepEqual(await service.redact({ text: '私密文本', format: 'txt', revision: saved.revision }), { status: 'settings_changed' })
  assert.equal(launches.length, 1)
  assert.deepEqual(await submit({ text: '私密文本', format: 'txt' }), { status: 'busy' })
  await new Promise(resolve => setImmediate(resolve))
  const updated = submit({ text: '私密文本', format: 'txt' })
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(launches.at(-1).settings.env.SPARKACE_PRIVACY_API_MODEL, 'newtest')
  assert.equal(launches.at(-1).settings.env.SPARKACE_PRIVACY_API_PROTOCOL, 'chat_completions')
  reply({ status: 'ok', text: '处理结果', counts: {} })
  assert.deepEqual(await updated, { status: 'ok', text: '处理结果', counts: {} })
  await service.close()
})

test('fails closed before forwarding source when the configured API lacks span support', async () => {
  const { service, submit, launches } = fixture({
    resolveApi: () => ({ status: 'ok', baseUrl: 'http://127.0.0.1:8129/v1', model: 'generic', protocol: 'entities', revisionKey: 'a' }),
    checkApi: async () => ({ status: 'api_unsupported' }),
  })
  await service.saveSettings({ ...service.readSettings().settings, backend: 'api' })
  assert.deepEqual(await submit({ text: '任意原文', format: 'txt' }), { status: 'api_unsupported' })
  assert.equal(launches.length, 0)
  await service.close()
})

test('reuses the main app base and the app-data model package when advanced paths are empty', async () => {
  const assetsRoot = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-'))
  try {
    const modelPackage = path.join(assetsRoot, 'model-package')
    await mkdir(modelPackage)
    await writeFile(path.join(modelPackage, 'manifest.json'), '{}')
    const { service, submit, launches, reply } = fixture({
      assetsRoot,
      env: { SPARKACE_PRIVACY_BASE_MODEL: '', SPARKACE_PRIVACY_MODEL_PACKAGE: '' },
      getLocalBase: () => process.execPath,
    })
    const result = submit({ text: '合成文本', format: 'txt' })
    const workerEnv = launches[0].settings.env
    assert.equal(workerEnv.SPARKACE_PRIVACY_BASE_MODEL, process.execPath)
    assert.equal(workerEnv.SPARKACE_PRIVACY_MODEL_PACKAGE, modelPackage)
    assert.equal(workerEnv.SPARKACE_PRIVACY_ASSETS_ROOT, assetsRoot)
    reply({ status: 'ok', text: '合成文本', counts: {} })
    assert.equal((await result).status, 'ok')
    await service.close()
  } finally {
    await rm(path.join(assetsRoot, 'model-package', 'manifest.json'))
    await rmdir(path.join(assetsRoot, 'model-package'))
    await rmdir(assetsRoot)
  }
})

test('prepares the shared privacy environment before accepting a submission', async () => {
  let complete, onPhase
  let preparations = 0
  const preparation = new Promise(resolve => { complete = resolve })
  const { service, submit, reply, launches } = fixture({
    resolveApi: () => ({
      status: 'ok', baseUrl: 'http://127.0.0.1:8129/v1', model: 'sparktest', protocol: 'chat_completions', revisionKey: 'a',
    }),
    pythonEnvironment: { prepare(options) { preparations += 1; ({ onPhase } = options); return preparation } },
  })
  assert.deepEqual(service.prepareEnvironment(), { stage: 'python_runtime', environment: 'preparing', initialSetup: true })
  await service.saveSettings({ ...service.readSettings().settings, backend: 'api' })
  assert.deepEqual(await submit({ text: '合成测试', format: 'txt' }), { status: 'python_preparing' })
  assert.equal(launches.length, 0)
  onPhase('python_dependencies')
  assert.deepEqual(service.status(), { stage: 'python_packages', environment: 'preparing', initialSetup: true })
  complete({ pythonExecutable: process.execPath })
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(service.status(), { stage: 'idle', environment: 'ready', initialSetup: false })
  const result = submit({ text: '合成测试', format: 'txt' })
  assert.deepEqual(service.status(), { stage: 'api', environment: 'ready', initialSetup: false })
  reply({ status: 'ok', text: '合成测试', counts: {} })
  assert.deepEqual(await result, { status: 'ok', text: '合成测试', counts: {} })
  assert.equal(preparations, 1)
  await service.close()
})

test('retries a failed environment setup without sending a text request', async () => {
  let attempts = 0
  const { service, launches } = fixture({
    pythonEnvironment: { async prepare() {
      if (++attempts === 1) throw new Error('simulated dependency failure')
      return { pythonExecutable: process.execPath }
    } },
  })
  service.prepareEnvironment()
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(service.status(), { stage: 'idle', environment: 'failed', initialSetup: true })
  assert.deepEqual(service.prepareEnvironment(), { stage: 'python_runtime', environment: 'preparing', initialSetup: true })
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(service.status(), { stage: 'idle', environment: 'ready', initialSetup: false })
  assert.equal(launches.length, 0)
  assert.equal(attempts, 2)
  await service.close()
})


test('streams request-scoped stages and returns actual redaction timing separately', async () => {
  const { service, submit, requests } = fixture()
  const progressId = '1b4d2d0a-db2c-4678-bb6b-987fe56592b0'
  const otherId = '2b4d2d0a-db2c-4678-bb6b-987fe56592b0'
  const result = submit({ text: '合成测试', format: 'txt', progressId })
  const { child, requestId, progress } = requests.at(-1)
  assert.equal(progress, true)
  assert.equal(service.status(otherId).timing, undefined)
  const frame = body => JSON.stringify({ requestId, ...body }) + '\n'
  child.stdout.write(frame({ event: 'progress', stage: 'verify_assets', elapsedMs: 0 })
    + frame({ event: 'progress', stage: 'load_model', elapsedMs: 21 }))
  assert.deepEqual(service.status(progressId).timing.stages.map(stage => stage.stage),
    ['start_worker', 'verify_assets', 'load_model'])
  assert.equal(service.status(progressId).timing.stages.at(-1).active, true)
  const nativeProgress = frame({ event: 'progress', stage: 'warmup', elapsedMs: 41 })
  child.stdout.write(nativeProgress.slice(0, 10))
  child.stdout.write(nativeProgress.slice(10)
    + frame({ event: 'progress', stage: 'redact', elapsedMs: 81 })
    + frame({ status: 'ok', text: '合成结果', counts: {}, elapsedMs: 99 }))
  const done = await result
  assert.equal(done.status, 'ok')
  assert.equal(done.timing.redactionMs, 18)
  assert.deepEqual(done.timing.stages.slice(1).map(item => [item.stage, item.durationMs]),
    [['verify_assets', 21], ['load_model', 20], ['warmup', 40], ['redact', 18]])
  assert.ok(done.timing.stages.every(item => !item.active))
  assert.equal(service.status(progressId).timing, undefined)

  const reused = submit({ text: '合成复测', format: 'txt', progressId: otherId })
  const warm = requests.at(-1)
  assert.equal(warm.child, child)
  warm.child.stdout.write(JSON.stringify({ requestId: warm.requestId, event: 'progress', stage: 'redact', elapsedMs: 2 }) + '\n'
    + JSON.stringify({ requestId: warm.requestId, status: 'ok', text: '合成结果', counts: {}, elapsedMs: 11 }) + '\n')
  const warmResult = await reused
  assert.deepEqual(warmResult.timing.stages.map(item => item.stage), ['redact'])
  assert.equal(warmResult.timing.redactionMs, 9)
  await service.close()
})