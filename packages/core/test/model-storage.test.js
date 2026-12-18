import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { LocalModelService } from '../src/model/local-model-service.js'
import { ModelStorage, preferredModelVolume } from '../src/model/model-storage.js'

const bytes = Buffer.from('verified model')
const file = { name: 'model.gguf', path: 'model.gguf', size: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex'), url: 'https://example.test/model' }
const model = { id: 'fixture', repository: 'owner/fixture', memoryMiB: 32, files: [file] }

async function fixture(t) {
  const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'spark-model-storage-')))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const profile = path.join(root, 'system'), volume = path.join(root, 'volume'), other = path.join(root, 'other')
  await Promise.all([profile, volume, other].map(directory => fs.mkdir(directory)))
  const modelRoot = path.join(profile, 'local-model')
  const preferredVolume = async directory => directory === volume || directory === other
  const runtime = { reclaim: async () => {}, stop: async () => {}, devices: async () => '', snapshot: () => ({ status: 'stopped' }) }
  let requests = 0
  const storage = new ModelStorage(modelRoot, { volumes: async () => [profile, volume], preferredVolume })
  const service = new LocalModelService({ root: modelRoot, storage, runtime, catalog: { models: [model] }, home: root, env: {},
    settings: { read: async () => ({}) }, fetchImpl: async () => { requests++; return new Response(bytes) } })
  await service.initialize()
  t.after(() => service.close())
  return { service, storage, volume, other, profile, modelRoot, preferredVolume, requests: () => requests }
}

test('first download prefers a non-system drive and a manual system drive selection persists', async t => {
  const { service, storage, volume, profile, modelRoot, preferredVolume } = await fixture(t)
  await service.download(model.id)
  assert.equal(path.dirname(storage.directory), volume)
  assert.deepEqual(await fs.readFile(service.filename(model)), bytes)
  const old = service.filename(model)
  await service.moveDirectory(profile)
  assert.equal(path.dirname(storage.directory), profile)
  assert.deepEqual(await fs.readFile(service.filename(model)), bytes)
  await assert.rejects(fs.stat(old), { code: 'ENOENT' })
  const reloaded = new ModelStorage(modelRoot, { preferredVolume })
  await reloaded.load()
  await reloaded.prepare(model, [model], t.signal)
  assert.equal(reloaded.directory, storage.directory)
})

test('a single-drive computer downloads to the data directory and remembers it', async t => {
  const { service, storage, volume, modelRoot, preferredVolume, requests } = await fixture(t)
  await fs.rmdir(volume)
  await service.download(model.id)
  assert.equal(requests(), 1)
  assert.equal(storage.directory, storage.legacy)
  assert.deepEqual(await fs.readFile(service.filename(model)), bytes)
  await fs.mkdir(volume)
  const reloaded = new ModelStorage(modelRoot, { preferredVolume, volumes: async () => [volume] })
  await reloaded.load()
  await reloaded.prepare(model, [model], t.signal)
  assert.equal(reloaded.directory, storage.legacy)
})

test('legacy models and partials stay readable until a user moves them', async t => {
  const { service, storage, volume, requests } = await fixture(t)
  const old = service.filename(model)
  await fs.mkdir(path.dirname(old), { recursive: true })
  await fs.writeFile(old, bytes)
  await fs.writeFile(old + '.partial', bytes.subarray(0, 2))
  assert.equal((await service.state()).models[0].installed, true)
  await storage.prepare(model, [model], t.signal)
  assert.equal(storage.directory, storage.legacy)
  assert.equal(requests(), 0)
  await service.moveDirectory(volume)
  assert.deepEqual(await fs.readFile(service.filename(model)), bytes)
  assert.deepEqual(await fs.readFile(service.filename(model) + '.partial'), bytes.subarray(0, 2))
  await fs.rename(storage.directory, storage.directory + '-offline')
  await service.download(model.id)
  assert.match(service.errors.get(model.id), /重新连接/)
  assert.equal(requests(), 0)
})

test('macOS prefers separately mounted storage over the startup APFS container', async () => {
  const check = directory => preferredModelVolume(directory, { platform: 'darwin',
    stat: async name => ({ dev: name === '/System/Volumes/Data' || name === '/Volumes/Data' ? 1 : 2, isDirectory: () => true }),
    disk: async name => name === '/Volumes/External' ? 'disk5' : 'disk3',
  })
  assert.equal(await check('/Users/me'), false)
  assert.equal(await check('/Volumes/Data'), false)
  assert.equal(await check('/Volumes/Sibling/models'), false)
  assert.equal(await check('/Volumes/External/models'), true)
})

test('Windows prefers volumes other than the actual system volume', async () => {
  const check = directory => preferredModelVolume(directory, { platform: 'win32', env: { SystemRoot: 'E:\\Windows' },
    stat: async name => ({ dev: name === 'C:\\' ? 1 : 2, isDirectory: () => true }),
  })
  assert.equal(await check('E:\\'), false)
  assert.equal(await check('D:\\junction'), false)
  assert.equal(await check('C:\\'), true)
})

test('the user may explicitly select the system drive before downloading', async t => {
  const { service, storage, profile, requests } = await fixture(t)
  await service.moveDirectory(profile)
  await service.download(model.id)
  assert.equal(requests(), 1)
  assert.equal(path.dirname(storage.directory), profile)
  assert.deepEqual(await fs.readFile(service.filename(model)), bytes)
})
