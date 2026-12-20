import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import test from 'node:test'

import { createPrivacyService } from '../../web/server/privacy.js'
import {
  defaultPrivacyPackageCatalog,
  installPrivacyPackage,
} from '../../web/server/privacy-package.js'

function sha256Hex(buffer) {
  return createHash('sha256').update(buffer).digest('hex')
}

function buildTestCatalog(fileMap) {
  return {
    schema: 1,
    id: 'test-privacy-package',
    name: 'Test Privacy Package',
    repository: 'XHToken/Spark-X2.6-1.7B-deidentification',
    revision: 'test-rev',
    pageUrl: 'https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-deidentification',
    files: Object.entries(fileMap).map(([relPath, buf]) => ({
      path: relPath,
      size: buf.length,
      sha256: sha256Hex(buf),
      url: `https://example.test/resolve/test-rev/${relPath}`,
    })),
  }
}

function webStreamFrom(buffer, chunks = 2) {
  const step = Math.max(1, Math.ceil(buffer.length / chunks))
  return new ReadableStream({
    start(controller) {
      for (let offset = 0; offset < buffer.length; offset += step) {
        controller.enqueue(buffer.subarray(offset, offset + step))
      }
      controller.close()
    },
  })
}

async function waitFor(predicate, timeoutMs = 4000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (predicate()) return
    await new Promise(resolve => setTimeout(resolve, 15))
  }
  throw new Error('Timed out waiting for condition')
}

test('default privacy package catalog pins all required ModelScope assets with valid SHA-256', () => {
  const catalog = defaultPrivacyPackageCatalog()
  assert.equal(catalog.schema, 1)
  assert.equal(catalog.repository, 'XHToken/Spark-X2.6-1.7B-deidentification')
  assert.match(catalog.revision, /^[0-9a-f]{40}$/)
  const paths = new Set(catalog.files.map(file => file.path))
  for (const required of [
    'manifest.json',
    'head_config.json',
    'system_prompt.txt',
    'entity_head.safetensors',
    'adapter/adapter_config.json',
    'adapter/native-manifest.json',
    'adapter/adapter_model.f32.gguf',
    'adapter/adapter_model.safetensors',
    'tokenizer/tokenizer.json',
    'tokenizer/chat_template.jinja',
    'tokenizer/LICENSE',
  ]) {
    assert.ok(paths.has(required), `missing pinned file: ${required}`)
  }
  for (const file of catalog.files) {
    assert.ok(Number.isSafeInteger(file.size) && file.size > 0)
    assert.match(file.sha256, /^[0-9a-f]{64}$/)
    assert.ok(file.url.startsWith(`https://www.modelscope.cn/models/${catalog.repository}/resolve/${catalog.revision}/`))
  }
})

test('downloads, verifies SHA-256, atomically publishes, and removes the privacy model package', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-pkg-'))
  const assetsRoot = path.join(root, 'privacy')
  const home = path.join(root, 'home')
  const files = {
    'manifest.json': Buffer.from('{"format_version":1}\n'),
    'adapter/native-manifest.json': Buffer.from('{"ok":true}\n'),
    'entity_head.safetensors': Buffer.alloc(16384, 0x2a),
  }
  const catalog = buildTestCatalog(files)
  const fetched = []
  const fetchImpl = async url => {
    fetched.push(url)
    const relPath = url.replace('https://example.test/resolve/test-rev/', '')
    const buf = files[relPath]
    assert.ok(buf, `unexpected url: ${url}`)
    return new Response(webStreamFrom(buf, 3), { status: 200, headers: { 'Content-Length': String(buf.length) } })
  }

  const service = createPrivacyService({
    assetsRoot,
    home,
    packageCatalog: catalog,
    fetchImpl,
    env: { SPARKACE_PRIVACY_BASE_MODEL: process.execPath, SPARKACE_PRIVACY_MODEL_PACKAGE: '' },
  })
  try {
    const before = service.readSettings()
    assert.equal(before.readiness.modelPackage, false)
    assert.equal(before.readiness.packageManaged, false)
    assert.equal(before.readiness.packageReusable, false)
    assert.equal(before.readiness.packageTotalBytes, Object.values(files).reduce((s, b) => s + b.length, 0))

    const started = service.downloadPackage()
    assert.equal(started.status, 'ok')
    assert.equal(started.packageDownload.state, 'downloading')

    await waitFor(() => {
      const { readiness } = service.readSettings()
      return readiness.modelPackage === true && readiness.packageDownload === null
    })
    const after = service.readSettings()
    assert.equal(after.readiness.packageManaged, true)
    assert.equal(after.readiness.packageDownload, null)
    assert.notEqual(after.revision, before.revision)
    assert.equal(service.status().packageDownload, undefined)
    assert.equal(fetched.length, 3)
    assert.deepEqual(
      await readFile(path.join(assetsRoot, 'model-package', 'manifest.json')),
      files['manifest.json'],
    )
    assert.equal(existsSync(path.join(assetsRoot, 'model-package.staging')), false)

    const second = service.downloadPackage()
    assert.equal(second.status, 'already_ready')

    const removed = await service.removePackage()
    assert.equal(removed.status, 'ok')
    assert.equal(removed.readiness.modelPackage, false)
    assert.equal(removed.readiness.packageManaged, false)
  } finally {
    await service.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('fails closed on checksum mismatch and never publishes a corrupt model package', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-bad-'))
  const assetsRoot = path.join(root, 'privacy')
  const home = path.join(root, 'home')
  const files = {
    'manifest.json': Buffer.from('{"format_version":1}\n'),
    'entity_head.safetensors': Buffer.from('expected-weights'),
  }
  const catalog = buildTestCatalog(files)
  const fetchImpl = async url => {
    const relPath = url.replace('https://example.test/resolve/test-rev/', '')
    const buf = relPath === 'entity_head.safetensors' ? Buffer.from('tampered-weights') : files[relPath]
    return new Response(webStreamFrom(buf, 1), { status: 200 })
  }

  const service = createPrivacyService({
    assetsRoot,
    home,
    packageCatalog: catalog,
    fetchImpl,
    env: { SPARKACE_PRIVACY_BASE_MODEL: process.execPath, SPARKACE_PRIVACY_MODEL_PACKAGE: '' },
  })
  try {
    service.downloadPackage()
    await waitFor(() => service.status().packageDownload?.state === 'failed')
    assert.match(service.status().packageDownload.error, /SHA-256/)
    assert.equal(service.readSettings().readiness.modelPackage, false)
    assert.equal(existsSync(path.join(assetsRoot, 'model-package', 'manifest.json')), false)
    assert.equal(existsSync(path.join(assetsRoot, 'model-package.staging', 'entity_head.safetensors.partial')), false)

    service.cancelPackageDownload()
    assert.equal(service.status().packageDownload, undefined)
  } finally {
    await service.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('resumes large weight files via HTTP Range after transient interruption', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-resume-'))
  const targetDir = path.join(root, 'model-package')
  const largeWeight = Buffer.alloc(1_200_000, 0x5c)
  largeWeight.write('SPARK-WEIGHT-HEADER', 0)
  largeWeight.write('SPARK-WEIGHT-TAIL', largeWeight.length - 17)
  const files = {
    'manifest.json': Buffer.from('{"format_version":1}\n'),
    'adapter/adapter_model.f32.gguf': largeWeight,
  }
  const catalog = buildTestCatalog(files)
  let largeAttempts = 0
  const rangeHeaders = []

  const fetchImpl = async (url, init = {}) => {
    const relPath = url.replace('https://example.test/resolve/test-rev/', '')
    const buf = files[relPath]
    if (relPath === 'adapter/adapter_model.f32.gguf') {
      largeAttempts += 1
      const range = init.headers?.Range || null
      rangeHeaders.push(range)
      if (largeAttempts === 1) {
        // Return first 500,000 bytes then truncate stream to simulate a mid-transfer drop.
        const firstHalf = buf.subarray(0, 500_000)
        return new Response(webStreamFrom(firstHalf, 2), { status: 200 })
      }
      assert.equal(range, `bytes=500000-`)
      const rest = buf.subarray(500_000)
      return new Response(webStreamFrom(rest, 2), {
        status: 206,
        headers: { 'Content-Range': `bytes 500000-${buf.length - 1}/${buf.length}` },
      })
    }
    return new Response(webStreamFrom(buf, 1), { status: 200 })
  }

  try {
    const result = await installPrivacyPackage({
      targetDir,
      catalog,
      fetchImpl,
      home: path.join(root, 'empty-home'),
      retryDelayMs: 10,
    })
    assert.equal(result.reusedCache, false)
    assert.equal(largeAttempts, 2)
    assert.deepEqual(rangeHeaders, [null, 'bytes=500000-'])
    assert.deepEqual(await readFile(path.join(targetDir, 'adapter/adapter_model.f32.gguf')), largeWeight)
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

test('auto-reuses a matching local ModelScope cache without network traffic', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-cache-'))
  const assetsRoot = path.join(root, 'privacy')
  const home = path.join(root, 'home')
  const files = {
    'manifest.json': Buffer.from('{"format_version":1}\n'),
    'tokenizer/tokenizer.json': Buffer.from('{"version":"1.0"}\n'),
  }
  const catalog = buildTestCatalog(files)
  const cacheDir = path.join(home, '.cache', 'modelscope', 'hub', 'models', 'XHToken', 'Spark-X2.6-1.7B-deidentification')
  await mkdir(path.join(cacheDir, 'tokenizer'), { recursive: true })
  for (const [relPath, buf] of Object.entries(files)) {
    await writeFile(path.join(cacheDir, relPath), buf)
  }

  let networkCalls = 0
  const service = createPrivacyService({
    assetsRoot,
    home,
    packageCatalog: catalog,
    fetchImpl: async () => { networkCalls += 1; throw new Error('network should not be called') },
    env: { SPARKACE_PRIVACY_BASE_MODEL: process.execPath, SPARKACE_PRIVACY_MODEL_PACKAGE: '' },
  })
  try {
    assert.equal(service.readSettings().readiness.packageReusable, true)
    const started = service.downloadPackage()
    assert.equal(started.status, 'ok')
    assert.equal(started.packageDownload.source, 'cache')

    await waitFor(() => {
      const { readiness } = service.readSettings()
      return readiness.modelPackage === true && readiness.packageDownload === null
    })
    assert.equal(networkCalls, 0)
    assert.deepEqual(
      await readFile(path.join(assetsRoot, 'model-package', 'tokenizer/tokenizer.json')),
      files['tokenizer/tokenizer.json'],
    )
  } finally {
    await service.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('detects managed native runtime readiness per platform', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'sparkace-privacy-rt-'))
  const assetsRoot = path.join(root, 'privacy')
  const runtimeDir = path.join(assetsRoot, 'native', 'darwin-arm64')
  const service = createPrivacyService({
    assetsRoot,
    home: path.join(root, 'home'),
    platform: 'darwin',
    env: { SPARKACE_PRIVACY_BASE_MODEL: process.execPath, SPARKACE_PRIVACY_MODEL_PACKAGE: '' },
  })
  try {
    assert.equal(service.readSettings().readiness.nativeRuntime, false)
    await mkdir(runtimeDir, { recursive: true })
    await writeFile(path.join(runtimeDir, 'runtime-manifest.json'), '{}')
    await writeFile(path.join(runtimeDir, 'libspark17_backbone.dylib'), '')
    await writeFile(path.join(runtimeDir, 'libspark17_head.dylib'), '')
    assert.equal(service.readSettings().readiness.nativeRuntime, true)
  } finally {
    await service.close()
    await rm(root, { recursive: true, force: true })
  }
})
