import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { packageLocalModel } from '../../../scripts/package-local-model.mjs'
import { fetchLocalModel, resolveRuntimeDownload, verifyArchiveSha256 } from '../../../scripts/fetch-local-model.mjs'

async function createFakeWorkspace({ sha256 = null, corruptBinary = false } = {}) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkace-runtime-dist-'))
  const runtimeRoot = path.join(root, 'resources', 'local-model')
  const runtimeDir = path.join(runtimeRoot, 'runtime', 'darwin-arm64')
  await fs.mkdir(runtimeDir, { recursive: true })

  const pin = {
    repository: 'https://github.com/XHToken/llama.cpp.git',
    commit: '4a3635c32fc9f044c2bde9ebeabf50c7e1ec5991',
    release: {
      repository: 'XHToken/spark-ace-harness',
      tag: 'runtime-v1',
    },
    targets: {
      'darwin-arm64': {
        backends: ['cpu', 'metal'],
        cpuVariants: false,
        asset: 'sparkaceharness-runtime-darwin-arm64.tar.gz',
        sha256,
      },
    },
  }
  await fs.writeFile(path.join(runtimeRoot, 'runtime.json'), JSON.stringify(pin, null, 2))

  const files = [
    { name: 'llama-server', content: Buffer.from('#!/bin/sh\necho ok\n') },
    { name: 'libggml-metal.dylib', content: Buffer.from('metal-backend-bytes') },
  ]
  const manifestFiles = []
  for (const file of files) {
    const filePath = path.join(runtimeDir, file.name)
    await fs.writeFile(filePath, file.content)
    manifestFiles.push({
      name: file.name,
      size: file.content.length,
      sha256: createHash('sha256').update(file.content).digest('hex'),
    })
  }
  if (corruptBinary) {
    manifestFiles[0].sha256 = '0'.repeat(64)
  }
  await fs.writeFile(path.join(runtimeDir, 'runtime-manifest.json'), JSON.stringify({
    repository: pin.repository,
    commit: pin.commit,
    platform: 'darwin',
    arch: 'arm64',
    backends: ['cpu', 'metal'],
    cpuVariants: false,
    files: manifestFiles,
  }, null, 2))

  return { root, runtimeRoot, runtimeDir, pin }
}

test('resolveRuntimeDownload picks mirror baseUrl, GitHub API with token, or public release URL', () => {
  const pin = {
    release: { repository: 'XHToken/spark-ace-harness', tag: 'runtime-v1' },
    targets: {
      'win32-x64': { asset: 'sparkaceharness-runtime-win32-x64.zip', sha256: 'a'.repeat(64) },
    },
  }
  assert.deepEqual(
    resolveRuntimeDownload({ pin, target: 'win32-x64' }),
    {
      mode: 'direct',
      repository: 'XHToken/spark-ace-harness',
      tag: 'runtime-v1',
      url: 'https://github.com/XHToken/spark-ace-harness/releases/download/runtime-v1/sparkaceharness-runtime-win32-x64.zip',
      asset: 'sparkaceharness-runtime-win32-x64.zip',
      sha256: 'a'.repeat(64),
    },
  )
  assert.equal(
    resolveRuntimeDownload({ pin, target: 'win32-x64', token: 'test-token-1' }).mode,
    'github-api',
  )
  assert.equal(
    resolveRuntimeDownload({ pin, target: 'win32-x64', baseUrl: 'https://mirror.example.com/runtimes/' }).url,
    'https://mirror.example.com/runtimes/sparkaceharness-runtime-win32-x64.zip',
  )
})

test('verifyArchiveSha256 rejects unpinned or mismatched digests', () => {
  assert.throws(() => verifyArchiveSha256(Buffer.from('abc'), null, 'test.zip'), /尚未锁定/)
  assert.throws(() => verifyArchiveSha256(Buffer.from('abc'), '0'.repeat(64), 'test.zip'), /校验失败/)
})

test('packageLocalModel and fetchLocalModel verify archive and manifest end-to-end', async () => {
  const src = await createFakeWorkspace()
  const dst = await createFakeWorkspace()
  try {
    const outDir = path.join(src.root, 'out')
    const packaged = await packageLocalModel({
      rootDir: src.root,
      platform: 'darwin',
      arch: 'arm64',
      outDir,
    })
    assert.equal(packaged.asset, 'sparkaceharness-runtime-darwin-arm64.tar.gz')
    assert.match(packaged.sha256, /^[a-f0-9]{64}$/)
    const archiveBytes = await fs.readFile(packaged.archivePath)

    // Remove destination runtime and verify unpinned sha256 fails fast.
    await fs.rm(dst.runtimeDir, { recursive: true, force: true })
    await assert.rejects(
      fetchLocalModel({ rootDir: dst.root, platform: 'darwin', arch: 'arm64', archivePath: packaged.archivePath }),
      /尚未锁定/,
    )

    // Pin the real archive sha256 and install via mocked GitHub API token flow.
    dst.pin.targets['darwin-arm64'].sha256 = packaged.sha256
    await fs.writeFile(path.join(dst.runtimeRoot, 'runtime.json'), JSON.stringify(dst.pin, null, 2))

    const seenUrls = []
    const mockFetch = async (url) => {
      seenUrls.push(url)
      if (url.includes('/releases/tags/runtime-v1')) {
        return new Response(JSON.stringify({
          assets: [{ name: packaged.asset, url: 'https://api.github.com/repos/XHToken/spark-ace-harness/releases/assets/99' }],
        }), { status: 200 })
      }
      if (url.endsWith('/releases/assets/99')) {
        return new Response(archiveBytes, { status: 200 })
      }
      return new Response('not found', { status: 404 })
    }

    const installed = await fetchLocalModel({
      rootDir: dst.root,
      platform: 'darwin',
      arch: 'arm64',
      token: 'test-token-2',
      fetchImpl: mockFetch,
    })
    assert.equal(installed.status, 'installed')
    assert.equal(seenUrls.length, 2)

    // Second run detects the valid installed runtime and skips downloading.
    const cached = await fetchLocalModel({
      rootDir: dst.root,
      platform: 'darwin',
      arch: 'arm64',
      fetchImpl: async () => { throw new Error('should not fetch when cached') },
    })
    assert.equal(cached.status, 'cached')

    // Tampered download is rejected before replacing the existing runtime.
    const tampered = Buffer.concat([archiveBytes, Buffer.from('x')])
    await assert.rejects(
      fetchLocalModel({
        rootDir: dst.root,
        platform: 'darwin',
        arch: 'arm64',
        force: true,
        baseUrl: 'https://mirror.example.com/r',
        fetchImpl: async () => new Response(tampered, { status: 200 }),
      }),
      /校验失败/,
    )
    const stillThere = await fs.readFile(path.join(dst.runtimeDir, 'libggml-metal.dylib'), 'utf8')
    assert.equal(stillThere, 'metal-backend-bytes')
  } finally {
    await fs.rm(src.root, { recursive: true, force: true })
    await fs.rm(dst.root, { recursive: true, force: true })
  }
})
