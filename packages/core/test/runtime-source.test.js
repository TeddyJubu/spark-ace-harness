import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { prepareSourceArchive } from '../../../scripts/build-local-model.mjs'

test('the fixed engine archive is verified before caching, and a verified cache rebuilds the source', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkace-source-'))
  t.after(() => fs.rm(root, { recursive: true, force: true }))
  const fixture = path.join(root, 'fixture')
  const cacheRoot = path.join(root, 'cache')
  const sourceDir = path.join(cacheRoot, 'source')
  await fs.mkdir(fixture)
  await fs.mkdir(cacheRoot)
  const cmake = 'project(sparkace_test)\n'
  await fs.writeFile(path.join(fixture, 'CMakeLists.txt'), cmake)
  const archivePath = path.join(root, 'engine.tar.gz')
  const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar'
  execFileSync(tar, ['-czf', archivePath, '-C', fixture, 'CMakeLists.txt'])
  const bytes = await fs.readFile(archivePath)
  const sourceArchive = {
    repository: 'example/SparkACEHarness', tag: 'engine-v1', asset: 'engine.tar.gz',
    sha256: createHash('sha256').update(bytes).digest('hex'),
  }
  const options = { sourceDir, cacheRoot, sourceArchive }
  const download = t.mock.method(globalThis, 'fetch', async () => new Response('corrupt'))

  await assert.rejects(prepareSourceArchive(options), /SHA-256/)
  assert.deepEqual(await fs.readdir(cacheRoot), [])
  download.mock.mockImplementation(async () => new Response(bytes))
  await prepareSourceArchive(options)
  assert.equal(download.mock.calls[1].arguments[0], 'https://github.com/example/SparkACEHarness/releases/download/engine-v1/engine.tar.gz')
  assert.deepEqual(await fs.readFile(path.join(cacheRoot, sourceArchive.asset)), bytes)

  const cmakePath = path.join(sourceDir, 'CMakeLists.txt')
  await fs.writeFile(cmakePath, 'modified')
  download.mock.mockImplementation(async () => assert.fail('verified archive should use the local cache'))
  await prepareSourceArchive(options)
  assert.equal(download.mock.callCount(), 2)
  assert.equal(await fs.readFile(cmakePath, 'utf8'), cmake)
})
