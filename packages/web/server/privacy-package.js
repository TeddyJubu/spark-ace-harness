import fs from 'node:fs/promises'
import { createReadStream, createWriteStream, constants as fsConstants, existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { createHash } from 'node:crypto'
import { Readable, Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { fileURLToPath } from 'node:url'

const CATALOG_PATH = fileURLToPath(new URL('../../../resources/privacy/package-catalog.json', import.meta.url))
const MAX_ATTEMPTS = 3
const RETRY_BASE_MS = 600
const RANGE_RESUME_MIN_BYTES = 1024 * 1024

let cachedCatalog = null

export function defaultPrivacyPackageCatalog() {
  if (!cachedCatalog) {
    cachedCatalog = JSON.parse(readFileSync(CATALOG_PATH, 'utf8'))
  }
  return cachedCatalog
}

export function packageTotalBytes(catalog = defaultPrivacyPackageCatalog()) {
  return (catalog?.files || []).reduce((sum, file) => sum + (Number(file.size) || 0), 0)
}

function safeRelativePath(root, relPath) {
  const target = path.resolve(root, relPath)
  const base = path.resolve(root) + path.sep
  if (!target.startsWith(base)) throw new Error('模型包文件路径越界：' + relPath)
  return target
}

async function fileSha256(filename, signal) {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(filename, { signal })) hash.update(chunk)
  return hash.digest('hex')
}

async function matchesPinnedFile(filename, definition, signal) {
  let stat
  try { stat = await fs.lstat(filename) } catch (error) { if (error.code === 'ENOENT') return false; throw error }
  if (!stat.isFile() || stat.size !== definition.size) return false
  return (await fileSha256(filename, signal)) === definition.sha256
}

export function reusablePackageDirs({ catalog = defaultPrivacyPackageCatalog(), home = os.homedir() } = {}) {
  const [owner, name] = (catalog.repository || '').split('/')
  if (!owner || !name) return []
  return [
    path.join(home, '.cache', 'modelscope', 'hub', 'models', owner, name),
    path.join(home, '.cache', 'modelscope', 'hub', owner, name),
  ]
}

export function findReusablePackageDir({ catalog = defaultPrivacyPackageCatalog(), home = os.homedir() } = {}) {
  for (const dir of reusablePackageDirs({ catalog, home })) {
    if (!existsSync(path.join(dir, 'manifest.json'))) continue
    const allPresent = catalog.files.every(file => {
      try {
        return existsSync(safeRelativePath(dir, file.path))
      } catch {
        return false
      }
    })
    if (allPresent) return dir
  }
  return null
}

function isRetryableNetworkError(error) {
  if (!error || error.name === 'AbortError') return false
  if (error.retryable === true) return true
  const code = error.code || error.cause?.code
  return ['ECONNRESET', 'ETIMEDOUT', 'ECONNREFUSED', 'EPIPE', 'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_BODY_TIMEOUT'].includes(code)
    || /fetch failed|network|socket hang up|terminated/i.test(error.message || '')
}

async function sleep(ms, signal) {
  await new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason || new DOMException('Aborted', 'AbortError')); return }
    const timer = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve() }, ms)
    const onAbort = () => { clearTimeout(timer); reject(signal.reason || new DOMException('Aborted', 'AbortError')) }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

async function downloadPinnedFile(targetPath, definition, { signal, fetchImpl = fetch, onBytes }) {
  await fs.mkdir(path.dirname(targetPath), { recursive: true, mode: 0o700 })
  const partial = targetPath + '.partial'
  let offset = 0
  try {
    const stat = await fs.lstat(partial)
    if (!stat.isFile() || stat.size > definition.size) {
      await fs.rm(partial, { force: true })
    } else {
      offset = stat.size
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error
  }

  // Only attempt HTTP Range resume on larger files; small git blobs on ModelScope return 200.
  if (offset > 0 && definition.size < RANGE_RESUME_MIN_BYTES) {
    await fs.rm(partial, { force: true })
    offset = 0
  }

  onBytes?.(offset)

  if (offset < definition.size) {
    const headers = { 'Accept-Encoding': 'identity' }
    if (offset > 0) headers.Range = `bytes=${offset}-`
    const response = await fetchImpl(definition.url, { signal, headers })
    if (!response.ok) {
      await response.body?.cancel().catch(() => {})
      const error = new Error(`模型包下载失败（HTTP ${response.status}）：${definition.path}`)
      if (response.status === 429 || response.status >= 500) error.retryable = true
      throw error
    }

    let append = false
    if (offset > 0 && response.status === 206) {
      const expectedRange = `bytes ${offset}-${definition.size - 1}/${definition.size}`
      if (response.headers.get('content-range') === expectedRange) {
        append = true
      } else {
        await response.body?.cancel().catch(() => {})
        await fs.rm(partial, { force: true })
        throw Object.assign(new Error(`断点范围不匹配：${definition.path}`), { retryable: true })
      }
    } else if (response.status === 200) {
      offset = 0
      onBytes?.(0)
    } else {
      await response.body?.cancel().catch(() => {})
      throw new Error(`模型包响应状态异常（HTTP ${response.status}）：${definition.path}`)
    }

    if (!response.body) {
      throw Object.assign(new Error(`下载响应体为空：${definition.path}`), { retryable: true })
    }

    let received = offset
    const meter = new Transform({
      transform(chunk, _, callback) {
        received += chunk.length
        if (received > definition.size) {
          callback(new Error(`文件大小超出清单声明：${definition.path}`))
          return
        }
        onBytes?.(received)
        callback(null, chunk)
      },
    })
    await pipeline(
      Readable.fromWeb(response.body),
      meter,
      createWriteStream(partial, { flags: append ? 'a' : 'w', mode: 0o600 }),
      { signal },
    )
    if (received !== definition.size) {
      throw Object.assign(new Error(`传输未完整结束：${definition.path}`), { retryable: true })
    }
  }

  const digest = await fileSha256(partial, signal)
  if (digest !== definition.sha256) {
    await fs.rm(partial, { force: true })
    throw new Error(`文件 SHA-256 校验失败：${definition.path}`)
  }
  await fs.rename(partial, targetPath)
  onBytes?.(definition.size)
}

async function copyPinnedFile(sourcePath, targetPath, definition, { signal, onBytes }) {
  await fs.mkdir(path.dirname(targetPath), { recursive: true, mode: 0o700 })
  const staged = targetPath + '.copy'
  await fs.rm(staged, { force: true })
  try {
    await fs.copyFile(sourcePath, staged, fsConstants.COPYFILE_FICLONE)
    const stat = await fs.lstat(staged)
    if (!stat.isFile() || stat.size !== definition.size) {
      throw new Error(`本地缓存文件大小不符：${definition.path}`)
    }
    const digest = await fileSha256(staged, signal)
    if (digest !== definition.sha256) {
      throw new Error(`本地缓存文件校验失败：${definition.path}`)
    }
    await fs.rename(staged, targetPath)
    onBytes?.(definition.size)
  } catch (error) {
    await fs.rm(staged, { force: true }).catch(() => {})
    throw error
  }
}

/**
 * Downloads (or reuses from local ModelScope cache) the pinned redaction model package into a
 * staging directory, verifies every file's size and SHA-256, and atomically publishes it to
 * `targetDir`. Interrupted downloads retain verified files and `.partial` weights for resume.
 */
export async function installPrivacyPackage({
  targetDir,
  catalog = defaultPrivacyPackageCatalog(),
  fetchImpl = fetch,
  home = os.homedir(),
  signal,
  onProgress,
  retryDelayMs = RETRY_BASE_MS,
}) {
  const files = catalog.files || []
  const total = packageTotalBytes(catalog)
  const stagingDir = targetDir + '.staging'
  const backupDir = targetDir + '.old'
  await fs.mkdir(stagingDir, { recursive: true, mode: 0o700 })

  const reusableDir = findReusablePackageDir({ catalog, home })
  let completedBytes = 0

  for (let index = 0; index < files.length; index += 1) {
    const definition = files[index]
    const destPath = safeRelativePath(stagingDir, definition.path)
    const report = (state, fileBytes) => {
      onProgress?.({
        state,
        received: Math.min(total, completedBytes + fileBytes),
        total,
        currentFile: definition.path,
        fileIndex: index + 1,
        fileCount: files.length,
        source: reusableDir ? 'cache' : 'modelscope',
      })
    }

    if (await matchesPinnedFile(destPath, definition, signal)) {
      completedBytes += definition.size
      report('downloading', 0)
      continue
    }

    let installedFromCache = false
    if (reusableDir) {
      try {
        report('verifying', 0)
        await copyPinnedFile(safeRelativePath(reusableDir, definition.path), destPath, definition, {
          signal,
          onBytes: bytes => report('verifying', bytes),
        })
        installedFromCache = true
      } catch (error) {
        if (signal?.aborted) throw error
        // Local cache file did not match pinned digest; fall back to clean remote download.
      }
    }

    if (!installedFromCache) {
      let lastError = null
      for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt += 1) {
        try {
          report('downloading', 0)
          await downloadPinnedFile(destPath, definition, {
            signal,
            fetchImpl,
            onBytes: bytes => report('downloading', bytes),
          })
          lastError = null
          break
        } catch (error) {
          lastError = error
          if (signal?.aborted || attempt >= MAX_ATTEMPTS || !isRetryableNetworkError(error)) throw error
          await sleep(retryDelayMs * attempt, signal)
        }
      }
      if (lastError) throw lastError
    }

    completedBytes += definition.size
  }

  onProgress?.({
    state: 'verifying',
    received: total,
    total,
    currentFile: 'manifest.json',
    fileIndex: files.length,
    fileCount: files.length,
    source: reusableDir ? 'cache' : 'modelscope',
  })

  // Final fail-closed verification pass before atomic publish.
  for (const definition of files) {
    const destPath = safeRelativePath(stagingDir, definition.path)
    if (!(await matchesPinnedFile(destPath, definition, signal))) {
      throw new Error(`模型包最终校验失败：${definition.path}`)
    }
  }

  await fs.rm(backupDir, { recursive: true, force: true })
  const hadExisting = existsSync(targetDir)
  if (hadExisting) await fs.rename(targetDir, backupDir)
  try {
    await fs.rename(stagingDir, targetDir)
  } catch (error) {
    if (hadExisting && existsSync(backupDir) && !existsSync(targetDir)) {
      await fs.rename(backupDir, targetDir).catch(() => {})
    }
    throw error
  }
  await fs.rm(backupDir, { recursive: true, force: true }).catch(() => {})
  return { targetDir, totalBytes: total, reusedCache: Boolean(reusableDir) }
}

export async function removePrivacyPackageFiles(targetDir) {
  await Promise.all([
    fs.rm(targetDir, { recursive: true, force: true }),
    fs.rm(targetDir + '.staging', { recursive: true, force: true }),
    fs.rm(targetDir + '.old', { recursive: true, force: true }),
  ])
}
