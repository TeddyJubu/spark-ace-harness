import fs from 'node:fs/promises'
import { createReadStream, createWriteStream, constants as fsConstants } from 'node:fs'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { Readable, Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'

export async function verifyModelFile(filename, definition, signal, progress) {
  const stat = await fs.lstat(filename)
  if (!stat.isFile() || stat.size !== definition.size) throw new Error('模型文件大小不符：' + definition.name)
  const hash = createHash('sha256')
  let read = 0
  for await (const bytes of createReadStream(filename, { signal })) { hash.update(bytes); read += bytes.length; progress?.(read) }
  if (hash.digest('hex') !== definition.sha256) throw new Error('模型文件校验失败：' + definition.name)
}

// Where other tools keep the same pinned file. Ollama names blobs by their sha256; the hub caches keep the repository path.
export function reusableModelPaths({ repository, definition, home, env = {} }) {
  const [owner, name] = repository.split('/')
  const ollama = env.OLLAMA_MODELS || path.join(home, '.ollama', 'models')
  return [
    path.join(ollama, 'blobs', `sha256-${definition.sha256}`),
    path.join(home, '.cache', 'modelscope', 'hub', 'models', owner, name, definition.path),
    path.join(home, '.cache', 'modelscope', 'hub', owner, name, definition.path),
    path.join(home, '.lmstudio', 'models', owner, name, definition.path),
    path.join(home, '.cache', 'lm-studio', 'models', owner, name, definition.path),
    path.join(home, 'Downloads', definition.name),
  ]
}

export async function findReusableModelFile(options) {
  const { definition, home, env = {} } = options
  const candidates = reusableModelPaths(options)
  const hub = path.join(env.HF_HUB_CACHE || path.join(env.HF_HOME || path.join(home, '.cache', 'huggingface'), 'hub'), `models--${options.repository.replace('/', '--')}`, 'snapshots')
  for (const snapshot of await fs.readdir(hub).catch(error => { if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return []; throw error })) candidates.push(path.join(hub, snapshot, definition.path))
  for (const candidate of candidates) {
    const stat = await fs.stat(candidate).catch(error => { if (['ENOENT', 'ENOTDIR', 'EACCES', 'EPERM'].includes(error.code)) return null; throw error })
    if (stat?.isFile() && stat.size === definition.size) return candidate
  }
  return null
}

// Copy (a clone on APFS/ReFS, so no extra space) and publish only after the copy itself matches the pinned digest.
export async function importModelFile(source, filename, definition, { signal, progress }) {
  const stat = await fs.stat(source)
  if (!stat.isFile() || stat.size !== definition.size) throw new Error('所选文件不是该模型：大小不符')
  await fs.mkdir(path.dirname(filename), { recursive: true, mode: 0o700 })
  const staged = filename + '.import'
  await fs.rm(staged, { force: true })
  try {
    await fs.copyFile(source, staged, fsConstants.COPYFILE_FICLONE)
    await verifyModelFile(staged, definition, signal, progress)
  } catch (error) { await fs.rm(staged, { force: true }); throw error.message.startsWith('模型文件校验失败') ? new Error('所选文件不是该模型：内容校验不一致') : error }
  await fs.rm(filename + '.partial', { force: true })
  await fs.rename(staged, filename)
}

// Stream to disk, resume only a validated HTTP range, and publish only the pinned digest.
export async function downloadModelFile(filename, definition, { signal, progress, fetchImpl = fetch }) {
  await fs.mkdir(path.dirname(filename), { recursive: true, mode: 0o700 })
  const partial = filename + '.partial'
  let offset = 0
  try { const stat = await fs.lstat(partial); if (!stat.isFile()) throw new Error('下载路径必须为普通文件'); offset = stat.size } catch (error) { if (error.code !== 'ENOENT') throw error }
  if (offset > definition.size) throw new Error('断点文件超过模型大小，请移除下载后重试')
  if (offset < definition.size) {
    const response = await fetchImpl(definition.url, { signal, headers: offset ? { Range: `bytes=${offset}-`, 'Accept-Encoding': 'identity' } : { 'Accept-Encoding': 'identity' } })
    if (!response.ok) { await response.body?.cancel(); throw new Error('模型下载失败：HTTP ' + response.status) }
    if (offset && (response.status !== 206 || response.headers.get('content-range') !== `bytes ${offset}-${definition.size - 1}/${definition.size}`)) { await response.body?.cancel(); throw new Error('下载服务没有返回请求的完整断点范围') }
    if (!offset && response.status !== 200) { await response.body?.cancel(); throw new Error('模型下载响应不是完整文件') }
    let received = offset
    const meter = new Transform({ transform(bytes, _, callback) { received += bytes.length; if (received > definition.size) return callback(new Error('下载超过模型文件大小')); progress?.(received); callback(null, bytes) } })
    await pipeline(Readable.fromWeb(response.body), meter, createWriteStream(partial, { flags: offset ? 'a' : 'w', mode: 0o600 }), { signal })
  }
  try { await verifyModelFile(partial, definition, signal) }
  catch (error) {
    // Keep incomplete transfers for resume. A complete file with a bad digest must be downloaded again.
    if (error.message.startsWith('模型文件校验失败')) await fs.rm(partial, { force: true })
    throw error
  }
  await fs.rename(partial, filename)
}
