import { execFile } from 'node:child_process'
import fs from 'node:fs/promises'
import path from 'node:path'
import { promisify } from 'node:util'
import { readJson, writeJson } from '../engine/store.js'
import { verifyModelFile } from './model-files.js'

const run = promisify(execFile)
const prefix = 'SparkACEHarness Models-'
const invalidDirectory = '请选择有效的模型存储文件夹。'
const missing = '模型目录不可用，请重新连接磁盘。'
const inspect = async filename => fs.lstat(filename).catch(error => {
  if (error.code !== 'ENOENT') throw error
  return null
})

async function localVolumes() {
  if (process.platform === 'darwin') return (await fs.readdir('/Volumes')).map(name => path.join('/Volumes', name))
  const windows = process.env.SystemRoot || process.env.WINDIR
  if (!windows) return []
  const powershell = path.join(windows, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  const script = "[IO.DriveInfo]::GetDrives() | Where-Object { $_.DriveType -in 'Fixed', 'Removable' -and $_.IsReady } | ForEach-Object { $_.Name }"
  const { stdout } = await run(powershell, ['-NoProfile', '-NonInteractive', '-Command', script], { timeout: 5000, windowsHide: true })
  return stdout.split(/\r?\n/).filter(name => /^[a-z]:\\$/i.test(name))
}

async function macDisk(mount) {
  const { stdout } = await run('/usr/sbin/diskutil', ['info', '-plist', mount], { timeout: 5000 })
  const parent = stdout.match(/<key>ParentWholeDisk<\/key>\s*<string>(disk\d+)<\/string>/)?.[1]
  if (!parent) throw new Error('无法识别磁盘。')
  return parent
}

// This policy ranks automatic destinations only. A manually chosen folder may be on any volume.
export async function preferredModelVolume(directory, { platform = process.platform, env = process.env, stat = fs.stat, disk = macDisk } = {}) {
  const target = await stat(directory)
  if (!target.isDirectory()) return false
  if (platform === 'win32') {
    const windows = env.SystemRoot || env.WINDIR || (env.SystemDrive && env.SystemDrive + '\\')
    return Boolean(windows) && target.dev !== (await stat(windows)).dev
  }
  if (platform === 'darwin') {
    const data = '/System/Volumes/Data'
    const mount = directory.match(/^\/Volumes\/[^/]+/)?.[0]
    // APFS volumes in a startup container share storage. Compare with the writable Data volume.
    return Boolean(mount) && target.dev === (await stat(mount)).dev && target.dev !== (await stat(data)).dev &&
      await disk(mount) !== await disk(data)
  }
  return false
}

const filesFor = model => [
  [path.join(model.id, model.files[0].name), model.files[0]],
  ...[model.draft?.file, model.draft?.source].filter(Boolean).map(file => [path.join(model.id, 'draft', file.name), file]),
]

export class ModelStorage {
  constructor(root, { volumes = localVolumes, preferredVolume = preferredModelVolume } = {}) {
    this.preference = path.join(root, 'model-directory.json')
    this.legacy = path.join(root, 'models')
    this.volumes = volumes
    this.preferredVolume = preferredVolume
    this.directory = null
  }
  async load() {
    try {
      const directory = await readJson(this.preference, null)
      if (directory === null) return
      if (typeof directory !== 'string' || !path.isAbsolute(directory) ||
        (path.relative(this.legacy, directory) && !path.basename(directory).startsWith(prefix))) {
        throw new Error('invalid model directory')
      }
      this.directory = directory
    } catch {
      this.warning = '无法读取已保存的模型位置，请重新选择文件夹。'
    }
  }
  async prepare(model, models, signal) {
    if (!this.directory) {
      if (this.warning) throw new Error(this.warning)
      this.pending ??= this.selectDefault(models, signal).finally(() => { this.pending = null })
      await this.pending
    }
    const root = await inspect(this.directory)
    if (!root?.isDirectory()) throw new Error(missing)
    for (const folder of [model.id, path.join(model.id, 'draft')]) {
      const entry = await inspect(path.join(this.directory, folder))
      if (entry && (!entry.isDirectory() || entry.dev !== root.dev)) throw new Error(invalidDirectory)
    }
  }
  async selectDefault(models, signal) {
    // Keep files already in the data directory, including interrupted transfers.
    const root = path.dirname(this.legacy)
    const dataDir = await fs.realpath(path.dirname(root))
    if (await this.preferredVolume(dataDir).catch(() => false)) return this.useDataDirectory(signal)
    for (const [name] of models.flatMap(filesFor)) {
      const filename = path.join(this.legacy, name)
      if (await inspect(filename) || await inspect(filename + '.partial')) return this.useDataDirectory(signal)
    }
    const volumes = await this.volumes().catch(() => [])
    const candidates = []
    for (const volume of volumes) {
      try {
        if (!await this.preferredVolume(await fs.realpath(volume))) continue
        const { bavail, bsize } = await fs.statfs(volume, { bigint: true })
        if (bavail > 0n) candidates.push({ volume, free: bavail * bsize })
      } catch { continue }
    }
    candidates.sort((a, b) => a.free === b.free ? a.volume.localeCompare(b.volume) : a.free > b.free ? -1 : 1)
    for (const { volume } of candidates) {
      signal.throwIfAborted()
      try { await this.move(volume, [], signal); return }
      catch (error) {
        if (!['EACCES', 'EPERM', 'EROFS', 'ENOENT', 'ENOSPC'].includes(error.code)) throw error
      }
    }
    // A single-drive Windows PC and a Mac with only its internal startup container can still download.
    return this.useDataDirectory(signal)
  }
  async useDataDirectory(signal) {
    signal.throwIfAborted()
    const root = path.dirname(this.legacy)
    const dataDir = await fs.realpath(path.dirname(root))
    const device = (await fs.stat(dataDir)).dev
    const localRoot = await inspect(root)
    if (localRoot && (!localRoot.isDirectory() || localRoot.dev !== device)) throw new Error(invalidDirectory)
    await fs.mkdir(root, { recursive: true, mode: 0o700 })
    const existing = await inspect(this.legacy)
    if (existing && (!existing.isDirectory() || existing.dev !== device)) throw new Error(invalidDirectory)
    await fs.mkdir(this.legacy, { recursive: true, mode: 0o700 })
    await writeJson(this.preference, this.legacy)
    this.directory = this.legacy
  }
  async move(parent, models, signal) {
    if (typeof parent !== 'string' || !path.isAbsolute(parent)) throw new Error(invalidDirectory)
    const base = await fs.realpath(parent)
    if (!(await fs.stat(base)).isDirectory()) throw new Error(invalidDirectory)
    const source = this.directory ?? this.legacy
    const sourceEntry = await inspect(source)
    if (this.directory && !sourceEntry?.isDirectory()) throw new Error(missing)
    const canonicalSource = sourceEntry ? await fs.realpath(source) : null
    if (base === canonicalSource) return
    if (canonicalSource && base.startsWith(canonicalSource + path.sep)) throw new Error('请选择当前模型目录之外的位置。')
    const destination = await fs.mkdtemp(path.join(base, prefix))
    const copied = []
    try {
      for (const [name, definition] of models.flatMap(filesFor)) {
        for (const suffix of ['', '.partial']) {
          signal.throwIfAborted()
          const from = path.join(source, name + suffix)
          const entry = await inspect(from)
          if (!entry) continue
          if (!entry.isFile() || path.relative(path.join(canonicalSource, name + suffix), await fs.realpath(from))) throw new Error('模型文件必须是普通文件。')
          const to = path.join(destination, name + suffix)
          await fs.mkdir(path.dirname(to), { recursive: true, mode: 0o700 })
          await fs.copyFile(from, to)
          if (!suffix) await verifyModelFile(to, definition, signal)
          else if ((await fs.stat(to)).size !== entry.size) throw new Error('模型断点文件复制不完整。')
          copied.push(from)
        }
      }
      signal.throwIfAborted()
      await writeJson(this.preference, destination)
    } catch (error) {
      await fs.rm(destination, { recursive: true, force: true })
      throw error
    }
    this.directory = destination
    this.warning = null
    for (const from of copied) await fs.unlink(from).catch(() => { this.warning = '模型已迁移，部分旧文件仍在原位置。' })
  }
}
