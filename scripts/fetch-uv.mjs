// Places the pinned uv (resources/uv.json) in resources/bin/<platform>-<arch>/ for the skill runtime,
// verified by sha256. Extraction uses the system tar (bsdtar on macOS and Windows reads .zip too).
import fs from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const TAR = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar'
const pin = JSON.parse(await fs.readFile(path.join(root, 'resources/uv.json'), 'utf8'))
const option = name => { const index = process.argv.indexOf(`--${name}`); return index > 0 ? process.argv[index + 1] : null }
const target = `${option('platform') || process.platform}-${option('arch') || process.arch}`
const force = process.argv.includes('--force')
const entry = pin.targets[target]
if (!entry) throw new Error(`resources/uv.json 未配置 ${target}`)

const name = target.startsWith('win32') ? 'uv.exe' : 'uv'
const destination = path.join(root, 'resources/bin', target)
const binaryPath = path.join(destination, name)
const manifestPath = path.join(destination, 'uv-manifest.json')

async function isCached() {
  try {
    const manifest = JSON.parse(await fs.readFile(manifestPath, 'utf8'))
    if (manifest.version !== pin.version || manifest.target !== target || manifest.name !== name) return false
    const bytes = await fs.readFile(binaryPath)
    return bytes.length === manifest.size && createHash('sha256').update(bytes).digest('hex') === manifest.sha256
  } catch {
    return false
  }
}

if (!force && await isCached()) {
  console.log(`uv ${pin.version} 已就绪 → ${path.relative(root, binaryPath)}`)
  process.exit(0)
}

const url = `https://github.com/astral-sh/uv/releases/download/${pin.version}/${entry.asset}`
async function download(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`下载 uv 失败：${response.status} ${url}`)
  return Buffer.from(await response.arrayBuffer())
}

let bytes, expected = entry.sha256
try {
  bytes = await download(url)
} catch (error) {
  if (!entry.wheel?.url.endsWith(`/uv-${pin.version}-py3-none-win_amd64.whl`)) throw error
  console.warn('GitHub Release 下载失败，改用同版本的 PyPI 镜像包')
  bytes = await download(entry.wheel.url)
  expected = entry.wheel.sha256
}
const digest = createHash('sha256').update(bytes).digest('hex')
if (digest !== expected) throw new Error(`uv 校验失败：期望 ${expected}，实际 ${digest}`)

const work = await fs.mkdtemp(path.join(root, '.cache-uv-'))
try {
  const archive = path.join(work, entry.asset)
  await fs.writeFile(archive, bytes)
  execFileSync(TAR, ['-xf', archive, '-C', work], { stdio: 'inherit' })
  const found = (await fs.readdir(work, { recursive: true })).find(file => path.basename(file) === name)
  if (!found) throw new Error('uv 压缩包中没有 ' + name)
  await fs.mkdir(destination, { recursive: true })
  await fs.copyFile(path.join(work, found), binaryPath)
  await fs.chmod(binaryPath, 0o755)
  const binaryBytes = await fs.readFile(binaryPath)
  await fs.writeFile(manifestPath, JSON.stringify({
    version: pin.version,
    target,
    name,
    size: binaryBytes.length,
    sha256: createHash('sha256').update(binaryBytes).digest('hex'),
  }, null, 2) + '\n')
  console.log(`uv ${pin.version} → ${path.relative(root, binaryPath)}`)
} finally { await fs.rm(work, { recursive: true, force: true }) }
