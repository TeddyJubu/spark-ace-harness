import fs from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { localModelAssets } from './local-model-assets.mjs'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const TAR = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar'

function readOption(args, name, fallback = null) {
  const index = args.indexOf(`--${name}`)
  return index >= 0 ? String(args[index + 1] || '').trim() : fallback
}

export async function packageLocalModel({
  rootDir = root,
  platform = process.platform,
  arch = process.arch,
  outDir = path.join(rootDir, 'dist', 'runtime'),
  runtimeDir = path.join(rootDir, 'resources', 'local-model', 'runtime', `${platform}-${arch}`),
} = {}) {
  const target = `${platform}-${arch}`
  const pin = JSON.parse(await fs.readFile(path.join(rootDir, 'resources/local-model/runtime.json'), 'utf8'))
  const entry = pin.targets[target]
  if (!entry?.asset) throw new Error(`resources/local-model/runtime.json 未配置 ${target} 的预编译资产名`)

  await localModelAssets({ root: rootDir, platform, arch, directory: runtimeDir })
  await fs.mkdir(outDir, { recursive: true })
  const archivePath = path.join(outDir, entry.asset)
  await fs.rm(archivePath, { force: true })

  if (entry.asset.endsWith('.tar.gz')) {
    execFileSync(TAR, ['-czf', archivePath, '-C', runtimeDir, '.'], { stdio: 'inherit' })
  } else if (entry.asset.endsWith('.zip')) {
    execFileSync(TAR, ['-a', '-cf', archivePath, '-C', runtimeDir, '.'], { stdio: 'inherit' })
  } else {
    throw new Error(`不支持的运行时归档格式：${entry.asset}`)
  }

  const bytes = await fs.readFile(archivePath)
  const sha256 = createHash('sha256').update(bytes).digest('hex')
  const checksumPath = `${archivePath}.sha256`
  await fs.writeFile(checksumPath, `${sha256}  ${entry.asset}\n`, 'utf8')
  return { target, asset: entry.asset, archivePath, checksumPath, size: bytes.length, sha256 }
}

async function main() {
  const args = process.argv.slice(2)
  const platform = readOption(args, 'platform', process.platform)
  const arch = readOption(args, 'arch', process.arch)
  const outDir = path.resolve(readOption(args, 'out', path.join(root, 'dist', 'runtime')))
  const result = await packageLocalModel({ rootDir: root, platform, arch, outDir })
  console.log(`${result.asset} (${result.size} bytes) sha256=${result.sha256}`)
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main()
}
