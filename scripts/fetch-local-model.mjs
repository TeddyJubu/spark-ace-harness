// Downloads the pinned prebuilt local-model runtime (resources/local-model/runtime.json), verifies
// both the archive SHA-256 and the extracted runtime-manifest.json, and installs it atomically into
// resources/local-model/runtime/<platform>-<arch>/.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { execFileSync, spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { localModelAssets } from './local-model-assets.mjs'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const TAR = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar'
const SHA256_PATTERN = /^[a-f0-9]{64}$/i

function readOption(args, name, fallback = null) {
  const index = args.indexOf(`--${name}`)
  return index >= 0 ? String(args[index + 1] || '').trim() : fallback
}

export function resolveRuntimeDownload({ pin, target, baseUrl = '', token = '' }) {
  const entry = pin?.targets?.[target]
  if (!entry) throw new Error(`resources/local-model/runtime.json 未配置 ${target}`)
  if (!entry.asset) throw new Error(`resources/local-model/runtime.json 未配置 ${target} 的预编译资产名`)
  const normalizedBase = baseUrl.replace(/\/+$/, '')
  if (normalizedBase) {
    return { mode: 'direct', url: `${normalizedBase}/${entry.asset}`, asset: entry.asset, sha256: entry.sha256 ?? null }
  }
  const repository = pin?.release?.repository
  const tag = pin?.release?.tag
  if (!repository || !tag) {
    throw new Error('resources/local-model/runtime.json 未配置预编译发布的 release.repository 或 release.tag')
  }
  const publicUrl = `https://github.com/${repository}/releases/download/${tag}/${entry.asset}`
  if (token) {
    return { mode: 'github-api', repository, tag, url: publicUrl, asset: entry.asset, sha256: entry.sha256 ?? null }
  }
  return { mode: 'direct', repository, tag, url: publicUrl, asset: entry.asset, sha256: entry.sha256 ?? null }
}

export function verifyArchiveSha256(bytes, expectedSha256, asset) {
  if (typeof expectedSha256 !== 'string' || !SHA256_PATTERN.test(expectedSha256)) {
    throw new Error(`resources/local-model/runtime.json 尚未锁定 ${asset} 的预编译 SHA-256。请先通过 runtime-release 发布并回填 sha256，或运行 pnpm runtime:build 从源码构建。`)
  }
  const digest = createHash('sha256').update(bytes).digest('hex')
  if (digest !== expectedSha256.toLowerCase()) {
    throw new Error(`${asset} 校验失败：期望 ${expectedSha256.toLowerCase()}，实际 ${digest}`)
  }
  return digest
}

async function downloadBuffer(source, { token = '', fetchImpl = fetch } = {}) {
  if (source.mode === 'github-api') {
    const apiHeaders = {
      accept: 'application/vnd.github+json',
      authorization: `Bearer ${token}`,
      'user-agent': 'SparkACEHarness-runtime-fetch',
      'x-github-api-version': '2022-11-28',
    }
    const releaseUrl = `https://api.github.com/repos/${source.repository}/releases/tags/${encodeURIComponent(source.tag)}`
    const releaseRes = await fetchImpl(releaseUrl, { headers: apiHeaders })
    if (!releaseRes.ok) {
      throw new Error(`查询预编译发布失败：${releaseRes.status} ${releaseUrl}`)
    }
    const release = await releaseRes.json()
    const matched = (release.assets || []).find(item => item.name === source.asset)
    if (!matched?.url) {
      throw new Error(`Release ${source.tag} 中未找到资产 ${source.asset}`)
    }
    const assetRes = await fetchImpl(matched.url, {
      headers: { ...apiHeaders, accept: 'application/octet-stream' },
    })
    if (!assetRes.ok) {
      throw new Error(`下载预编译运行时失败：${assetRes.status} ${matched.url}`)
    }
    return Buffer.from(await assetRes.arrayBuffer())
  }

  const response = await fetchImpl(source.url, { headers: { 'user-agent': 'SparkACEHarness-runtime-fetch' } })
  if (response.ok) return Buffer.from(await response.arrayBuffer())

  if (response.status === 404 && source.repository && source.tag && fetchImpl === fetch) {
    const hasGh = spawnSync('gh', ['--version'], { stdio: 'ignore', shell: false }).status === 0
    if (hasGh) {
      const staging = await fs.mkdtemp(path.join(os.tmpdir(), 'sparkace-gh-runtime-'))
      try {
        const destination = path.join(staging, source.asset)
        const result = spawnSync('gh', [
          'release', 'download', source.tag,
          '--repo', source.repository,
          '--pattern', source.asset,
          '--output', destination,
          '--clobber',
        ], { env: { ...process.env, GH_PROMPT_DISABLED: '1' }, encoding: 'utf8', shell: false })
        if (result.status === 0) return await fs.readFile(destination)
      } finally {
        await fs.rm(staging, { recursive: true, force: true })
      }
    }
  }

  const hint = response.status === 404
    ? '（如仓库为私有请先运行 gh auth login 或设置 GITHUB_TOKEN，并确认已发布该 runtime tag；也可运行 pnpm runtime:build 从源码构建）'
    : ''
  throw new Error(`下载预编译运行时失败：${response.status} ${source.url}${hint}`)
}

export async function fetchLocalModel({
  rootDir = root,
  platform = process.platform,
  arch = process.arch,
  archivePath = '',
  baseUrl = process.env.SPARKACEHARNESS_RUNTIME_BASE_URL || '',
  token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN || '',
  force = false,
  fetchImpl = fetch,
} = {}) {
  const target = `${platform}-${arch}`
  const pin = JSON.parse(await fs.readFile(path.join(rootDir, 'resources/local-model/runtime.json'), 'utf8'))
  const destination = path.join(rootDir, 'resources/local-model/runtime', target)

  if (!force) {
    try {
      await localModelAssets({ root: rootDir, platform, arch, directory: destination })
      return { target, destination, status: 'cached' }
    } catch {
      // Missing or outdated runtime; proceed with fetching the pinned prebuilt archive.
    }
  }

  const source = resolveRuntimeDownload({ pin, target, baseUrl, token })
  if (typeof source.sha256 !== 'string' || !SHA256_PATTERN.test(source.sha256)) {
    throw new Error(`resources/local-model/runtime.json 尚未锁定 ${source.asset} 的预编译 SHA-256。请先通过 runtime-release 发布并回填 sha256，或运行 pnpm runtime:build 从源码构建。`)
  }

  const bytes = archivePath
    ? await fs.readFile(path.resolve(archivePath))
    : await downloadBuffer(source, { token, fetchImpl })
  const digest = verifyArchiveSha256(bytes, source.sha256, source.asset)

  await fs.mkdir(path.dirname(destination), { recursive: true })
  const work = await fs.mkdtemp(path.join(path.dirname(destination), `.fetch-${target}-`))
  try {
    const stagedArchive = path.join(work, source.asset)
    const extracted = path.join(work, 'extracted')
    await fs.mkdir(extracted, { recursive: true })
    await fs.writeFile(stagedArchive, bytes)
    execFileSync(TAR, ['-xf', stagedArchive, '-C', extracted], { stdio: 'inherit' })
    await localModelAssets({ root: rootDir, platform, arch, directory: extracted })
    await fs.rm(destination, { recursive: true, force: true })
    await fs.rename(extracted, destination)
    return { target, destination, asset: source.asset, sha256: digest, status: 'installed' }
  } finally {
    await fs.rm(work, { recursive: true, force: true })
  }
}

async function main() {
  const args = process.argv.slice(2)
  const platform = readOption(args, 'platform', process.platform)
  const arch = readOption(args, 'arch', process.arch)
  const archivePath = readOption(args, 'archive', '')
  const baseUrl = readOption(args, 'base-url', process.env.SPARKACEHARNESS_RUNTIME_BASE_URL || '')
  const force = args.includes('--force')
  const result = await fetchLocalModel({ rootDir: root, platform, arch, archivePath, baseUrl, force })
  if (result.status === 'cached') {
    console.log(`local-model runtime (${result.target}) 已就绪 → ${path.relative(root, result.destination)}`)
  } else {
    console.log(`local-model runtime (${result.asset}) → ${path.relative(root, result.destination)}`)
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main()
}
