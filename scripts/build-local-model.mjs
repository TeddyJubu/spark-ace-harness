import fs from 'node:fs'
import os from 'node:os'
import { createHash } from 'node:crypto'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const TAR = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar'
const pin = JSON.parse(fs.readFileSync(path.join(projectRoot, 'resources/local-model/runtime.json'), 'utf8'))
export const RUNTIME_REPOSITORY = pin.repository
export const RUNTIME_COMMIT = pin.commit
export const RUNTIME_BUILD_FLAVOR = 'dynamic-backends-no-ui-v4'
const SOURCE_ARCHIVE_TIMEOUT_MS = 300_000

export function calculateBuildParallelism(parallelism = os.availableParallelism?.() || os.cpus().length || 4) {
  return Math.max(2, Math.min(6, Math.floor(Number(parallelism || 4) * 0.5)))
}

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {
    cwd: options.cwd || projectRoot,
    stdio: 'inherit',
    env: process.env,
    shell: false,
  })
  if (result.error) throw result.error
  if (result.status !== 0) throw new Error(`${command} ${args.join(' ')} 执行失败`)
}

function readOption(name, fallback) {
  const index = process.argv.indexOf(`--${name}`)
  return index >= 0 ? String(process.argv[index + 1] || '').trim() : fallback
}

function commandAvailable(command) {
  const probe = spawnSync(command, ['--version'], {
    cwd: projectRoot,
    stdio: 'ignore',
    env: process.env,
    shell: false,
  })
  return !probe.error && probe.status === 0
}

export function copyRuntimeFiles(sourceDir, targetDir) {
  fs.mkdirSync(targetDir, { recursive: true })
  for (const entry of fs.readdirSync(sourceDir, { withFileTypes: true })) {
    const sourcePath = path.join(sourceDir, entry.name)
    const targetPath = path.join(targetDir, entry.name)
    if (entry.isSymbolicLink()) {
      fs.symlinkSync(fs.readlinkSync(sourcePath), targetPath)
      continue
    }
    if (entry.isFile()) fs.copyFileSync(sourcePath, targetPath)
  }
}

function listMachORpaths(filePath) {
  const result = spawnSync('otool', ['-l', filePath], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  if (result.status !== 0) return []

  const rpaths = []
  const lines = String(result.stdout || '').split(/\r?\n/)
  for (let index = 0; index < lines.length; index += 1) {
    if (lines[index].trim() !== 'cmd LC_RPATH') continue
    const pathLine = lines[index + 2] || ''
    const match = pathLine.match(/^\s*path\s+(.+?)\s+\(offset\s+\d+\)/)
    if (match?.[1]) rpaths.push(match[1])
  }
  return rpaths
}

export function repairDarwinRuntimeRpaths(runtimeDir, sourceRpath) {
  if (process.platform !== 'darwin') return

  for (const entry of fs.readdirSync(runtimeDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue
    const filePath = path.join(runtimeDir, entry.name)
    for (const rpath of listMachORpaths(filePath)) {
      if (rpath !== sourceRpath) continue
      const result = spawnSync('install_name_tool', ['-rpath', rpath, '@loader_path', filePath], {
        cwd: projectRoot,
        stdio: 'inherit',
      })
      if (result.status !== 0) {
        throw new Error(`修复本地模型运行时 rpath 失败: ${filePath}`)
      }
    }
  }
}

// MSVC 构建的 llama-server 依赖 VC++ 运行库与 OpenMP；随运行时一起放在 exe 旁（app-local），
// 用户电脑没有安装 Visual C++ Redistributable 时也能启动。
export const WINDOWS_REQUIRED_RUNTIME_DLLS = ['msvcp140.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll']

function newestChild(dir, pattern) {
  if (!dir || !fs.existsSync(dir)) return null
  const names = fs.readdirSync(dir).filter((name) => pattern.test(name))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
  return names.length ? path.join(dir, names[names.length - 1]) : null
}

export function findWindowsRedistDir({ env = process.env, arch = 'x64', spawnSyncImpl = spawnSync } = {}) {
  const roots = []
  if (env.VCToolsRedistDir) roots.push(env.VCToolsRedistDir)
  const vswhere = path.join(env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)', 'Microsoft Visual Studio', 'Installer', 'vswhere.exe')
  if (fs.existsSync(vswhere)) {
    const result = spawnSyncImpl(vswhere, ['-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'], { encoding: 'utf8' })
    const installation = String(result.stdout || '').trim().split(/\r?\n/)[0]
    const version = installation && newestChild(path.join(installation, 'VC', 'Redist', 'MSVC'), /^\d+\./)
    if (version) roots.push(version)
  }
  for (const root of roots) {
    const archDir = path.join(root, arch)
    const crt = newestChild(archDir, /^Microsoft\.VC\d+\.CRT$/)
    const openmp = newestChild(archDir, /^Microsoft\.VC\d+\.OpenMP$/)
    if (crt && openmp) return { crt, openmp }
  }
  return null
}

export function copyWindowsRuntimeDlls(targetDir, redist) {
  if (!redist) {
    throw new Error('未找到 Visual C++ 运行库（Microsoft.VC*.CRT / OpenMP）。请在安装了“使用 C++ 的桌面开发”的 Visual Studio 环境中构建。')
  }
  for (const dir of [redist.crt, redist.openmp]) {
    for (const name of fs.readdirSync(dir)) {
      if (name.toLowerCase().endsWith('.dll')) fs.copyFileSync(path.join(dir, name), path.join(targetDir, name.toLowerCase()))
    }
  }
  const missing = WINDOWS_REQUIRED_RUNTIME_DLLS.filter((name) => !fs.existsSync(path.join(targetDir, name)))
  if (missing.length) throw new Error(`Visual C++ 运行库不完整，缺少：${missing.join(', ')}`)
}

export function buildConfigureArgs({ sourceDir, buildDir, platform, arch, backends, cpuVariants }) {
  const enabledBackends = new Set(backends)
  const args = [
    '-S', sourceDir,
    '-B', buildDir,
    '-DLLAMA_BUILD_SERVER=ON',
    '-DLLAMA_BUILD_TOOLS=ON',
    '-DLLAMA_BUILD_COMMON=ON',
    '-DBUILD_SHARED_LIBS=ON',
    '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_APP=OFF',
    '-DLLAMA_BUILD_UI=OFF',
    '-DLLAMA_USE_PREBUILT_UI=OFF',
    '-DLLAMA_OPENSSL=OFF',
    '-DGGML_CURL=OFF',
    '-DGGML_BACKEND_DL=ON',
    `-DGGML_METAL=${enabledBackends.has('metal') ? 'ON' : 'OFF'}`,
    `-DGGML_CUDA=${enabledBackends.has('cuda') ? 'ON' : 'OFF'}`,
    `-DGGML_VULKAN=${enabledBackends.has('vulkan') ? 'ON' : 'OFF'}`,
    '-DGGML_NATIVE=OFF',
    // One CPU backend per instruction set level, chosen at run time for the user's CPU.
    `-DGGML_CPU_ALL_VARIANTS=${cpuVariants ? 'ON' : 'OFF'}`,
    '-DCMAKE_BUILD_TYPE=Release',
  ]
  if (platform === 'darwin') {
    args.push(`-DCMAKE_OSX_ARCHITECTURES=${arch === 'x64' ? 'x86_64' : 'arm64'}`)
  }
  return args
}

function prepareGitSource({ sourceDir, repository, commit }) {
  if (fs.existsSync(path.join(sourceDir, '.git'))) {
    try {
      run('git', ['cat-file', '-e', `${commit}^{commit}`], { cwd: sourceDir })
      run('git', ['checkout', '--detach', commit], { cwd: sourceDir })
      return
    } catch {
      fs.rmSync(sourceDir, { recursive: true, force: true })
    }
  }
  run('git', ['clone', '--filter=blob:none', '--no-checkout', repository, sourceDir])
  run('git', ['checkout', '--detach', commit], { cwd: sourceDir })
}

function archiveDigest(file) {
  return createHash('sha256').update(fs.readFileSync(file)).digest('hex')
}

async function downloadSourceArchive({ repository, tag, asset }, destination) {
  const url = `https://github.com/${repository}/releases/download/${tag}/${asset}`
  let bytes
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(SOURCE_ARCHIVE_TIMEOUT_MS) })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    bytes = Buffer.from(await response.arrayBuffer())
  } catch (error) {
    if (!commandAvailable('gh')) {
      throw new Error(`下载推理引擎源码包失败（${error.message}）。私有仓库请先用 gh auth login 登录有权访问 ${repository} 的账号。`, { cause: error })
    }
    console.log(`[local-model-runtime] HTTPS 下载失败（${error.message}），通过已登录的 GitHub CLI 重试`)
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const result = spawnSync('gh', ['release', 'download', tag, '--repo', repository, '--pattern', asset,
        '--output', destination, '--clobber'], {
        env: { ...process.env, GH_PROMPT_DISABLED: '1' },
        encoding: 'utf8',
        timeout: SOURCE_ARCHIVE_TIMEOUT_MS,
      })
      if (result.status === 0) return
      // CLI errors may print the temporary signed asset URL.
      const detail = (result.error?.message || result.stderr?.trim() || `exit ${result.status}`)
        .replace(/(https?:\/\/[^?\s"']+)\?[^\s"']+/gi, '$1')
      if (attempt || !/timeout|timed out|ETIMEDOUT|connection reset|unexpected EOF/i.test(detail)) {
        throw new Error(`GitHub CLI 下载推理引擎源码包失败：${detail}`)
      }
      console.warn(`[local-model-runtime] Release 下载连接中断，重试一次（${detail}）`)
    }
  }
  fs.writeFileSync(destination, bytes)
}

export async function prepareSourceArchive({ sourceDir, cacheRoot, sourceArchive, localArchive }) {
  const { asset, sha256 } = sourceArchive
  const cachedArchive = path.join(cacheRoot, asset)
  const staging = fs.mkdtempSync(path.join(cacheRoot, 'archive-'))
  try {
    let archive = localArchive || cachedArchive
    if (!localArchive && (!fs.existsSync(archive) || archiveDigest(archive) !== sha256)) {
      archive = path.join(staging, asset)
      console.log(`[local-model-runtime] 下载源码包 ${sourceArchive.repository}/${asset}`)
      await downloadSourceArchive(sourceArchive, archive)
    }
    const digest = archiveDigest(archive)
    if (digest !== sha256) throw new Error(`推理引擎源码包 SHA-256 校验失败：期望 ${sha256}，实际 ${digest}`)
    console.log(`[local-model-runtime] 源码包 SHA-256 校验通过 ${asset}`)
    const extracted = path.join(staging, 'source')
    fs.mkdirSync(extracted)
    run(TAR, ['-xf', archive, '-C', extracted])
    if (!fs.existsSync(path.join(extracted, 'CMakeLists.txt'))) throw new Error('推理引擎源码包缺少 CMakeLists.txt')
    if (!localArchive && archive !== cachedArchive) fs.renameSync(archive, cachedArchive)
    fs.rmSync(sourceDir, { recursive: true, force: true })
    fs.renameSync(extracted, sourceDir)
  } finally {
    fs.rmSync(staging, { recursive: true, force: true })
  }
}

export async function main() {
  const platform = readOption('platform', process.platform)
  const arch = readOption('arch', process.arch)
  const sourceOverride = readOption(
    'source-dir',
    process.env.SPARKACEHARNESS_LOCAL_MODEL_RUNTIME_SOURCE_DIR || '',
  )
  if (platform !== process.platform) {
    throw new Error(`本地模型运行时必须在目标系统构建：当前 ${process.platform}，目标 ${platform}`)
  }
  const target = `${platform}-${arch}`
  // Every package for a target carries the same backends, pinned in resources/local-model/runtime.json.
  const pinned = pin.targets[target]
  if (!pinned) throw new Error(`resources/local-model/runtime.json 未配置 ${target} 的推理后端`)
  const { backends, cpuVariants, sourceArchive, quantizer } = pinned
  const pinnedRepository = pinned.repository || RUNTIME_REPOSITORY
  const commit = pinned.commit || RUNTIME_COMMIT
  const repositoryOverride = readOption('repository', process.env.SPARKACEHARNESS_LOCAL_MODEL_RUNTIME_REPOSITORY || '')
  const localArchive = readOption('source-archive', '')
  if (localArchive && (!sourceArchive || sourceOverride)) throw new Error('此构建目标不支持 --source-archive，或同时指定了 --source-dir')
  if (sourceArchive && repositoryOverride && !sourceOverride) throw new Error('此构建目标使用固定源码包，开发时可用 --source-archive 或 --source-dir 指定本地源')
  const useArchive = sourceArchive && !sourceOverride
  if (backends.includes('vulkan') && (!process.env.VULKAN_SDK || !commandAvailable('glslc'))) {
    throw new Error('构建 Vulkan 后端需要 Vulkan SDK（含 glslc）。Windows 上运行 winget install --id KhronosGroup.VulkanSDK，装好后重新打开终端再构建。')
  }
  if (backends.includes('cuda') && !commandAvailable('nvcc')) throw new Error('构建 CUDA 后端需要 CUDA Toolkit（nvcc）')
  const targetDir = path.join(projectRoot, 'resources', 'local-model', 'runtime', target)
  const binaryName = platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const binaryPath = path.join(targetDir, binaryName)
  const markerPath = path.join(targetDir, 'runtime-manifest.json')

  const cacheRoot = path.join(projectRoot, '.cache', 'local-model-build', target)
  const sourceDir = sourceOverride ? path.resolve(sourceOverride) : path.join(cacheRoot, useArchive ? 'archive-source' : 'source')
  const buildDir = path.join(cacheRoot, 'build')
  if (!commandAvailable('cmake')) {
    throw new Error('缺少 CMake，无法构建本地模型运行时。请先安装 CMake 3.14 或更高版本。')
  }
  if (useArchive && !commandAvailable(TAR)) throw new Error('缺少 tar，无法提取推理引擎源码包。')
  if (!useArchive && !commandAvailable('git')) throw new Error('缺少 Git，无法验证 llama.cpp 源码。')
  fs.mkdirSync(cacheRoot, { recursive: true })
  if (sourceOverride) {
    if (!fs.existsSync(path.join(sourceDir, 'CMakeLists.txt'))) {
      throw new Error(`本地模型运行时源码目录无效：${sourceDir}`)
    }
  } else if (useArchive) {
    await prepareSourceArchive({ sourceDir, cacheRoot, sourceArchive, localArchive: localArchive && path.resolve(localArchive) })
  } else {
    prepareGitSource({ sourceDir, repository: repositoryOverride || pinnedRepository, commit })
  }
  if (!useArchive) {
    const head = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: sourceDir, encoding: 'utf8' })
    if (head.status !== 0 || head.stdout.trim() !== commit) throw new Error('推理源码与固定 commit 不一致')
    const changes = spawnSync('git', ['status', '--porcelain'], { cwd: sourceDir, encoding: 'utf8' })
    if (changes.status !== 0 || changes.stdout.trim()) throw new Error('推理源码包含未提交修改，无法构建固定版本')
  }
  fs.rmSync(buildDir, { recursive: true, force: true })
  const configureArgs = buildConfigureArgs({ sourceDir, buildDir, platform, arch, backends, cpuVariants })
  if (useArchive) configureArgs.push(`-DLLAMA_BUILD_COMMIT=${commit.slice(0, 7)}`, '-DLLAMA_BUILD_NUMBER=0')
  run('cmake', configureArgs)
  if (platform === 'win32') {
    // A GCC (MinGW/MSYS2) llama-server prints its output on Windows and then may never exit.
    const generator = fs.readFileSync(path.join(buildDir, 'CMakeCache.txt'), 'utf8').match(/^CMAKE_GENERATOR:INTERNAL=(.*)$/m)?.[1]
    if (!generator?.startsWith('Visual Studio')) throw new Error(`Windows 推理引擎必须用 Visual Studio（MSVC）构建，当前 CMake 生成器为 ${generator}。请安装 Visual Studio Build Tools，并使用 Windows 版 CMake，不要用 MSYS2/MinGW 的 CMake 或 GCC`)
  }
  run('cmake', [
    '--build', buildDir,
    '--config', 'Release',
    '--target', 'llama-server', ...(quantizer ? ['llama-quantize'] : []),
    '--parallel', String(calculateBuildParallelism()),
  ])

  const candidates = [
    path.join(buildDir, 'bin'),
    path.join(buildDir, 'bin', 'Release'),
  ]
  const runtimeBinDir = candidates.find((candidate) => fs.existsSync(path.join(candidate, binaryName)))
  if (!runtimeBinDir) throw new Error(`构建完成但未找到 ${binaryName}`)
  fs.rmSync(targetDir, { recursive: true, force: true })
  copyRuntimeFiles(runtimeBinDir, targetDir)
  repairDarwinRuntimeRpaths(targetDir, runtimeBinDir)
  if (quantizer) fs.copyFileSync(path.join(sourceDir, 'docs', 'dspark-q8-backbone-tensor-types.txt'), path.join(targetDir, 'dspark-q8-backbone-tensor-types.txt'))
  if (platform === 'win32') copyWindowsRuntimeDlls(targetDir, findWindowsRedistDir({ arch }))
  if (platform !== 'win32') fs.chmodSync(binaryPath, 0o755)
  const files = fs.readdirSync(targetDir).filter((name) => name !== 'runtime-manifest.json').sort()
  fs.writeFileSync(markerPath, JSON.stringify({
    repository: pinnedRepository,
    commit,
    buildFlavor: RUNTIME_BUILD_FLAVOR,
    platform,
    arch,
    dynamicBackends: true,
    backends,
    cpuVariants,
    files: files.map(name => { const bytes=fs.readFileSync(path.join(targetDir,name)); return {name,size:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')} }),
  }, null, 2))
  console.log(`[local-model-runtime] 已构建 ${target}: ${binaryPath}`)
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main()
}
