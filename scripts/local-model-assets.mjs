import fs from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
export async function localModelAssets({ root, platform, arch, directory = path.join(root, 'resources/local-model/runtime', `${platform}-${arch}`) }) {
  const pin = JSON.parse(await fs.readFile(path.join(root, 'resources/local-model/runtime.json')))
  const manifest = JSON.parse(await fs.readFile(path.join(directory, 'runtime-manifest.json')))
  const target = pin.targets[platform + '-' + arch]
  if (manifest.repository !== (target?.repository || pin.repository) || manifest.commit !== (target?.commit || pin.commit) || manifest.platform !== platform || manifest.arch !== arch) throw new Error('本地模型运行时版本或构建目标不符')
  verifyRuntimeBackends(pin, manifest, `${platform}-${arch}`)
  for (const item of manifest.files) {
    if (path.basename(item.name) !== item.name) throw new Error('本地模型运行时路径无效')
    const filename = path.join(directory, item.name), realDirectory = await fs.realpath(directory)
    if (!(await fs.realpath(filename)).startsWith(realDirectory + path.sep)) throw new Error('本地模型运行时链接越出构建目录：' + item.name)
    if ((await fs.lstat(filename)).isSymbolicLink() && path.isAbsolute(await fs.readlink(filename))) throw new Error('本地模型运行时必须使用相对链接：' + item.name)
    const bytes = await fs.readFile(filename)
    if (bytes.length !== item.size || createHash('sha256').update(bytes).digest('hex') !== item.sha256) throw new Error('本地模型运行时校验失败：' + item.name)
  }
  return directory
}
export async function recordSignedModelAssets(directory) {
  const filename = path.join(directory, 'runtime-manifest.json'), manifest = JSON.parse(await fs.readFile(filename))
  for (const item of manifest.files) { const bytes = await fs.readFile(path.join(directory, item.name)); item.size = bytes.length; item.sha256 = createHash('sha256').update(bytes).digest('hex') }
  await fs.writeFile(filename, JSON.stringify(manifest, null, 2) + '\n')
}

// A package carries exactly the backends pinned for its target, with their libraries present, so a
// CPU-only build cannot ship where GPUs are expected.
export function verifyRuntimeBackends(pin, manifest, target) {
  const pinned = pin.targets[target]
  if (!pinned) throw new Error(`本地模型运行时未固定 ${target} 的推理后端`)
  if (JSON.stringify(manifest.backends) !== JSON.stringify(pinned.backends)) throw new Error(`本地模型运行时后端为 ${manifest.backends.join('+')}，${target} 要求 ${pinned.backends.join('+')}，请按 resources/local-model/runtime.json 重新构建`)
  const names = manifest.files.map(item => item.name)
  for (const backend of pinned.backends.filter(backend => backend !== 'cpu')) {
    if (!names.some(name => name.includes(`ggml-${backend}`))) throw new Error(`本地模型运行时缺少 ${backend} 后端库`)
  }
  if (pinned.quantizer && !['llama-quantize.exe', 'dspark-q8-backbone-tensor-types.txt'].every(name => names.includes(name))) throw new Error('本地模型运行时缺少 DSpark 量化工具或配置')
  // GCC-built Windows runtimes carry these; such a llama-server may hang on exit.
  const gcc = names.filter(name => /^(libstdc\+\+-6|libgcc_s_seh-1|libwinpthread-1)\.dll$/i.test(name))
  if (target.startsWith('win32-') && gcc.length) throw new Error(`Windows 推理引擎是 MinGW/GCC 构建的（含 ${gcc.join('、')}），必须用 Visual Studio 重新构建`)
  if (pinned.cpuVariants && names.filter(name => /ggml-cpu-.+\.(dll|so)$/.test(name)).length < 2) throw new Error('本地模型运行时缺少按 CPU 指令集区分的 CPU 后端')
}
