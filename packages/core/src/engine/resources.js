import fs from 'node:fs/promises'
import path from 'node:path'

/**
 * The read-only files SparkACEHarness runs with, under the repository's `resources/`.
 *   skills/                         structured edge skills (SKILL.md + operations.json + scripts)
 *   python/                         skill runtime (execute.py) and the hash-pinned requirements.lock
 *   local-model/catalog.json        downloadable models, pinned by revision and sha256
 *   local-model/runtime.json        the pinned llama.cpp commit and backends per platform
 *   local-model/runtime/<os>-<arch> llama-server built by scripts/build-local-model.mjs
 *   bin/<os>-<arch>/uv[.exe]        the pinned uv placed by scripts/fetch-uv.mjs (`pnpm runtime:fetch`)
 */
export async function resolveResources(root) {
  const resources = {
    root, skills: path.join(root, 'skills'), pythonRuntime: path.join(root, 'python'),
    catalog: JSON.parse(await fs.readFile(path.join(root, 'local-model', 'catalog.json'), 'utf8')),
    llamaPin: JSON.parse(await fs.readFile(path.join(root, 'local-model', 'runtime.json'), 'utf8')),
    llamaDirectory: path.join(root, 'local-model', 'runtime', `${process.platform}-${process.arch}`),
  }
  resources.uv = path.join(root, 'bin', `${process.platform}-${process.arch}`, process.platform === 'win32' ? 'uv.exe' : 'uv')
  if (!await fs.stat(resources.uv).then(stat => stat.isFile(), () => false)) throw new Error(`缺少固定版本的 uv：${resources.uv}。请先运行 pnpm runtime:fetch`)
  return resources
}
