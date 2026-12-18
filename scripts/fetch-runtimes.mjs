// Fetches pinned uv and the prebuilt local chat runtime. The web launcher can continue
// after a chat runtime download failure, while an explicit runtime fetch is strict.
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

if (process.env.SPARKACEHARNESS_SKIP_RUNTIME_FETCH === '1') {
  console.log('已跳过运行时拉取（SPARKACEHARNESS_SKIP_RUNTIME_FETCH=1）')
  process.exit(0)
}

const scriptsDir = path.dirname(fileURLToPath(import.meta.url))
const launcherOption = '--allow-missing-chat-runtime'
const allowMissingChatRuntime = process.argv.includes(launcherOption)
const args = process.argv.slice(2).filter(arg => arg !== launcherOption)

function runScript(filename, forwardArgs, allowFailure = false) {
  const result = spawnSync(process.execPath, [path.join(scriptsDir, filename), ...forwardArgs], {
    stdio: 'inherit',
    env: process.env,
    shell: false,
  })
  if (result.status === 0) return
  if (allowFailure) {
    if (result.error) console.warn(result.error.message)
    console.warn('本地聊天运行时不可用，继续启动应用。 Local chat runtime unavailable. Starting the app.')
    return
  }
  if (result.error) throw result.error
  process.exit(result.status ?? 1)
}

const uvArgs = []
for (const flag of ['--platform', '--arch']) {
  const index = args.indexOf(flag)
  if (index >= 0 && args[index + 1]) uvArgs.push(flag, args[index + 1])
}
if (args.includes('--force')) uvArgs.push('--force')

runScript('fetch-uv.mjs', uvArgs)
runScript('fetch-local-model.mjs', args, allowMissingChatRuntime)
