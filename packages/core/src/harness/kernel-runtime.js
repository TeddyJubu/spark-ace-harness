import fs from 'node:fs/promises'
import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { childEnvironment } from './process.js'

// The kernel CLI this package depends on (pinned to KERNEL_VERSION and patched for compact RPC events).
// The unbundled dist/cli.js runs the same code without the 1.2 MB minified bundle chunk.
export function bundledKernel() {
  return fileURLToPath(new URL('./cli.js', import.meta.resolve('@earendil-works/pi-coding-agent')))
}

/**
 * Runs one of the kernel's shell commands (such as `mcp list --json`) against the configuration in
 * `agentDirectory`. Resolves with { code, stdout, stderr }; a non-zero exit is the caller's to read,
 * because some commands report problems through it.
 */
export function runKernelCommand(args, { agentDirectory, timeoutMs, signal }) {
  return new Promise((resolve, reject) => {
    execFile(process.execPath, [bundledKernel(), ...args], { env: childEnvironment({ PI_CODING_AGENT_DIR: agentDirectory, PI_OFFLINE: '1', PI_SKIP_VERSION_CHECK: '1', PI_TELEMETRY: '0' }), timeout: timeoutMs, signal, maxBuffer: 16 * 1024 * 1024, windowsHide: true },
      (error, stdout, stderr) => {
        if (error && typeof error.code !== 'number') reject(error.killed ? new Error(`内核命令超时：${args.join(' ')}`) : error)
        else resolve({ code: error ? error.code : 0, stdout, stderr })
      })
  })
}

export async function validateKernelSession(filename) {
  let handle
  try {
    handle = await fs.open(filename, 'r')
    if (!(await handle.stat()).isFile()) throw new Error('Invalid session')
    const buffer = Buffer.alloc(65536)
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0)
    const header = JSON.parse(buffer.subarray(0, bytesRead).toString('utf8').split('\n')[0])
    if (header.type !== 'session' || typeof header.id !== 'string' || !header.id) throw new Error('Invalid session')
    return { id: header.id, filename: await fs.realpath(filename) }
  } catch (error) {
    if (error.code === 'ENOENT') throw new Error('SparkACEHarness 会话文件丢失，无法续接这段对话，请新建对话')
    throw new Error('SparkACEHarness 会话文件无法读取，请新建对话')
  } finally { await handle?.close() }
}

// Validate the loaded session inside the kernel without exporting its messages or images.
export async function validateKernelState(state, expectedSession = null) {
  if (state?.compactRpc?.version !== 1 || state.compactRpc.compactEvents !== true || typeof state.hasAssistant !== 'boolean' || !Number.isSafeInteger(state.messageCount) || state.messageCount < 0)
    throw new Error('智能体内核不支持 SparkACEHarness 的事件协议，请重新安装依赖（pnpm install 会应用 patches/ 下的补丁）')
  if (!expectedSession) return
  let restoredFile
  try { if (typeof state.sessionFile === 'string') restoredFile = await fs.realpath(state.sessionFile) } catch { /* Missing or replaced session. */ }
  if (state.sessionId !== expectedSession.id || restoredFile !== expectedSession.filename || state.messageCount < 1)
    throw new Error('SparkACEHarness 未恢复会话上下文，请新建对话')
}
