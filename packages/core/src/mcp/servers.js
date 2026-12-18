import fs from 'node:fs/promises'
import path from 'node:path'
import { readJson, writeJson } from '../engine/store.js'
import { runKernelCommand } from '../harness/kernel-runtime.js'

// The kernel's own rules (docs/mcp.md of the pinned kernel): letters, digits, `_` and `-`; stdio or
// streamable HTTP; four exposure modes. SSE is not supported by the kernel and is rejected here too.
const NAME = /^[A-Za-z0-9_-]{1,64}$/
export const MCP_EXPOSURES = ['direct', 'deferred', 'codemode', 'hidden']
const STATUS_TIMEOUT_MS = 90_000
const LOGIN_TIMEOUT_MS = 330_000

const stringMap = (value, field) => {
  if (value === undefined) return undefined
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.values(value).some(item => typeof item !== 'string')) throw new Error(`${field} 必须是字符串键值`)
  return value
}

/** Checks one server entry in the shared `mcpServers` format and returns the fields the kernel reads. */
export function validateMcpServer(name, entry) {
  if (!NAME.test(name)) throw new Error('服务名只能包含字母、数字、_ 和 -，最长 64 个字符')
  if (!entry || typeof entry !== 'object') throw new Error('服务配置无效')
  const { command, args, env, cwd, url, headers, enabled, exposure, description, timeout, type } = entry
  if (type === 'sse') throw new Error('不支持 SSE 传输：请改用服务提供的 streamable HTTP 地址（常见为 /mcp）')
  if (Boolean(command) === Boolean(url)) throw new Error('请填写启动命令（本机进程）或服务地址（HTTP）其中一项')
  const common = {
    ...(enabled === false ? { enabled: false } : {}),
    exposure: exposure ?? 'direct',
    ...(description ? { description: String(description).slice(0, 300) } : {}),
    ...(timeout !== undefined ? { timeout } : {}),
  }
  if (!MCP_EXPOSURES.includes(common.exposure)) throw new Error(`exposure 必须是 ${MCP_EXPOSURES.join(' / ')}`)
  if (timeout !== undefined && (!Number.isFinite(timeout) || timeout <= 0)) throw new Error('timeout 必须是正数（秒）')
  if (command) {
    if (typeof command !== 'string' || !command.trim()) throw new Error('启动命令无效')
    if (args !== undefined && (!Array.isArray(args) || args.some(item => typeof item !== 'string'))) throw new Error('参数必须是字符串列表')
    if (cwd !== undefined && typeof cwd !== 'string') throw new Error('工作目录无效')
    return { command: command.trim(), ...(args?.length ? { args } : {}), ...(env ? { env: stringMap(env, 'env') } : {}), ...(cwd ? { cwd } : {}), ...common }
  }
  const parsed = new URL(url)
  if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('服务地址必须是 http 或 https')
  return { url, ...(headers ? { headers: stringMap(headers, 'headers') } : {}), ...(entry.oauth ? { oauth: entry.oauth } : {}), ...common }
}

/**
 * The MCP servers every run connects to: one `mcp.json` (`{ mcpServers }`, the format Claude Code,
 * Cursor and the kernel share) in `directory`, next to the kernel's OAuth credentials and server log.
 * Connections, tools, OAuth and permissions are the kernel's built-in MCP support; this class only
 * keeps the file, asks the kernel for status, and hands each run its copy.
 */
export class McpServers {
  constructor({ directory }) {
    this.directory = directory
    this.file = path.join(directory, 'mcp.json')
    this.authFile = path.join(directory, 'mcp-auth.json')
  }
  async #read() {
    const value = await readJson(this.file, { mcpServers: {} })
    if (!value || typeof value.mcpServers !== 'object' || Array.isArray(value.mcpServers)) throw new Error(`${this.file} 缺少 mcpServers 对象`)
    return value
  }
  async #write(value) {
    await fs.mkdir(this.directory, { recursive: true, mode: 0o700 })
    await writeJson(this.file, value)
  }
  /** Configured servers in file order: [{ name, ...entry }]. */
  async list() {
    return Object.entries((await this.#read()).mcpServers).map(([name, entry]) => ({ name, ...entry }))
  }
  /** Adds or replaces `name`. `previous` renames an existing entry in place. */
  async save(name, entry, previous = name) {
    const value = await this.#read(), checked = validateMcpServer(name, entry)
    if (previous !== name && Object.hasOwn(value.mcpServers, name)) throw new Error(`已有名为 ${name} 的服务`)
    value.mcpServers = Object.fromEntries(Object.hasOwn(value.mcpServers, previous)
      ? Object.entries(value.mcpServers).map(([key, item]) => key === previous ? [name, checked] : [key, item])
      : [...Object.entries(value.mcpServers), [name, checked]])
    await this.#write(value)
    return this.list()
  }
  async remove(name) {
    const value = await this.#read()
    if (!Object.hasOwn(value.mcpServers, name)) throw new Error('没有这个 MCP 服务：' + name)
    delete value.mcpServers[name]
    await this.#write(value)
    return this.list()
  }
  async setEnabled(name, enabled) {
    const value = await this.#read(), entry = value.mcpServers[name]
    if (!entry) throw new Error('没有这个 MCP 服务：' + name)
    if (enabled) delete entry.enabled
    else entry.enabled = false
    await this.#write(value)
    return this.list()
  }
  /**
   * Connects to every enabled server through the kernel and reports
   * [{ name, enabled, exposure, transport, state, tools, resources, error }].
   */
  async status({ signal } = {}) {
    if (!(await this.list()).length) return []
    const { code, stdout, stderr } = await runKernelCommand(['mcp', 'list', '--json'], { agentDirectory: this.directory, timeoutMs: STATUS_TIMEOUT_MS, signal })
    let report
    try { report = JSON.parse(stdout) } catch { throw new Error(`读取 MCP 状态失败（退出码 ${code}）：${stderr.trim().slice(-800)}`) }
    return report.servers.map(({ name, enabled, exposure, transport, state, tools, resources, error }) => ({ name, enabled, exposure, transport, state, tools, resources: Boolean(resources), ...(error ? { error } : {}) }))
  }
  /** OAuth sign-in through the kernel: opens the authorization page in the browser and waits for it. */
  async login(name) {
    const { code, stderr, stdout } = await runKernelCommand(['mcp', 'login', name], { agentDirectory: this.directory, timeoutMs: LOGIN_TIMEOUT_MS })
    if (code !== 0) throw new Error(`${name} 登录失败：${(stderr || stdout).trim().slice(-800)}`)
  }
  async logout(name) {
    const { code, stderr, stdout } = await runKernelCommand(['mcp', 'logout', name], { agentDirectory: this.directory, timeoutMs: 30_000 })
    if (code !== 0) throw new Error(`${name} 退出登录失败：${(stderr || stdout).trim().slice(-800)}`)
  }
  /**
   * What one run needs: null when no server is enabled (the run then starts without MCP at all),
   * otherwise the config file to copy, the OAuth credentials to share with it, and the exposures in use.
   */
  async forRun() {
    const enabled = (await this.list()).filter(server => server.enabled !== false)
    if (!enabled.length) return null
    // The kernel creates the credentials file on first use; it must exist so runs can share it.
    await fs.writeFile(this.authFile, '{}', { flag: 'wx', mode: 0o600 }).catch(error => { if (error.code !== 'EEXIST') throw error })
    // Exposures in use decide which of the kernel's indirect MCP tools (codemode, tool_search) a run may declare.
    const exposures = [...new Set(enabled.flatMap(server => [server.exposure ?? 'codemode', ...Object.values(server.toolExposure ?? {})]))]
    return { config: this.file, auth: this.authFile, exposures }
  }
}
