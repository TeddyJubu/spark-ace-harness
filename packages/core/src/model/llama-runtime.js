import fs from 'node:fs/promises'
import path from 'node:path'
import net from 'node:net'
import { spawn, execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { randomBytes, createHash } from 'node:crypto'
import { setTimeout as delay } from 'node:timers/promises'
import { childEnvironment } from '../harness/process.js'
import os from 'node:os'
import { inferenceArguments, llamaArguments, promptCacheMiB } from './local-model.js'
const execute = promisify(execFile)
const DEVICE_LIST_TIMEOUT_MS = 20000

export class LlamaRuntime {
  constructor({ directory, root, pin, spawnImpl = spawn, fetchImpl = fetch, onChange = () => {} }) {
    Object.assign(this, { directory, root, pin, spawnImpl, fetchImpl, onChange })
    this.current = null
  }
  #missingManifestError(manifestPath, cause) {
    if (cause?.code !== 'ENOENT') return cause
    const target = `${process.platform}-${process.arch}`
    const published = Object.keys(this.pin?.targets || {}).join(', ')
    if (!this.pin?.targets?.[target]) {
      return new Error(`当前平台（${target}）暂无预编译本地推理运行时（已发布平台：${published || 'macOS ARM64 / Windows x64'}）。请改用已发布平台、按 docs/RELEASING.md 本地构建，或在「设置 → 模型」接入 OpenAI 兼容服务`)
    }
    return new Error(`缺少本地推理运行时清单（${manifestPath}），请先运行 pnpm runtime:fetch 或重新安装 SparkACEHarness`)
  }
  async revision() {
    const manifestPath = path.join(this.directory, 'runtime-manifest.json')
    try {
      const stat = await fs.stat(manifestPath, { bigint: true })
      return `${stat.ino}:${stat.mtimeNs}:${stat.size}`
    } catch (error) {
      throw this.#missingManifestError(manifestPath, error)
    }
  }
  async executable() {
    const manifestPath = path.join(this.directory, 'runtime-manifest.json')
    let raw
    try {
      raw = await fs.readFile(manifestPath, 'utf8')
    } catch (error) {
      throw this.#missingManifestError(manifestPath, error)
    }
    const manifest = JSON.parse(raw)
    const pinned = this.pin.targets[`${process.platform}-${process.arch}`]
    const current = manifest.commit === (pinned?.commit || this.pin.commit) && manifest.repository === (pinned?.repository || this.pin.repository)
    const legacy = (manifest.commit === this.pin.commit && manifest.repository === this.pin.repository) ||
      (pinned?.legacyCommit && manifest.commit === pinned.legacyCommit && manifest.repository === pinned.repository)
    if ((!current && !legacy) || manifest.platform !== process.platform || manifest.arch !== process.arch) throw new Error('本地推理运行时与固定版本或当前平台不匹配')
    if (!pinned || JSON.stringify(manifest.backends) !== JSON.stringify(pinned.backends)) throw new Error(`本地推理运行时的加速后端（${manifest.backends?.join('+')}）与固定配置不符，请重新安装 SparkACEHarness`)
    for (const item of manifest.files) {
      if (path.basename(item.name) !== item.name) throw new Error('推理运行时清单路径无效')
      const bytes = await fs.readFile(path.join(this.directory, item.name))
      if (bytes.length !== item.size || createHash('sha256').update(bytes).digest('hex') !== item.sha256) throw new Error('推理运行时完整性校验失败：' + item.name)
    }
    this.quantizer = current && pinned.quantizer && ['llama-quantize.exe', 'dspark-q8-backbone-tensor-types.txt'].every(name => manifest.files.some(file => file.name === name))
    const name = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
    if (!manifest.files.some(file => file.name === name)) throw new Error('推理运行时清单缺少 llama-server')
    return path.join(this.directory, name)
  }

  async quantizeDraft(source, destination, signal) {
    await this.executable()
    if (!this.quantizer) throw new Error('当前运行时无法准备加速组件')
    await execute(path.join(this.directory, 'llama-quantize.exe'), ['--tensor-type-file',
      path.join(this.directory, 'dspark-q8-backbone-tensor-types.txt'), source, destination, 'Q8_0', '8'], {
      cwd: this.directory, env: childEnvironment(), signal, maxBuffer: 1024 * 1024, windowsHide: true,
    })
  }
  // Listing devices only loads the backends, which takes seconds. A llama-server that does not answer is
  // held by something else (security software awaiting a decision, a missing-DLL system dialog), and the
  // local model page would otherwise wait on it forever.
  async devices({ timeoutMs = DEVICE_LIST_TIMEOUT_MS } = {}) {
    try {
      const { stdout, stderr } = await execute(await this.executable(), ['--list-devices'], { env: childEnvironment(), maxBuffer: 1024 * 1024, timeout: timeoutMs, windowsHide: true })
      return (stdout + stderr).trim()
    } catch (error) {
      if (error.killed) throw new Error(`本机推理程序 ${timeoutMs / 1000} 秒内没有响应，可能被安全软件拦截。请在安全软件中允许 SparkACEHarness 的 llama-server.exe 后重试`)
      throw new Error(`本机推理程序无法运行：${(error.stderr || error.message).trim().slice(0, 300)}`)
    }
  }
  // `extra` adds flags for a special-purpose server, such as the redaction locator's LoRA and embeddings.
  // `cacheRamMiB` defaults to a size that fits beside the model on this machine; 0 turns the prompt cache off.
  async start({ model, filename, settings, signal, cacheRamMiB = promptCacheMiB(os.totalmem()), extra = [], layout = 'default', draft = null, diagnose = false }) {
    if (this.current) throw new Error('请先停止当前本地模型')
    signal?.throwIfAborted()
    const executable = await this.executable()
    const listener = net.createServer()
    await new Promise((resolve, reject) => { listener.once('error', reject); listener.listen(0, '127.0.0.1', resolve) })
    const port = listener.address().port
    await new Promise(resolve => listener.close(resolve))
    await fs.mkdir(this.root, { recursive: true, mode: 0o700 })
    const token = randomBytes(32).toString('hex')
    const env = childEnvironment({ LLAMA_API_KEY: token, ...(draft && { LLAMA_DSPARK_DEVICE: '1', LLAMA_DSPARK_DENSE_Q: '1' }) })
    const args = llamaArguments({ model, filename, settings, port, cacheRamMiB,
      extra: [...(diagnose ? ['--log-verbosity', '4'] : []), ...inferenceArguments(layout, draft, settings.device), ...extra] })
    const child = this.spawnImpl(executable, args, { cwd: this.directory, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    const runtime = { modelId: model.id, baseURL: `http://127.0.0.1:${port}/v1`, token, child, status: 'loading', settings, logs: '', exited: false, layout, draft: Boolean(draft) }
    this.current = runtime
    runtime.completion = new Promise(resolve => {
      child.once('error', error => { runtime.error = error; resolve() })
      child.once('close', code => {
        runtime.exited = true; runtime.status = 'stopped'; runtime.exitCode = code
        // A llama-server that ended on its own (a crash, out of memory) leaves only "fetch failed" upstream:
        // its exit code and last output say why (20261201).
        if (!runtime.stopping) console.error(`[local-model] ${model.id} 退出（${code}）\n${runtime.logs}`)
        this.onChange(); resolve()
      })
    })
    const packedOn = new Set(), attentionOn = new Set(), kvDevices = new Set()
    let packed = false, declined = false, draftOnDevice = false
    for (const stream of [child.stdout, child.stderr]) {
      let pending = ''
      stream.setEncoding('utf8')
      stream.on('data', text => {
        runtime.logs = (runtime.logs + text).slice(-16000)
        const lines = (pending + text).split('\n')
        pending = lines.pop().slice(-16000)
        for (const line of lines) {
          if (runtime.status === 'loading') {
            packed ||= line.includes('token32 V8 enabled')
            declined ||= line.includes('token32 unavailable')
            draftOnDevice ||= line.includes(`DSpark Markov, categorical sampling and feature concatenation on ${settings.device}`)
            const buffer = line.match(/\b(CPU|Vulkan\d+) KV buffer size =/)
            if (buffer) kvDevices.add(buffer[1])
            const dispatch = line.match(/\b(Vulkan\d+): dispatched (VPLANE_PACK_V8|flash_attn_vplane_q8)\b/)
            if (dispatch?.[2] === 'VPLANE_PACK_V8') packedOn.add(dispatch[1])
            if (dispatch?.[2] === 'flash_attn_vplane_q8') attentionOn.add(dispatch[1])
          }
          if (diagnose && /using device |offloaded .*layers|KV buffer size|KV self size|token32 |dispatched VPLANE|dispatched flash_attn_vplane|DSpark |draft-dspark|draft acceptance =|prompt eval time =|\s+eval time =/.test(line)) console.info('[local-model]', line.trim())
        }
      })
    }
    this.onChange()
    try {
      if (child.pid) await fs.writeFile(path.join(this.root, 'server.pid'), JSON.stringify({ pid: child.pid, executable }), { mode: 0o600 })
      // Bound an unresponsive optimized startup without timing out inference or the default backend.
      if (layout !== 'default') {
        const deadline = AbortSignal.timeout(180_000)
        signal = signal ? AbortSignal.any([signal, deadline]) : deadline
      }
      while (true) {
        signal?.throwIfAborted()
        if (runtime.exited || runtime.error) throw new Error('本地模型启动失败：' + (runtime.error?.message || runtime.logs))
        let response
        try { response = await this.fetchImpl(`http://127.0.0.1:${port}/health`, { signal }) }
        catch (error) { if (error.cause?.code !== 'ECONNREFUSED') throw error }
        if (response?.ok) { await response.body?.cancel(); break }
        if (response && response.status !== 503) throw new Error('本地模型健康检查失败：HTTP ' + response.status)
        await response?.body?.cancel()
        await delay(200, undefined, { signal })
      }
      // The window and slot count are checked against what the server loaded. The output cap (--n-predict)
      // is enforced server-wide but not reported: /props shows the per-request default (-1) instead.
      const response = await this.fetchImpl(`http://127.0.0.1:${port}/props`, { signal, headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error('无法核验本地模型窗口配置：HTTP ' + response.status)
      const props = await response.json()
      if (props.default_generation_settings?.n_ctx !== settings.contextWindow || props.total_slots !== 1) throw new Error(`llama-server 实际上下文窗口与设置不一致：${props.default_generation_settings?.n_ctx} / ${settings.contextWindow}`)
      runtime.device = [...kvDevices].join(',') || (settings.gpuLayers === 0 ? 'CPU' : settings.device)
      if (layout === 'token32' && !packed) {
        // llama-context can decline packed KV while successfully warming ordinary Q8.
        if (!declined) throw new Error('V8 初始化状态未确认')
        runtime.layout = 'q8'
        runtime.kvFallback = '模型形状、缓存配置或层放置不支持 V8'
      } else if (layout === 'token32' && !settings.device.split(',').some(id => packedOn.has(id) && attentionOn.has(id))) {
        throw new Error('所选设备未完成 V8 打包和注意力预热')
      }
      if (draft && (!draftOnDevice || runtime.layout !== 'token32')) throw new Error('DSpark D3 未在所选设备和 token32 V8 上完成初始化')
      runtime.status = 'ready'; this.onChange()
      return runtime
    } catch (error) { await this.stop(); throw error }
  }
  async stop() {
    const current = this.current
    if (!current) return
    current.stopping = true
    if (!current.exited) {
      current.child.kill('SIGTERM')
      const timer = setTimeout(() => current.child.kill('SIGKILL'), 3000)
      timer.unref()
      try { await current.completion } finally { clearTimeout(timer) }
    }
    if (this.current === current) this.current = null
    await fs.rm(path.join(this.root, 'server.pid'), { force: true })
    this.onChange()
  }
  // A previous app process that crashed or was force-quit leaves its llama-server running. Its pid file names it;
  // it is stopped only when that pid is still our llama-server executable, never another process that reused the pid.
  async reclaim() {
    const file = path.join(this.root, 'server.pid')
    const text = await fs.readFile(file, 'utf8').catch(error => { if (error.code === 'ENOENT') return null; throw error })
    if (text === null) return
    const { pid, executable } = JSON.parse(text)
    if (await this.runningExecutable(pid) === path.basename(executable).toLowerCase()) {
      process.kill(pid, 'SIGKILL')
      for (let attempt = 0; attempt < 50 && await this.runningExecutable(pid); attempt++) await delay(100)
    }
    await fs.rm(file, { force: true })
  }
  async runningExecutable(pid) {
    if (process.platform === 'win32') {
      const { stdout } = await execute('tasklist', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH'], { windowsHide: true })
      const name = stdout.trim().match(/^"([^"]+)"/)?.[1]
      return name ? name.toLowerCase() : null
    }
    try { return path.basename((await execute('ps', ['-o', 'comm=', '-p', String(pid)])).stdout.trim()).toLowerCase() || null }
    catch (error) { if (error.code === 1) return null; throw error }
  }
  snapshot() {
    const current = this.current
    if (!current) return { status: 'stopped' }
    const { modelId, status, settings, exitCode, layout, draft, device, driver, preferredLayout, kvFallback } = current
    return { modelId, status, settings, exitCode, layout, draft, device, driver, preferredLayout, kvFallback }
  }
}
