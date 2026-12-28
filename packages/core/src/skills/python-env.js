import fs from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import readline from 'node:readline'
export const PYTHON_VERSION = '3.13'

/**
 * The private Python environment the structured skills run in, managed by uv
 * (https://docs.astral.sh/uv/): a uv-managed CPython and the hash-pinned requirements.lock.
 * Prepared once; subsequent launches check the lock digest and interpreter.
 */
export class PythonEnvironment {
  constructor({
    root, requirements, uv, signal, uvEnv = {}, uvStorageRoot = root, prepareTimeoutMs,
    fallbackIndex = 'https://mirrors.aliyun.com/pypi/simple/',
  }) {
    Object.assign(this, { root, requirements, uv, signal, uvEnv, uvStorageRoot, prepareTimeoutMs, fallbackIndex })
    this.directory = path.join(root, 'python')
    this.pending = null
    this.listeners = new Set()
  }
  get pythonExecutable() {
    return process.platform === 'win32' ? path.join(this.directory, 'Scripts', 'python.exe') : path.join(this.directory, 'bin', 'python')
  }
  environment() {
    const bin = path.dirname(this.pythonExecutable)
    return { VIRTUAL_ENV: this.directory, PATH: [bin, process.env.PATH || process.env.Path || ''].join(path.delimiter), PYTHONUTF8: '1' }
  }
  async ready() {
    const lock = await fs.readFile(this.requirements)
    const digest = createHash('sha256').update(lock).digest('hex')
    const marker = path.join(this.directory, '.sparkaceharness-lock.json')
    try {
      if (JSON.parse(await fs.readFile(marker, 'utf8')).sha256 === digest
        && (await fs.stat(this.pythonExecutable)).isFile()) return true
    } catch (error) {
      if (error.code !== 'ENOENT') throw error
    }
    return digest
  }
  /**
   * Creates or updates the environment; concurrent callers share one preparation. `onProgress(text)`
   * receives the current step and uv's output. onPhase receives only python_runtime or python_dependencies.
   */
  prepare({ onProgress = () => {}, onPhase = () => {} } = {}) {
    const listener = { onProgress, onPhase }
    this.listeners.add(listener)
    this.pending ??= this.#prepare({
      onProgress: text => { for (const entry of this.listeners) entry.onProgress(text) },
      onPhase: phase => { for (const entry of this.listeners) entry.onPhase(phase) },
    }).finally(() => { this.pending = null })
    return this.pending.finally(() => this.listeners.delete(listener))
  }
  async #prepare({ onProgress, onPhase }) {
    const timeout = this.prepareTimeoutMs === undefined ? undefined : AbortSignal.timeout(this.prepareTimeoutMs)
    const signal = timeout && this.signal ? AbortSignal.any([timeout, this.signal]) : timeout ?? this.signal
    signal?.throwIfAborted()
    const digest = await this.ready()
    signal?.throwIfAborted()
    if (digest === true) return this
    await fs.mkdir(this.root, { recursive: true })
    if (this.uvStorageRoot !== this.root) await fs.mkdir(this.uvStorageRoot, { recursive: true })
    const configuredPythonMirror = this.uvEnv.UV_PYTHON_INSTALL_MIRROR || process.env.UV_PYTHON_INSTALL_MIRROR
    const pythonMirror = configuredPythonMirror && !/pypi(?:\.[^/]+)?\/simple\/?$/i.test(configuredPythonMirror)
      ? configuredPythonMirror
      : undefined
    const env = {
      ...process.env, ...this.uvEnv, UV_PYTHON_PREFERENCE: 'only-managed',
      UV_PYTHON_INSTALL_DIR: path.join(this.uvStorageRoot, 'uv-python'),
      UV_CACHE_DIR: path.join(this.uvStorageRoot, 'uv-cache'),
    }
    if (pythonMirror) env.UV_PYTHON_INSTALL_MIRROR = pythonMirror
    else delete env.UV_PYTHON_INSTALL_MIRROR
    const options = {
      env,
      windowsHide: true,
      signal,
    }
    const uv = (step, args) => new Promise((resolve, reject) => {
      signal?.throwIfAborted()
      onProgress(step)
      const child = spawn(this.uv, args, { ...options, stdio: ['ignore', 'pipe', 'pipe'] })
      const output = []
      for (const stream of [child.stdout, child.stderr]) readline.createInterface({ input: stream }).on('line', line => {
        const text = line.trim()
        if (!text) return
        output.push(text); if (output.length > 40) output.shift()
        onProgress(`${step} · ${text}`)
      })
      let spawnError
      child.once('error', error => { spawnError = error })
      child.once('close', code => {
        if (signal?.aborted) return reject(signal.reason)
        if (spawnError) return reject(spawnError)
        if (code === 0) return resolve()
        reject(new Error(`准备技能 Python 环境失败（uv ${args[0]} ${args[1]}，退出码 ${code}）：${output.join('\n').slice(-1500)}`))
      })
    })
    onPhase('python_runtime')
    await uv('安装 Python 运行时', ['venv', this.directory, '--python', PYTHON_VERSION, '--allow-existing', '--no-project'])
    const sync = ['pip', 'sync', '--python', this.pythonExecutable, '--require-hashes', this.requirements]
    onPhase('python_dependencies')
    try {
      await uv('安装技能依赖（首次需要几分钟）', sync)
    } catch (error) {
      signal?.throwIfAborted()
      // Retry only public PyPI transport failures, with the same locked versions and hashes.
      const publicIndexFailed = /https:\/\/(pypi\.org|files\.pythonhosted\.org)\//.test(error.message) && /timed out|connection reset/i.test(error.message)
      if (process.platform !== 'win32' || !publicIndexFailed || process.env.UV_DEFAULT_INDEX || process.env.UV_INDEX_URL || process.env.UV_INDEX) throw error
      await uv('通过 PyPI 镜像重试安装技能依赖', [...sync, '--default-index', this.fallbackIndex])
    }
    signal?.throwIfAborted()
    await fs.writeFile(path.join(this.directory, '.sparkaceharness-lock.json'), JSON.stringify({ sha256: digest }))
    return this
  }
}
