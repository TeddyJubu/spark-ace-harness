import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import { inferenceLayouts, localModelSettings } from './local-model.js'
import { verifyModelFile, downloadModelFile, findReusableModelFile, importModelFile } from './model-files.js'
import { LocalModelGateway } from './local-gateway.js'
import { createMemoryPressureGuard } from './memory-pressure.js'

// Lines such as "  MTL0: Apple M4 Pro (38338 MiB, 38338 MiB free)" or "  CUDA0: NVIDIA ... (8191 MiB, 7300 MiB free)".
export function parseDevices(text) {
  const caps = new Map()
  for (const match of text.matchAll(/spark-kv (\w+) vendor=([\da-f]+) pci=([\da-f]+) driver=(\d+) q8=([01]) v8=([01]) (dspark|auto_v8)=([01])/gi)) {
    const [, id, vendor, pci, driver, q8, v8, field, flag] = match
    // The earlier auto_v8 runtime supports ordinary Q8 but predates the portable V8 shaders.
    const legacy = field === 'auto_v8'
    caps.set(id, { vendor, pci, driver, q8: q8 === '1', v8: !legacy && v8 === '1', dspark: !legacy && flag === '1', legacy })
  }
  return text.split('\n').map(line => line.match(/^\s*([A-Za-z]+[0-9]+): (.+) \(([0-9]+) MiB, ([0-9]+) MiB free\)/)).filter(Boolean)
    .map(([, id, name, total, free]) => ({ id, name, totalMiB: Number(total), freeMiB: Number(free), ...(caps.has(id) && { kv: caps.get(id) }) }))
}
// The accelerator with the most memory of its own: llama-server's Vulkan backend lists integrated GPUs
// too, and in its own order. Where the OS reports no adapters (macOS) the first accelerator is taken.
// llama-server then fits as many layers as the device's free memory holds. Without one, the CPU.
// Threads are llama-server's own choice. The context is the full window when this machine's memory,
// less 4 GiB for the system and SparkACEHarness, holds the model at that window (catalog `memoryMiB`); otherwise
// the largest power of two that fits there, at least 8K. The default window is 32K (peak context
// across the 60-run baseline was 22K tokens; 262K allocated 3.6 GiB of mostly empty KV cache) and the
// output limit is half of it. An idle model is unloaded after ten minutes.
const DEFAULT_CONTEXT = 32768, MIN_CONTEXT = 8192, RESERVED_MIB = 4096, IDLE_SECONDS = 600
// Spark-X2.6 official sampling defaults (temperature / top_p / top_k / presence_penalty).
export const LOCAL_SAMPLING = Object.freeze({ temperature: 0.6, topP: 0.95, topK: 20, presencePenalty: 1.5 })
export function recommend(devices, model, totalMiB) {
  const accelerators = devices.filter(device => !/^(BLAS|CPU)/i.test(device.id))
  const best = accelerators.length ? accelerators.reduce((chosen, device) => (device.dedicatedMiB ?? 0) > (chosen.dedicatedMiB ?? 0) ? device : chosen) : null
  const budget = totalMiB - RESERVED_MIB, weights = model.files[0].size / 1024 ** 2, perToken = (model.memoryMiB - weights) / 32768
  let contextWindow = DEFAULT_CONTEXT
  while (contextWindow > MIN_CONTEXT && weights + perToken * contextWindow > budget) contextWindow /= 2
  return { device: best ? best.id : 'none', gpuLayers: best ? 'auto' : 0, threads: 'auto', contextWindow, outputTokenLimit: Math.min(16384, contextWindow / 2), idleSeconds: IDLE_SECONDS }
}
// Adds what the OS reports about each adapter (dedicated memory), matched by name.
export function withAdapters(devices, adapters) {
  return devices.map(device => {
    const adapter = adapters.find(item => item.name === device.name)
    return adapter ? { ...device, dedicatedMiB: adapter.dedicatedMiB } : device
  })
}

/**
 * Downloads, verifies, configures and serves the catalog models through one pinned llama-server.
 * `settings` persists the enabled models: { read(): Promise<{[id]: settings}>, write(value) }.
 * Every chat request goes through the gateway, which starts the right model on first use.
 */
export class LocalModelService {
  constructor({ root, storage = null, catalog, runtime, settings, fetchImpl = fetch, home = os.homedir(), env = process.env, graphicsAdapters = () => [], onChange = () => {} }) {
    Object.assign(this, { root, storage, catalog, runtime, store: settings, fetchImpl, home, env, graphicsAdapters, onChange })
    this.settings = {}; this.downloads = new Map(); this.errors = new Map(); this.queue = []; this.busy = false; this.idle = []; this.closed = false; this.active = 0
    this.draftJobs = new Map(); this.draftChecks = new Map(); this.draftErrors = new Map()
    this.kvModes = new Map()
    this.controller = new AbortController()
    this.gateway = new LocalModelGateway({ acquire: (id, signal) => this.acquire(id, signal), fetchImpl })
    this.pressure = createMemoryPressureGuard({ onPressure: (level, freeMiB) => {
      if (this.closed) return
      console.warn(`[local-model] memory pressure ${level}: ${Math.round(freeMiB)} MiB available`)
      // Critical pressure: shed the idle local model rather than let the machine swap.
      if (level === 'critical' && this.active === 0 && this.runtime.current && !this.mutating) void this.runtime.stop().catch(() => {})
    } })
  }
  model(id) { const model = this.catalog.models.find(model => model.id === id); if (!model) throw new Error('模型不在本地目录中：' + id); return model }
  filename(model) { return path.join(this.storage?.directory ?? path.join(this.root, 'models'), model.id, model.files[0].name) }
  async initialize() {
    await this.storage?.load()
    this.settings = await this.store.read()
    for (const [id, settings] of Object.entries(this.settings)) { this.model(id); localModelSettings(settings) }
    await this.runtime.reclaim()
    await this.gateway.start()
    this.pressure.start()
  }
  /** The OpenAI-compatible endpoint of an enabled model, as the harness profile uses it. */
  endpoint(id) {
    const settings = this.settings[id]
    if (!settings) throw new Error(`本地模型 ${id} 尚未启用，请先下载并启用`)
    return { modelId: id, modelName: this.model(id).name, baseUrl: this.gateway.endpoint.baseURL, providerKey: this.gateway.endpoint.token, contextWindow: settings.contextWindow, outputTokenLimit: settings.outputTokenLimit, sampling: LOCAL_SAMPLING }
  }
  async state() {
    const models = await Promise.all(this.catalog.models.map(async model => {
      let installed = false, downloaded = 0
      try { const stat = await fs.lstat(this.filename(model)); installed = stat.isFile() && stat.size === model.files[0].size } catch (error) { if (error.code !== 'ENOENT') throw error }
      if (!installed) { try { downloaded = (await fs.stat(this.filename(model) + '.partial')).size } catch (error) { if (error.code !== 'ENOENT') throw error } }
      const job = this.downloads.get(model.id)
      const reusable = installed || job ? null : await this.reusable(model)
      const devices = await this.devices().catch(() => [])
      const recommended = recommend(devices, model, os.totalmem() / 1024 ** 2)
      const draftStatus = model.draft && this.runtime.quantizer ? await this.draftStatus(model) : null
      return { ...model, installed, downloaded: job?.received ?? downloaded, downloading: Boolean(job), importing: Boolean(job?.importing), reusable, recommended, draftStatus, settings: this.settings[model.id] || null, error: this.errors.get(model.id) || null }
    }))
    const storage = this.storage && {
      directory: this.storage.directory ?? (models.some(model => model.installed || model.downloaded) ? this.storage.legacy : null),
      warning: this.storage.warning,
    }
    return { models, runtime: this.runtime.snapshot(), storage }
  }
  // Share enumeration across UI refreshes and hot requests. Recheck before a cold start.
  devices(refresh = false) {
    if (refresh) this.deviceList = null
    this.deviceList ??= this.runtime.devices().then(text => withAdapters(parseDevices(text), this.graphicsAdapters()), error => { this.deviceList = null; throw error })
    return this.deviceList
  }
  reusable(model) { return findReusableModelFile({ repository: model.repository, definition: model.files[0], home: this.home, env: this.env }) }
  draftPath(model, file = model.draft.file) { return path.join(path.dirname(this.filename(model)), 'draft', file.name) }
  async checkedDraft(model) {
    const filename = this.draftPath(model)
    const stat = await fs.lstat(filename, { bigint: true })
    // Recheck changed files without hashing the entire draft on every tool round or UI refresh.
    const revision = `${stat.dev}:${stat.ino}:${stat.size}:${stat.mtimeNs}:${stat.ctimeNs}`
    let check = this.draftChecks.get(model.id)
    if (check?.revision !== revision) {
      check = { revision, verified: verifyModelFile(filename, model.draft.file, this.controller.signal) }
      this.draftChecks.set(model.id, check)
    }
    await check.verified
    return { filename, revision }
  }
  async draftStatus(model) {
    const job = this.draftJobs.get(model.id)
    if (job) return { phase: job.phase, received: job.received, total: model.draft.source.size }
    try { await this.checkedDraft(model); return { phase: 'ready' } }
    catch (error) {
      const reason = this.draftErrors.get(model.id) || (error.code !== 'ENOENT' ? error.message : null)
      return reason ? { phase: 'failed', error: reason } : { phase: 'missing' }
    }
  }
  async prepareDraft(model, signal, progress, cachedDraft) {
    await this.storage?.prepare(model, this.catalog.models, this.controller.signal)
    signal.throwIfAborted()
    const { repository, file, source } = model.draft
    const filename = this.draftPath(model)
    if (await this.checkedDraft(model).then(() => true, () => false)) return
    signal.throwIfAborted()
    const reusable = definition => findReusableModelFile({ repository, definition, home: this.home, env: this.env })
    const quantized = cachedDraft || await reusable(file)
    if (quantized) {
      try { await importModelFile(quantized, filename, file, { signal }); return }
      catch (error) {
        signal.throwIfAborted()
        if (cachedDraft) throw error
        console.info('[local-model] DSpark 草稿缓存不可用', error.message)
      }
    }
    const sourcePath = this.draftPath(model, source)
    if (!await verifyModelFile(sourcePath, source, signal).then(() => true, () => false)) {
      signal.throwIfAborted()
      const cached = await reusable(source)
      if (cached) {
        try { await importModelFile(cached, sourcePath, source, { signal }) }
        catch (error) { signal.throwIfAborted(); console.info('[local-model] DSpark 原始草稿缓存不可用', error.message) }
      }
      if (!await verifyModelFile(sourcePath, source, signal).then(() => true, () => false)) {
        progress('downloading', 0)
        await downloadModelFile(sourcePath, source, { signal, fetchImpl: this.fetchImpl, progress: received => progress('downloading', received) })
      }
    }
    progress('quantizing')
    const staged = filename + '.quantizing.gguf'
    try {
      await this.runtime.quantizeDraft(sourcePath, staged, signal)
      await verifyModelFile(staged, file, signal)
      await fs.rename(staged, filename)
      console.info('[local-model] DSpark 草稿已校验', model.id)
    } finally { await fs.rm(staged, { force: true }) }
  }
  async cancelDraft(id) {
    const job = this.draftJobs.get(id)
    job?.controller.abort()
    await job?.promise
  }
  queueDraft(model, cachedDraft) {
    if (this.draftJobs.has(model.id)) return
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, this.controller.signal])
    const job = { controller, phase: 'preparing', received: 0 }
    this.draftErrors.delete(model.id)
    job.promise = this.prepareDraft(model, signal, (phase, received = 0) => {
      Object.assign(job, { phase, received }); this.onChange()
    }, cachedDraft).catch(error => {
      if (signal.aborted) return
      this.draftErrors.set(model.id, error.message)
      console.info('[local-model] DSpark 草稿准备失败，使用主模型', error.message)
    }).finally(() => { this.draftJobs.delete(model.id); this.onChange() })
    this.draftJobs.set(model.id, job)
    this.onChange()
  }
  async downloadDraft(id) {
    const model = this.model(id)
    await this.devices()
    if (!model.draft || !this.runtime.quantizer) throw new Error('当前运行时无法准备加速组件')
    const main = await fs.stat(this.filename(model)).catch(error => { if (error.code !== 'ENOENT') throw error })
    if (this.closed || this.mutating || !main?.isFile() || main.size !== model.files[0].size) throw new Error('请先完成本地模型的下载或导入')
    this.queueDraft(model)
  }
  download(id) {
    const model = this.model(id)
    return this.transfer(id, false, async ({ signal, progress }) => {
      if (model.draft) {
        const devices = await this.devices().catch(() => [])
        signal.throwIfAborted()
        const settings = this.settings[id] ?? recommend(devices, model, os.totalmem() / 1024 ** 2)
        const { draftDevice } = inferenceLayouts(model, settings, devices)
        if (this.runtime.quantizer && settings.generationAcceleration !== false && draftDevice) this.queueDraft(model)
      }
      await downloadModelFile(this.filename(model), model.files[0], { signal, fetchImpl: this.fetchImpl, progress })
    })
  }
  /** Use the same pinned file another tool already downloaded (found by `reusable`). */
  async reuse(id) {
    const model = this.model(id), source = await this.reusable(model)
    if (!source) throw new Error('本机没有找到可复用的模型文件')
    return this.importFile(id, source)
  }
  /** Copy a file the user picked; it is used only when it is byte-for-byte the pinned model. */
  importFile(id, source) {
    const model = this.model(id)
    return this.transfer(id, true, async ({ signal, progress }) => {
      await importModelFile(source, this.filename(model), model.files[0], { signal, progress })
      if (model.draft) {
        const { repository, file } = model.draft
        const cached = await findReusableModelFile({ repository, definition: file, home: this.home, env: this.env }).catch(() => null)
        if (cached && !signal.aborted && !this.closed) this.queueDraft(model, cached)
      }
    })
  }
  transfer(id, importing, work) {
    if (this.closed || this.mutating || this.settings[id] || this.downloads.has(id)) throw new Error('模型已启用、正在配置或下载，或服务已关闭')
    const model = this.model(id), controller = new AbortController(), job = { controller, received: 0, importing }
    this.errors.delete(id); this.downloads.set(id, job)
    job.promise = Promise.resolve(this.storage?.prepare(model, this.catalog.models, this.controller.signal)).then(async () => {
      controller.signal.throwIfAborted()
      await work({ signal: controller.signal, progress: received => { job.received = received; this.onChange() } })
      // Auto-enable on first successful download/import with hardware-recommended defaults so the user can chat immediately.
      if (!this.settings[id] && !controller.signal.aborted && !this.closed) {
        const runtimeReady = await this.runtime.executable().then(() => true, () => false)
        if (runtimeReady && !this.settings[id] && !controller.signal.aborted && !this.closed) {
          const devices = await this.devices().catch(() => [])
          const recommended = localModelSettings(recommend(devices, model, os.totalmem() / 1024 ** 2))
          await this.save({ ...this.settings, [id]: recommended })
        }
      }
    })
      .catch(error => { if (!controller.signal.aborted) this.errors.set(id, error.message) })
      .finally(() => { this.downloads.delete(id); this.onChange() })
    this.onChange()
    return job.promise
  }
  async cancelDownload(id) { const job = this.downloads.get(id); job?.controller.abort(); await job?.promise; return this.state() }
  async mutate(work) {
    if (this.closed || this.active || this.mutating) throw new Error('本地模型正在使用或配置中，请等待操作结束')
    this.mutating = true
    try { return await work() } finally { this.mutating = false }
  }
  moveDirectory(parent) { return this.mutate(async () => {
    if (!this.storage) throw new Error('当前系统不支持更改模型存储位置')
    if (this.downloads.size || this.draftJobs.size) throw new Error('请等待模型文件操作完成，再更改位置。')
    await this.runtime.stop()
    await this.storage.move(parent, this.catalog.models, this.controller.signal)
    this.errors.clear(); this.draftChecks.clear(); this.draftErrors.clear()
    this.onChange()
  }) }
  async save(settings) {
    await this.store.write(settings)
    this.settings = structuredClone(settings)
    this.onChange()
  }
  configure(id, value) { return this.mutate(async () => {
    const model = this.model(id), settings = localModelSettings(value)
    await this.runtime.executable()
    await verifyModelFile(this.filename(model), model.files[0], this.controller.signal)
    await this.save({ ...this.settings, [id]: settings })
    this.deviceList = null
    await this.runtime.stop()
    return this.state()
  }) }
  disable(id) { return this.mutate(() => this.disableModel(id)) }
  async disableModel(id) {
    this.model(id)
    const settings = { ...this.settings }; delete settings[id]
    await this.save(settings)
    if (this.runtime.current?.modelId === id) await this.runtime.stop()
    return this.state()
  }
  remove(id) { return this.mutate(async () => {
    const model = this.model(id)
    await this.cancelDownload(id); await this.cancelDraft(id); await this.disableModel(id)
    await fs.rm(path.dirname(this.filename(model)), { recursive: true, force: true })
    this.kvModes.delete(id); this.errors.delete(id); this.draftChecks.delete(id); this.draftErrors.delete(id); this.onChange()
    return this.state()
  }) }
  /** Waits for the single model slot; an aborted waiter leaves the queue at once instead of pinning its closure. */
  async lock(signal) {
    if (this.busy) {
      await new Promise((resolve, reject) => {
        const waiter = { resolve: null }
        const onAbort = () => { const index = this.queue.indexOf(waiter); if (index >= 0) this.queue.splice(index, 1); reject(signal.reason ?? new Error('本地模型请求已取消')) }
        waiter.resolve = () => { signal?.removeEventListener('abort', onAbort); resolve() }
        if (signal?.aborted) return onAbort()
        signal?.addEventListener('abort', onAbort, { once: true })
        this.queue.push(waiter)
      })
    }
    this.busy = true
    let released = false
    return () => {
      if (released) return
      released = true
      const next = this.queue.shift()
      if (next) next.resolve()
      else { this.busy = false; for (const wake of this.idle.splice(0)) wake() }
    }
  }
  async acquire(id, signal) {
    if (this.closed || this.mutating) throw new Error('本地模型服务已停止或正在修改配置')
    const releaseLock = await this.lock(signal)
    let released = false
    const release = () => { if (!released) { released = true; this.active -= 1; releaseLock() } }
    this.active += 1
    try {
      const combined = AbortSignal.any([signal || new AbortController().signal, this.controller.signal])
      combined.throwIfAborted()
      if (this.mutating) throw new Error('本地模型正在修改配置')
      const model = this.model(id), settings = this.settings[id]
      if (!settings) throw new Error('请先启用并配置该本地模型')
      // A process that exited (crash, OOM, killed) is gone; the next request starts a fresh one.
      if (this.runtime.current?.exited) await this.runtime.stop()
      const current = this.runtime.current
      const engine = await this.runtime.revision?.()
      const refresh = !current || current.engine !== engine || current.modelId !== id
      const devices = await this.devices(refresh).catch(error => {
        console.info('[local-model] 无法读取设备能力，使用运行时默认缓存', error.message)
        return []
      })
      const { layouts, draftDevice, driver, reason } = inferenceLayouts(model, settings, devices)
      const adapters = settings.device.split(',').map(name => devices.find(item => item.id === name))
      const modeKey = JSON.stringify([engine, model.files[0].sha256, settings, adapters.map(item => [item?.name, item?.kv])])
      const previousMode = this.kvModes.get(id)
      const remembered = previousMode?.key === modeKey ? previousMode : null
      const choices = remembered ? layouts.slice(layouts.indexOf(remembered.layout)) : layouts
      let kvFallback = remembered?.reason ?? reason
      let draft = null, fallback = null
      if (model.draft) {
        if (settings.generationAcceleration === false) fallback = '生成加速已关闭'
        else if (!this.runtime.quantizer || !draftDevice || choices[0] !== 'token32') fallback = '所选设备、运行时或缓存布局未满足条件'
        else if (this.draftJobs.has(id)) fallback = '草稿正在准备'
        else if (!(current?.modelId === id && current.draft) && os.freemem() < 1200 * 1024 ** 2) fallback = '系统可用内存不足'
        else {
          try { draft = await this.checkedDraft(model) }
          catch (error) { combined.throwIfAborted(); fallback = `草稿不可用：${this.draftErrors.get(id) || error.code || error.message}` }
        }
      }
      const revision = draft?.revision ?? null
      if (fallback && (current?.modelId !== id || current.draftFallback !== fallback)) console.info('[local-model] DSpark D3 回退，' + fallback, settings.device)
      const boot = async (choices, draftPath) => {
        await this.runtime.stop()
        await verifyModelFile(this.filename(model), model.files[0], combined)
        const candidates = [...(draftPath && choices[0] === 'token32' ? [{ layout: 'token32', draft: draftPath }] : []), ...choices.map(layout => ({ layout }))]
        for (const candidate of candidates) {
          try {
            const runtime = await this.runtime.start({ model, filename: this.filename(model), settings, signal: combined, diagnose: true, ...candidate })
            runtime.draftRevision = runtime.layout === 'token32' ? revision : null
            runtime.draftFallback = fallback
            kvFallback = runtime.kvFallback || kvFallback
            Object.assign(runtime, { engine, modeKey, driver, preferredLayout: layouts[0], kvFallback })
            this.kvModes.set(id, { key: modeKey, layout: runtime.layout, reason: kvFallback })
            this.onChange()
            console.info(`[local-model] ${id} device=${runtime.device ?? settings.device} selected=${settings.device} driver=${driver} preferred=${layouts[0]} layout=${runtime.layout} swa=${runtime.layout === 'default' ? 'default' : 'f16'} dspark=${runtime.draft ? 'D3' : 'off'} reason=${kvFallback ?? 'none'}`)
            return runtime
          } catch (error) {
            combined.throwIfAborted()
            if (candidate === candidates.at(-1)) throw error
            if (!candidate.draft) kvFallback = candidate.layout === 'token32' ? 'V8 启动或预热失败' : 'Q8 启动或预热失败'
            console.info(`[local-model] ${id} device=${settings.device} ${candidate.draft ? 'DSpark D3' : candidate.layout} 启动失败，回退`, error.message)
          }
        }
      }
      if (current?.modeKey !== modeKey || current.draftRevision !== revision) await boot(choices, draft?.filename)
      this.runtime.current.draftFallback = fallback
      if (this.errors.delete(id)) this.onChange()
      const lease = { runtime: this.runtime.current, release, retry: async () => {
        const { layout, draft } = lease.runtime
        const choices = layouts.slice(layouts.indexOf(layout) + (draft ? 0 : 1))
        if (!choices.length) return false
        if (!draft) kvFallback = layout === 'token32' ? 'V8 在输出前失败' : 'Q8 在输出前失败'
        console.info(`[local-model] ${id} ${draft ? 'DSpark D3' : layout} 请求在输出前失败，回退至 ${choices[0]}`)
        lease.runtime = await boot(choices, null)
        return true
      } }
      return lease
    } catch (error) {
      release()
      if (!signal?.aborted) { this.errors.set(id, error.message); this.onChange() }
      throw error
    }
  }
  /** Loads an enabled model now, so the next request does not wait; it unloads after its idle time like any other. */
  async start(id) {
    const lease = await this.acquire(id)
    lease.release()
    return this.state()
  }
  stop() { return this.mutate(async () => { await this.runtime.stop(); return this.state() }) }
  async close() {
    this.closed = true; this.controller.abort(); this.pressure.stop()
    for (const job of this.downloads.values()) job.controller.abort()
    await this.gateway.stop()
    if (this.busy || this.queue.length) await new Promise(resolve => this.idle.push(resolve))
    await Promise.all([...this.downloads.values()].map(job => job.promise))
    await Promise.all([...this.draftJobs.values()].map(job => job.promise))
    await this.runtime.stop()
  }
}
