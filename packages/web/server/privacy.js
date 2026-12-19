import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import os from 'node:os'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { readJson, writeJson } from '@sparkaceharness/core/storage'
import { PythonEnvironment } from '@sparkaceharness/core/python-environment'

import { privacyTextLimit } from '../shared/privacy.js'
import {
  defaultPrivacyPackageCatalog,
  findReusablePackageDir,
  installPrivacyPackage,
  packageTotalBytes,
  removePrivacyPackageFiles,
} from './privacy-package.js'
const SETTINGS_ENV = {
  backend: 'SPARKACE_PRIVACY_BACKEND',
  pipeline: 'SPARKACE_PRIVACY_PIPELINE',
  python: 'SPARKACE_PRIVACY_PYTHON',
  baseModel: 'SPARKACE_PRIVACY_BASE_MODEL',
  modelPackage: 'SPARKACE_PRIVACY_MODEL_PACKAGE',
  tokenizerPath: 'SPARKACE_PRIVACY_TOKENIZER_PATH',
  runtime: 'SPARKACE_PRIVACY_RUNTIME',
  device: 'SPARKACE_PRIVACY_DEVICE',

}
const PATH_KEYS = ['python', 'baseModel', 'modelPackage', 'tokenizerPath', 'runtime']
const MAX_RESPONSE = 1024 * 1024
const PROGRESS_ID = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i
const WORKER_STAGES = new Set(['verify_assets', 'load_model', 'warmup', 'redact'])
const SHUTDOWN_GRACE_MS = 2000
const FAILURE_STATUSES = new Set([
  'invalid_input', 'missing_config', 'assets_missing', 'busy', 'failed', 'timeout', 'structure_changed',
  'api_unsupported', 'api_auth_failed', 'api_unavailable', 'api_invalid_output',
])

function validateSettings(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null
  const settings = {}
  for (const key of Object.keys(SETTINGS_ENV)) {
    const value = input[key]
    if (typeof value !== 'string' || value.length > 4096 || /[\u0000-\u001f]/.test(value)) return null
    settings[key] = value.trim()
  }
  if (!['local', 'api'].includes(settings.backend) || !['harness', 'model_only'].includes(settings.pipeline)
      || !/^(auto|cpu|metal|Vulkan\d+)$/.test(settings.device)
      || PATH_KEYS.some(key => settings[key] && !path.isAbsolute(settings[key]))) return null

  return settings
}

function environmentSettings(env) {
  const settings = Object.fromEntries(Object.entries(SETTINGS_ENV).map(([key, name]) => [key, env[name] || '']))
  settings.backend ||= 'local'
  settings.pipeline ||= 'harness'
  settings.device ||= 'auto'
  return settings
}

function startStage(timing, stage, at = performance.now()) {
  const previous = timing.stages.at(-1)
  if (previous?.stage === stage) return
  timing.stages.push({ stage, at: Math.max(timing.started, previous?.at ?? 0, at) })
}

function snapshotTiming(timing, at = performance.now(), active = false) {
  const elapsedMs = Math.round(Math.max(0, at - timing.started))
  const stages = timing.stages.map(({ stage, at: start }, index) => ({
    stage,
    durationMs: Math.round(Math.max(0, (timing.stages[index + 1]?.at ?? at) - start)),
    ...(active && index === timing.stages.length - 1 ? { active: true } : {}),
  }))
  const redact = stages.find(item => item.stage === 'redact')
  return { elapsedMs, redactionMs: redact?.durationMs ?? null, stages }
}

function workerResult(packet) {
  if (FAILURE_STATUSES.has(packet.status)) return { status: packet.status }
  const { text, counts } = packet
  if (packet.status !== 'ok' || typeof text !== 'string'
      || !counts || typeof counts !== 'object' || Array.isArray(counts)
      || Object.values(counts).some(count => !Number.isSafeInteger(count) || count < 0)) return null
  return { status: 'ok', text, counts }
}

export async function openPrivacyService({ dataDir, resourcesDir, ...options }) {
  const settingsFile = path.join(dataDir, 'privacy-settings.json')
  const saved = await readJson(settingsFile, null).catch(() => null)
  const abort = new AbortController()
  const platform = process.platform
  const pythonEnvironment = new PythonEnvironment({
    root: path.join(dataDir, 'privacy-dependencies'),
    uvStorageRoot: path.join(dataDir, 'runtime'),
    requirements: fileURLToPath(new URL('../../privacy-gateway/requirements-web.lock', import.meta.url)),
    uv: path.join(resourcesDir, 'bin', [platform, process.arch].join('-'), platform === 'win32' ? 'uv.exe' : 'uv'),
    signal: abort.signal,
    uvEnv: { UV_HTTP_TIMEOUT: '20', UV_HTTP_RETRIES: '1' },
    fallbackIndex: 'https://pypi.tuna.tsinghua.edu.cn/simple',
  })
  return createPrivacyService({
    ...options,
    assetsRoot: path.resolve(dataDir, 'privacy'),
    savedSettings: validateSettings(saved),
    persistSettings: value => writeJson(settingsFile, value),
    pythonEnvironment,
    abort,
  })
}

export function createPrivacyService({
  isChatBusy = () => false,
  env = process.env,
  savedSettings,
  assetsRoot,
  getLocalBase = () => '',
  resolveApi = () => ({ status: 'missing_config' }),
  checkApi = async () => ({ status: 'ok' }),
  persistSettings = async () => {},
  pythonEnvironment,
  abort,
  spawnWorker = spawn,
  timeoutMs = 240000,
  packageCatalog = defaultPrivacyPackageCatalog(),
  fetchImpl = fetch,
  home = os.homedir(),
  platform = process.platform,
} = {}) {
  const packageDirectory = fileURLToPath(new URL('../../privacy-gateway/', import.meta.url))
  const sourceDirectory = fileURLToPath(new URL('../../privacy-gateway/src/', import.meta.url))
  const repository = fileURLToPath(new URL('../../../', import.meta.url))
  const defaultPackageDir = assetsRoot ? path.join(assetsRoot, 'model-package') : ''
  const totalPackageBytes = packageTotalBytes(packageCatalog)
  let worker = null
  let closed = false
  let settings = savedSettings ?? environmentSettings(env)
  let revision = randomUUID()
  let apiRevision = null
  let saving = false
  let preparing = null
  let preparationStage = 'idle'
  let activeTiming = null
  let environmentPreparation = null
  let preparedPython = ''
  let environmentState = pythonEnvironment ? 'preparing' : 'ready'
  let initialSetup = Boolean(pythonEnvironment && (!pythonEnvironment.directory
    || !existsSync(path.join(pythonEnvironment.directory, '.sparkaceharness-lock.json'))))
  let pythonStage = 'idle'
  let packageDownload = null
  let packageJob = null
  let packageAbort = null

  function status(progressId) {
    const environment = settings.python
      ? (!path.isAbsolute(settings.python) || existsSync(settings.python) ? 'ready' : 'failed')
      : environmentState
    let stage = preparationStage
    if (worker?.pending) stage = settings.backend === 'api' ? 'api' : 'local'
    if (stage === 'idle' && environment === 'preparing') stage = pythonStage
    const result = { stage, environment, initialSetup: !settings.python && initialSetup }
    if (activeTiming && progressId === activeTiming.id) result.timing = snapshotTiming(activeTiming, performance.now(), true)
    if (packageDownload) result.packageDownload = { ...packageDownload }
    return result
  }

  function prepareEnvironment() {
    if (!closed && !settings.python && pythonEnvironment && !environmentPreparation && !preparedPython) {
      environmentState = 'preparing'
      pythonStage = 'python_runtime'
      environmentPreparation = Promise.resolve().then(() => pythonEnvironment.prepare({
        onPhase(phase) {
          pythonStage = phase === 'python_dependencies' ? 'python_packages' : 'python_runtime'
        },
      })).then(environment => {
        preparedPython = environment.pythonExecutable
        initialSetup = false
        environmentState = 'ready'
      }).catch(() => {
        environmentState = 'failed'
      }).finally(() => {
        environmentPreparation = null
        pythonStage = 'idle'
      })
    }
    return status()
  }

  function currentApi() {
    const api = resolveApi()
    const next = settings.backend === 'api' ? api.revisionKey ?? api.status : null
    if (next !== apiRevision) {
      apiRevision = next
      revision = randomUUID()
    }
    return api
  }

  function detectNativeRuntime() {
    const roots = [assetsRoot ? path.join(assetsRoot, 'native') : '', path.join(packageDirectory, 'native')].filter(Boolean)
    const files = platform === 'darwin'
      ? ['runtime-manifest.json', 'libspark17_backbone.dylib', 'libspark17_head.dylib']
      : platform === 'win32'
        ? ['runtime-manifest.json', 'spark17_backbone.dll', 'spark17_head.dll']
        : null
    if (!files) return ''
    const hasAll = dir => Boolean(dir) && files.every(file => existsSync(path.join(dir, file)))
    if (settings.runtime) return hasAll(settings.runtime) ? settings.runtime : ''
    const subdirs = platform === 'darwin'
      ? ['darwin-arm64']
      : settings.device === 'cpu'
        ? ['win32-x64']
        : ['win32-x64-vulkan', 'win32-x64']
    for (const root of roots) {
      for (const subdir of subdirs) {
        const candidate = path.join(root, subdir)
        if (hasAll(candidate)) return candidate
      }
    }
    return ''
  }

  function readSettings() {
    const api = currentApi()
    const assets = localAssets()
    const packageManaged = Boolean(defaultPackageDir && existsSync(path.join(defaultPackageDir, 'manifest.json')))
    const packageReusable = Boolean(!assets.modelPackage && !packageJob && findReusablePackageDir({ catalog: packageCatalog, home }))
    return {
      settings: { ...settings },
      revision,
      apiModel: api.model ?? '',
      readiness: {
        baseModel: Boolean(assets.baseModel),
        modelPackage: Boolean(assets.modelPackage),
        nativeRuntime: Boolean(assets.nativeRuntime),
        apiModel: api.status === 'ok',
        defaultPackageDir,
        packageManaged,
        packageReusable,
        packageTotalBytes: totalPackageBytes,
        packageDownload: packageDownload ? { ...packageDownload } : null,
      },
    }
  }

  function localAssets() {
    const managedBase = getLocalBase()
    const baseModel = settings.baseModel || (managedBase && existsSync(managedBase) ? managedBase : '')
    const modelPackage = settings.modelPackage
      || (defaultPackageDir && existsSync(path.join(defaultPackageDir, 'manifest.json')) ? defaultPackageDir : '')
    const nativeRuntime = detectNativeRuntime()
    return { baseModel, modelPackage, nativeRuntime }
  }

  function timedResult(result, timing, at) {
    if (!timing) return result
    if (activeTiming === timing) activeTiming = null
    return { ...result, timing: snapshotTiming(timing, at) }
  }

  function finish(current, result, elapsedMs) {
    if (!current.pending) return
    const { resolve, timer, timing } = current.pending
    current.pending = null
    clearTimeout(timer)
    const workerEnd = timing?.workerEpoch != null && Number.isSafeInteger(elapsedMs)
      && elapsedMs >= timing.lastElapsed ? timing.workerEpoch + elapsedMs : undefined
    resolve(timedResult(result, timing, workerEnd))
  }

  function stopWorker(current, force = false) {
    if (!current.stopping) {
      current.stopping = true
      finish(current, { status: 'failed' })
      if (force) current.child.kill('SIGKILL')
      else {
        current.child.stdin.end()
        current.shutdownTimer = setTimeout(() => current.child.kill('SIGKILL'), SHUTDOWN_GRACE_MS)
        current.shutdownTimer.unref?.()
      }
    }
    return current.exited
  }

  function startWorker(executable, requestSettings, api) {
    const bundled = existsSync(sourceDirectory)
    const childEnv = { ...env }
    for (const [key, name] of Object.entries(SETTINGS_ENV)) childEnv[name] = requestSettings[key]
    if (assetsRoot) childEnv.SPARKACE_PRIVACY_ASSETS_ROOT = assetsRoot
    if (api) {
      childEnv.SPARKACE_PRIVACY_API_BASE_URL = api.baseUrl
      childEnv.SPARKACE_PRIVACY_API_MODEL = api.model
      childEnv.SPARKACE_PRIVACY_API_PROTOCOL = api.protocol
      childEnv.PRIVACY_GATEWAY_LOCAL_LLM_API_KEY = api.apiKey || ''
    }
    delete childEnv.PYTHONPATH
    if (bundled) childEnv.PYTHONPATH = sourceDirectory
    const child = spawnWorker(executable, ['-B', '-u', '-X', 'utf8', '-m', 'privacy_gateway.web_worker'], {
      cwd: bundled ? packageDirectory : repository, env: childEnv,
      stdio: ['pipe', 'pipe', 'ignore'], windowsHide: true,
    })
    const current = { child, revision, pending: null, stopping: false, buffer: '', shutdownTimer: null }
    let resolveExit
    current.exited = new Promise(resolve => { resolveExit = resolve })
    const settleExit = () => {
      clearTimeout(current.shutdownTimer)
      finish(current, { status: 'failed' })
      if (worker === current) worker = null
      if (resolveExit) { const resolve = resolveExit; resolveExit = null; resolve() }
    }
    child.once('close', settleExit)
    child.on('error', error => {
      // A spawn error (e.g. ENOENT) may never emit 'close': settle the worker so it is not left busy.
      finish(current, { status: error.code === 'ENOENT' ? 'assets_missing' : 'failed' })
      current.stopping = true
      try { child.kill('SIGKILL') } catch { /* already gone */ }
      settleExit()
    })
    child.stdin.on('error', () => { void stopWorker(current, true) })
    child.stdout.on('error', () => { void stopWorker(current, true) })
    child.stdout.setEncoding('utf8').on('data', chunk => {
      if (current.stopping) return
      current.buffer += chunk
      while (true) {
        const end = current.buffer.indexOf('\n')
        if (end === -1) {
          if (current.buffer.length > MAX_RESPONSE) void stopWorker(current, true)
          return
        }
        if (end > MAX_RESPONSE) { void stopWorker(current, true); return }
        const line = current.buffer.slice(0, end)
        current.buffer = current.buffer.slice(end + 1)
        const pending = current.pending
        let packet
        try { packet = JSON.parse(line) } catch { /* Invalid frame. */ }
        if (!pending || packet?.requestId !== pending.requestId) {
          void stopWorker(current, true)
          return
        }
        if (packet.event === 'progress') {
          const { timing } = pending
          const { stage, elapsedMs } = packet
          if (!timing || !WORKER_STAGES.has(stage) || !Number.isSafeInteger(elapsedMs)
            || elapsedMs < timing.lastElapsed || elapsedMs > timeoutMs || timing.stages.length >= 32) {
            void stopWorker(current, true)
            return
          }
          timing.workerEpoch ??= Math.max(timing.started, performance.now() - elapsedMs)
          timing.lastElapsed = elapsedMs
          startStage(timing, stage, timing.workerEpoch + elapsedMs)
          continue
        }
        const result = workerResult(packet)
        if (!result) { void stopWorker(current, true); return }
        finish(current, result, packet.elapsedMs)
      }
    })
    return current
  }

  return {
    readSettings,
    status,
    prepareEnvironment,
    downloadPackage() {
      if (closed || !defaultPackageDir) return { status: 'failed' }
      if (saving || preparing || worker?.pending) return { status: 'busy' }
      if (packageJob) return { status: 'ok', packageDownload: { ...packageDownload } }
      if (existsSync(path.join(defaultPackageDir, 'manifest.json'))) {
        packageDownload = null
        return { status: 'already_ready', ...readSettings() }
      }
      const reusable = Boolean(findReusablePackageDir({ catalog: packageCatalog, home }))
      packageAbort = new AbortController()
      const signal = packageAbort.signal
      packageDownload = {
        state: reusable ? 'verifying' : 'downloading',
        received: 0,
        total: totalPackageBytes,
        currentFile: '',
        fileIndex: 0,
        fileCount: packageCatalog.files.length,
        source: reusable ? 'cache' : 'modelscope',
        error: '',
      }
      const job = installPrivacyPackage({
        targetDir: defaultPackageDir,
        catalog: packageCatalog,
        fetchImpl,
        home,
        signal,
        onProgress(update) {
          if (packageJob !== job || signal.aborted) return
          packageDownload = { ...update, error: '' }
        },
      }).then(() => {
        if (packageJob !== job) return
        packageDownload = null
        revision = randomUUID()
        if (worker && !worker.pending) void stopWorker(worker)
      }).catch(error => {
        if (packageJob !== job) return
        if (signal.aborted || error?.name === 'AbortError' || closed) {
          packageDownload = null
          return
        }
        packageDownload = {
          ...(packageDownload || { received: 0, total: totalPackageBytes, currentFile: '', fileIndex: 0, fileCount: packageCatalog.files.length, source: 'modelscope' }),
          state: 'failed',
          error: error?.message || '脱敏模型包下载失败，请检查网络后重试',
        }
      }).finally(() => {
        if (packageJob === job) {
          packageJob = null
          packageAbort = null
        }
      })
      packageJob = job
      return { status: 'ok', packageDownload: { ...packageDownload } }
    },
    cancelPackageDownload() {
      if (packageAbort) {
        packageAbort.abort()
      } else if (packageDownload?.state === 'failed') {
        packageDownload = null
      }
      return { status: 'ok' }
    },
    async removePackage() {
      if (closed || !defaultPackageDir) return { status: 'failed' }
      if (saving || preparing || worker?.pending || packageJob) return { status: 'busy' }
      if (worker) await stopWorker(worker)
      await removePrivacyPackageFiles(defaultPackageDir)
      packageDownload = null
      revision = randomUUID()
      return { status: 'ok', ...readSettings() }
    },
    async saveSettings(input) {
      const next = validateSettings(input)
      if (!next) return { status: 'invalid_config' }
      if (closed) return { status: 'failed' }
      if (saving || preparing || worker?.pending) return { status: 'busy' }
      saving = true
      try {
        await persistSettings(next)
        if (worker) await stopWorker(worker)
        settings = next
        revision = randomUUID()
        if (environmentState !== 'failed') prepareEnvironment()
        return { status: 'ok', ...readSettings() }
      } catch {
        return { status: 'failed' }
      } finally {
        saving = false
      }
    },
    async redact(input) {
      const { text, format, progressId } = input ?? {}
      const limit = privacyTextLimit(settings.pipeline)
      if (typeof text !== 'string' || !text.isWellFormed() || !text.trim()
          || !['txt', 'md'].includes(format)
          || (progressId !== undefined && (typeof progressId !== 'string' || !PROGRESS_ID.test(progressId)))) {
        return { status: 'invalid_input' }
      }
      if (closed) return { status: 'failed' }
      const api = currentApi()
      if (input.revision !== revision) return { status: 'settings_changed' }
      if (text.length > 2 * limit || Array.from(text).length > limit) return { status: 'invalid_input' }
      const local = settings.backend === 'local'
      const requestSettings = local ? { ...settings, ...localAssets() } : settings
      if (local && !requestSettings.baseModel) return { status: 'base_missing' }
      if (local && !requestSettings.modelPackage) return { status: 'package_missing' }
      if (!local && api.status !== 'ok') return { status: api.status }
      const { environment } = status()
      if (environment === 'preparing') return { status: 'python_preparing' }
      if (environment === 'failed') return { status: 'python_setup_failed' }
      if (saving || preparing || worker?.pending || worker?.stopping || (local && isChatBusy())) return { status: 'busy' }
      if (worker && worker.revision !== revision) {
        void stopWorker(worker)
        return { status: 'busy' }
      }
      const timing = progressId ? { id: progressId, started: performance.now(), stages: [], lastElapsed: 0 } : null
      activeTiming = timing
      if (!worker && !local && api.protocol === 'entities') {
        if (timing) startStage(timing, 'checking_api', timing.started)
        preparationStage = 'checking_api'
        preparing = checkApi(api, { signal: abort?.signal })
        try {
          const { status } = await preparing
          if (status !== 'ok') return timedResult({ status }, timing)
        } catch {
          return timedResult({ status: 'api_unavailable' }, timing)
        } finally {
          preparing = null
          preparationStage = 'idle'
        }
        currentApi()
        if (input.revision !== revision) return timedResult({ status: 'settings_changed' }, timing)
        if (closed) return timedResult({ status: 'failed' }, timing)
      }
      const executable = settings.python || preparedPython || (process.platform === 'win32' ? 'python' : 'python3')
      if (timing && !worker) startStage(timing, 'start_worker')
      try { worker ??= startWorker(executable, requestSettings, local ? null : api) }
      catch (error) { return timedResult({ status: error.code === 'ENOENT' ? 'assets_missing' : 'failed' }, timing) }
      const current = worker
      const requestId = randomUUID()
      return new Promise(resolve => {
        const timer = setTimeout(() => {
          finish(current, { status: 'timeout' })
          void stopWorker(current, true)
        }, timeoutMs)
        timer.unref?.()
        current.pending = { requestId, resolve, timer, timing }
        current.child.stdin.write(JSON.stringify({ requestId, text, format, ...(timing && { progress: true }) }) + '\n')
      })
    },
    async close() {
      closed = true
      abort?.abort()
      packageAbort?.abort()
      await Promise.all([preparing?.catch(() => {}), environmentPreparation, packageJob?.catch(() => {})])
      if (worker) await stopWorker(worker)
    },
  }
}
