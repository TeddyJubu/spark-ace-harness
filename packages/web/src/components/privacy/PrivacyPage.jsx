import { useEffect, useId, useRef, useState } from 'react'
import clsx from 'clsx'
import { useTranslation } from '../../i18n.js'
import { useStore } from '../../store.js'
import { Button } from '../../ui/primitives.jsx'
import { Icon } from '../../ui/Icon.jsx'
import {
  PrivacySettings,
  formatBytesMB,
  normalizePackageDownload,
  privacySettingsCall,
  readPrivacySettings,
} from './PrivacySettings.jsx'
import { PrivacyProgress, validPrivacyTiming } from './PrivacyProgress.jsx'
import { privacyTextLimit } from '../../../shared/privacy.js'
import css from './PrivacyPage.module.css'

const SAMPLE_TEXT = '经审批，星辰科技有限公司拟与华信数科签署年度框架协议，合同总金额 185,000 元，首付款比例 35%。项目对接人张三（手机号 13812345678，邮箱 zhangsan@example.com，身份证号 110101199001011234），办公地址为北京市海淀区中关村软件园二期 8 号楼。'

const REQUEST_TIMEOUT = 300000
const BUSY_RETRY_DELAY = 1000
const PHASE_POLL_DELAY = 1000
const PROGRESS_POLL_DELAY = 350

const PHASE_MESSAGES = {
  idle: '准备中…',
  python_runtime: '正在准备 Python 运行时…',
  python_packages: '正在安装脱敏依赖…',
  checking_api: '正在连接 API 服务…',
  api: '正在通过 API 脱敏…',
  local: '正在本机脱敏…',
}

const STATUS_MESSAGES = {
  invalid_input: '文本为空或超过当前模式字数上限，请检查后重试。',
  missing_config: '当前模式尚未配置完整，请点击右上角检查设置。',
  base_missing: '未找到本机 Spark-X2.6-1.7B 模型，请先在「设置 → 模型」下载或导入。',
  package_missing: '未找到脱敏模型包，请在上方点击下载或于高级路径中指定目录。',
  api_unsupported: '当前 API 服务不受支持，请在「设置 → 模型」检查服务配置。',
  api_invalid_output: 'API 返回格式无效，请缩短文本或切换模型后重试。',
  api_auth_failed: 'API 认证失败，请在「设置 → 模型」检查密钥。',
  api_unavailable: '无法连接 API 服务，请检查网络或服务状态。',
  assets_missing: '脱敏原生运行时或模型资产缺失，请在脱敏设置中核对路径。',
  python_setup_failed: '脱敏环境准备失败，请重试或在设置中指定已有 Python。',
  timeout: '处理超时，请缩短文本后重试。',
  failed: '脱敏未完成，请检查设置后重试。',
  structure_changed: '脱敏可能影响 Markdown 结构，已取消导出，请检查原文后重试。',
}

const CATEGORY_LABELS = {
  person: '姓名',
  organization: '机构',
  contact: '联系方式',
  address: '地址',
  identifier: '证件编号',
  account: '账号',
  secret: '密钥凭据',
  amount: '金额',
  ratio: '比例指标',
  date: '日期',
}

export const unicodeLength = text => Array.from(text).length

/** Decode the browser File locally; source bytes never enter the upload service. */
export async function readPrivacyFile(file, limit = privacyTextLimit('harness')) {
  if (!(file instanceof File) || !/\.(txt|md)$/i.test(file.name)) {
    throw new Error('仅支持 UTF-8 编码的 .txt 或 .md 文件。')
  }
  const tooLong = () => Object.assign(new Error('已超出 §0 字上限，请分段处理。'), { values: [limit.toLocaleString()] })
  if (file.size > limit * 4 + 3) throw tooLong()
  let text
  try {
    text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
      .decode(await file.arrayBuffer()).replace(/^\uFEFF/, '')
  } catch {
    throw new Error('文件不是有效的 UTF-8 编码，请转换编码后重试。')
  }
  if (unicodeLength(text) > limit) throw tooLong()
  return { text, format: /\.md$/i.test(file.name) ? 'md' : 'txt' }
}

function validCounts(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}
  return Object.fromEntries(Object.entries(value).filter(([label, count]) =>
    /^[a-z][a-z0-9_]{0,63}$/i.test(label) && Number.isSafeInteger(count) && count >= 0))
}

export function PrivacyPage({ onBack }) {
  const t = useTranslation()
  const inputId = useId(), outputId = useId()
  const [source, setSource] = useState('')
  const [format, setFormat] = useState('txt')
  const [dragging, setDragging] = useState(false)
  const [pending, setPending] = useState(false)
  const [waiting, setWaiting] = useState(false)
  const [phase, setPhase] = useState('idle')
  const [progress, setProgress] = useState(null)
  const [environment, setEnvironment] = useState(null)
  const [initialSetup, setInitialSetup] = useState(false)
  const [retryingEnvironment, setRetryingEnvironment] = useState(false)
  const [environmentPoll, setEnvironmentPoll] = useState(0)
  const [importing, setImporting] = useState(false)
  const [copied, setCopied] = useState(false)
  const [result, setResult] = useState(null)
  const [notice, setNotice] = useState(null)
  const [configuration, setConfiguration] = useState(null)
  const [settingsLoading, setSettingsLoading] = useState(true)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [expandAdvanced, setExpandAdvanced] = useState(false)
  const [switchingBackend, setSwitchingBackend] = useState(false)
  const [packageDownload, setPackageDownload] = useState(null)
  const [startingPackageDownload, setStartingPackageDownload] = useState(false)
  const settingsTab = useStore(state => state.settingsTab)
  const previousSettingsTab = useRef(settingsTab)
  const inputFile = useRef(null)
  const copyTimer = useRef(null)
  const revision = useRef(0)
  const importSequence = useRef(0)
  const activeRequest = useRef(null)
  const activeProgress = useRef(null)
  const mounted = useRef(true)
  const pendingRef = useRef(false)
  const settingsSequence = useRef(0)
  const staleNotice = useRef(null)
  const wasDownloadingRef = useRef(false)
  const settings = configuration?.settings
  const readiness = configuration?.readiness
  const limit = privacyTextLimit(settings?.pipeline)
  const characters = unicodeLength(source)
  const tooLong = characters > limit
  const isDownloadingPackage = packageDownload?.state === 'downloading' || packageDownload?.state === 'verifying'
  const missingPrereq = settings
    ? settings.backend === 'local'
      ? (!readiness?.baseModel ? 'base_missing' : !readiness?.modelPackage ? 'package_missing' : null)
      : (!readiness?.apiModel ? 'api_missing' : null)
    : null
  const missingRuntime = Boolean(settings?.backend === 'local' && readiness?.baseModel && readiness?.modelPackage && !readiness?.nativeRuntime)
  const canSubmit = !pending && !importing && !settingsLoading && !switchingBackend && Boolean(configuration) && environment === 'ready' && !missingPrereq && Boolean(source.trim()) && !tooLong

  async function refreshSettings({ silent = false } = {}) {
    const sequence = ++settingsSequence.current
    if (!silent) {
      setSettingsLoading(true)
      setConfiguration(null)
    }
    try {
      const value = await readPrivacySettings()
      if (mounted.current && sequence === settingsSequence.current) {
        if (configuration && configuration.revision !== value.revision) {
          invalidate()
          if (!silent) setEnvironment(null)
        }
        setConfiguration(value)
        const nextDownload = value.readiness?.packageDownload ?? null
        setPackageDownload(nextDownload)
        wasDownloadingRef.current = nextDownload?.state === 'downloading' || nextDownload?.state === 'verifying'
        return true
      }
    } catch {
      if (mounted.current && sequence === settingsSequence.current && !silent) {
        setNotice({ key: '无法读取脱敏设置，请稍后重试。', error: true })
      }
      return false
    } finally {
      if (mounted.current && sequence === settingsSequence.current && !silent) setSettingsLoading(false)
    }
  }

  useEffect(() => {
    mounted.current = true
    void refreshSettings()
    return () => {
      mounted.current = false
      clearTimeout(copyTimer.current)
      importSequence.current += 1
      revision.current += 1
      settingsSequence.current += 1
      activeProgress.current = null
      activeRequest.current?.abort()
    }
  }, [])

  useEffect(() => {
    let stopped = false
    let timer, controller
    async function poll() {
      const run = activeProgress.current
      controller = new AbortController()
      const timeout = setTimeout(() => controller.abort(), 4000)
      let settled = false
      try {
        const response = await fetch('/api/call/privacyStatus', {
          method: 'POST', credentials: 'same-origin', signal: controller.signal,
          headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ args: run ? [run.id] : [] }),
        })
        const body = await response.json()
        const value = body?.result
        if (!stopped && response.ok) {
          if (typeof value?.stage === 'string' && Object.hasOwn(PHASE_MESSAGES, value.stage)) setPhase(value.stage)
          if (run && activeProgress.current === run && revision.current === run.revision) {
            const timing = validPrivacyTiming(value?.timing)
            if (timing) {
              run.timing = timing
              setProgress(current => current?.id === run.id ? { ...current, timing } : current)
            }
          }
          if (['preparing', 'ready', 'failed'].includes(value?.environment)) {
            setEnvironment(value.environment)
            setInitialSetup(value.initialSetup === true)
            settled = value.environment !== 'preparing'
          }
          const nextDownload = normalizePackageDownload(value?.packageDownload)
          const stillDownloading = nextDownload?.state === 'downloading' || nextDownload?.state === 'verifying'
          if (wasDownloadingRef.current && !nextDownload) {
            wasDownloadingRef.current = false
            setPackageDownload(null)
            void refreshSettings({ silent: true })
          } else {
            wasDownloadingRef.current = stillDownloading
            setPackageDownload(nextDownload)
          }
          if (stillDownloading) settled = false
        }
      } catch { /* Status updates never interrupt the redaction request. */ }
      finally {
        clearTimeout(timeout)
        if (!stopped && (pending || isDownloadingPackage || !settled)) {
          timer = setTimeout(poll, (pending || isDownloadingPackage) ? PROGRESS_POLL_DELAY : PHASE_POLL_DELAY)
        }
      }
    }
    void poll()
    return () => { stopped = true; clearTimeout(timer); controller?.abort() }
  }, [pending, configuration?.revision, environmentPoll, isDownloadingPackage])

  useEffect(() => {
    if (!pending) return
    const timer = setInterval(() => {
      const run = activeProgress.current
      if (!run || revision.current !== run.revision) return
      setProgress(current => current?.id === run.id
        ? { ...current, browserElapsedMs: performance.now() - run.startedAt } : current)
    }, 500)
    return () => clearInterval(timer)
  }, [pending])

  async function retryEnvironment() {
    if (retryingEnvironment || pendingRef.current) return
    setRetryingEnvironment(true)
    setEnvironment('preparing')
    setPhase('idle')
    setEnvironmentPoll(value => value + 1)
    try {
      const value = await privacySettingsCall('preparePrivacyEnvironment')
      if (!mounted.current) return
      if (['preparing', 'ready', 'failed'].includes(value?.environment)) {
        setEnvironment(value.environment)
        setInitialSetup(value.initialSetup === true)
        if (typeof value.stage === 'string' && Object.hasOwn(PHASE_MESSAGES, value.stage)) setPhase(value.stage)
      }
    } catch {
      if (mounted.current) setEnvironment('failed')
    } finally {
      if (mounted.current) {
        setRetryingEnvironment(false)
        setEnvironmentPoll(value => value + 1)
      }
    }
  }

  function invalidate(message = null) {
    revision.current += 1
    staleNotice.current = message ? { key: message, error: false } : null
    setResult(null)
    setCopied(false)
    activeProgress.current = null
    setProgress(null)
    setNotice(pendingRef.current
      ? { key: '内容已更新，正在等待上一次任务结束。', error: false }
      : null)
  }

  useEffect(() => {
    const prev = previousSettingsTab.current
    previousSettingsTab.current = settingsTab
    if (prev !== null && settingsTab === null) void refreshSettings()
  }, [settingsTab])

  async function openSettings(advanced = false) {
    setExpandAdvanced(advanced)
    if (await refreshSettings() && mounted.current) setSettingsOpen(true)
  }

  async function switchToApi() {
    if (!settings || switchingBackend || pendingRef.current) return
    if (!readiness?.apiModel) {
      useStore.getState().openSettings('models')
      return
    }
    setSwitchingBackend(true)
    try {
      const value = await privacySettingsCall('savePrivacySettings', { ...settings, backend: 'api' })
      if (mounted.current && value?.status === 'ok' && value.settings) {
        settingsSaved({
          settings: value.settings,
          revision: value.revision,
          apiModel: value.apiModel || configuration?.apiModel || '',
          readiness: value.readiness || readiness,
        })
      }
    } catch {
      if (mounted.current) setNotice({ key: '无法切换模式，请在脱敏设置中手动调整。', error: true })
    } finally {
      if (mounted.current) setSwitchingBackend(false)
    }
  }

  async function startPackageDownload() {
    if (startingPackageDownload || isDownloadingPackage || pendingRef.current) return
    setStartingPackageDownload(true)
    setNotice(null)
    try {
      const value = await privacySettingsCall('downloadPrivacyPackage')
      if (!mounted.current) return
      if (value?.status === 'already_ready') {
        await refreshSettings({ silent: true })
        return
      }
      if (value?.status === 'busy') {
        setNotice({ key: '脱敏任务进行中，请完成后再下载模型包。', error: true })
        return
      }
      const next = normalizePackageDownload(value?.packageDownload)
      if (value?.status === 'ok' && next) {
        wasDownloadingRef.current = next.state === 'downloading' || next.state === 'verifying'
        setPackageDownload(next)
        setEnvironmentPoll(current => current + 1)
        return
      }
      setNotice({ key: '无法启动脱敏模型包下载，请稍后重试。', error: true })
    } catch {
      if (mounted.current) setNotice({ key: '无法启动脱敏模型包下载，请稍后重试。', error: true })
    } finally {
      if (mounted.current) setStartingPackageDownload(false)
    }
  }

  async function cancelPackageDownload() {
    wasDownloadingRef.current = false
    setPackageDownload(null)
    try {
      await privacySettingsCall('cancelPrivacyPackageDownload')
    } catch { /* Ignore cancellation transport failures. */ }
  }

  function packageRemoved(value) {
    if (!mounted.current) return
    invalidate()
    setConfiguration(value)
    setPackageDownload(null)
    wasDownloadingRef.current = false
  }

  function settingsSaved(value) {
    if (!mounted.current) return
    settingsSequence.current += 1
    importSequence.current += 1
    setImporting(false)
    invalidate()
    activeRequest.current?.abort()
    setConfiguration(value)
    setPackageDownload(value.readiness?.packageDownload ?? null)
    wasDownloadingRef.current = value.readiness?.packageDownload?.state === 'downloading'
      || value.readiness?.packageDownload?.state === 'verifying'
    setEnvironment(null)
    setSettingsLoading(false)
    setSettingsOpen(false)
  }

  function editSource(value) {
    importSequence.current += 1
    setImporting(false)
    invalidate()
    setSource(value)
  }

  function editFormat(value) {
    if (value === format) return
    importSequence.current += 1
    setImporting(false)
    invalidate()
    setFormat(value)
  }

  async function loadFile(file) {
    if (!file || !configuration || settingsLoading) return
    const sequence = ++importSequence.current
    invalidate()
    setImporting(true)
    try {
      const decoded = await readPrivacyFile(file, limit)
      if (!mounted.current || sequence !== importSequence.current) return
      setSource(decoded.text)
      setFormat(decoded.format)
    } catch (error) {
      if (mounted.current && sequence === importSequence.current) {
        setNotice({ key: error.message, values: error.values, error: true })
      }
    } finally {
      if (mounted.current && sequence === importSequence.current) setImporting(false)
    }
  }

  function importFile(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    void loadFile(file)
  }

  function onDrop(event) {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer?.files?.[0]
    if (file) void loadFile(file)
  }

  async function submit(event) {
    event?.preventDefault()
    if (pendingRef.current || !canSubmit) return
    const submittedRevision = revision.current
    const settingsRevision = configuration.revision
    const run = { id: crypto.randomUUID(), revision: submittedRevision, startedAt: performance.now(), timing: null }
    activeProgress.current = run
    setProgress({ ...run, browserElapsedMs: 0, status: 'running' })
    const controller = new AbortController()
    activeRequest.current = controller
    pendingRef.current = true
    setPhase('idle')
    setPending(true)
    setNotice(null)
    setResult(null)
    setCopied(false)
    let timedOut = false
    let finalStatus = 'failed'
    let responseReceivedAt = null
    const timeout = setTimeout(() => { timedOut = true; controller.abort() }, REQUEST_TIMEOUT)
    try {
      let value
      while (mounted.current && revision.current === submittedRevision) {
        controller.signal.throwIfAborted()
        setWaiting(false)
        const response = await fetch('/api/call/redactText', {
          method: 'POST', credentials: 'same-origin', signal: controller.signal,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ args: [{ text: source, format, revision: settingsRevision, progressId: run.id }] }),
        })
        const body = await response.json()
        if (!response.ok || !body || typeof body.result !== 'object' || !body.result) {
          throw new Error('failed')
        }
        if (!mounted.current || revision.current !== submittedRevision) return
        value = body.result
        if (value.status !== 'busy') break
        setWaiting(true)
        await new Promise(resolve => setTimeout(resolve, BUSY_RETRY_DELAY))
      }
      if (!mounted.current || revision.current !== submittedRevision) return
      responseReceivedAt = performance.now()
      const finalTiming = validPrivacyTiming(value.timing)
      if (finalTiming) run.timing = finalTiming
      if (value.status === 'settings_changed') {
        invalidate('设置已在其他窗口更新，请重新提交。')
        const refreshed = await refreshSettings()
        staleNotice.current = refreshed
          ? { key: '设置已在其他窗口更新，请重新提交。', error: false }
          : { key: '无法读取脱敏设置，请稍后重试。', error: true }
        if (mounted.current) setNotice(staleNotice.current)
        return
      }
      if (value.status === 'python_preparing') {
        setEnvironment('preparing')
        setEnvironmentPoll(current => current + 1)
        setNotice({ key: '脱敏环境仍在准备，完成后请重试。', error: false })
        return
      }
      if (value.status !== 'ok') {
        if (value.status === 'python_setup_failed') setEnvironment('failed')
        setNotice({ key: STATUS_MESSAGES[value.status] || STATUS_MESSAGES.failed, error: true })
        return
      }
      if (typeof value.text !== 'string') throw new Error('failed')
      setResult({ text: value.text, format, counts: validCounts(value.counts), revision: submittedRevision })
      finalStatus = 'ok'
    } catch {
      if (mounted.current && revision.current === submittedRevision) {
        setNotice({ key: timedOut ? STATUS_MESSAGES.timeout : STATUS_MESSAGES.failed, error: true })
      }
    } finally {
      clearTimeout(timeout)
      if (mounted.current && revision.current === submittedRevision && activeProgress.current === run) {
        activeProgress.current = null
        setProgress({
          ...run,
          browserElapsedMs: (responseReceivedAt ?? performance.now()) - run.startedAt,
          status: finalStatus,
        })
      }
      if (activeRequest.current === controller) {
        activeRequest.current = null
        pendingRef.current = false
        if (mounted.current) {
          setPending(false)
          setWaiting(false)
          if (revision.current !== submittedRevision && staleNotice.current) {
            setNotice(staleNotice.current)
          }
        }
      }
    }
  }

  const currentResult = result?.revision === revision.current ? result : null
  const currentProgress = progress?.revision === revision.current ? progress : null
  const countEntries = currentResult ? Object.entries(currentResult.counts).filter(([, n]) => n > 0) : []
  const totalRedacted = countEntries.reduce((sum, [, n]) => sum + n, 0)

  async function copyResult() {
    if (!currentResult) return
    const copiedRevision = revision.current
    try {
      await navigator.clipboard.writeText(currentResult.text)
      if (mounted.current && revision.current === copiedRevision) {
        setCopied(true)
        clearTimeout(copyTimer.current)
        copyTimer.current = setTimeout(() => { if (mounted.current) setCopied(false) }, 2000)
      }
    } catch {
      if (mounted.current && revision.current === copiedRevision) {
        setNotice({ key: '无法写入剪贴板，请直接下载结果。', error: true })
      }
    }
  }

  function downloadResult() {
    if (!currentResult) return
    const blob = new Blob([currentResult.text], { type: currentResult.format === 'md' ? 'text/markdown;charset=utf-8' : 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `redacted.${currentResult.format}`
    document.body.append(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const modeSummary = settingsLoading
    ? t('读取配置中…')
    : settings
      ? `${t(settings.backend === 'api' ? 'API 服务' : '本机离线')} · ${t(settings.pipeline === 'model_only' ? '纯模型定位' : '智能脱敏')}`
      : t('脱敏设置')

  return (
    <>
      <main className={css.page} aria-labelledby={`${inputId}-title`} inert={settingsOpen ? true : undefined}>
        <header className={css.topbar}>
          <div className={css.titleGroup}>
            <button type="button" className={css.backButton} onClick={onBack} aria-label={t('返回聊天')} title={t('返回聊天')}>
              <Icon name="chevron-left-outline" size={16} />
            </button>
            <h1 id={`${inputId}-title`}>{t('文本脱敏')}</h1>
          </div>
          <div className={css.topActions}>
            <button type="button" className={clsx(css.modePill, settings?.backend === 'api' && css.modePillApi)}
              onClick={() => openSettings(false)} disabled={settingsLoading} aria-haspopup="dialog" title={t('脱敏设置')}>
              <Icon name={settings?.backend === 'api' ? 'api-outline' : 'shield-outline'} size={14} />
              <span>{modeSummary}</span>
              <Icon name="sliders-two-outline" size={14} className={css.pillGear} />
            </button>
          </div>
        </header>

        <form className={css.workspace} onSubmit={submit}>
          {environment !== 'ready' && (
            <section className={clsx(css.banner, environment === 'failed' && css.bannerError)}
              role={environment === 'failed' ? 'alert' : 'status'} aria-live="polite">
              {environment === 'failed'
                ? <Icon name="warning-triangle-outline" size={16} className={css.bannerIcon} />
                : <span className={css.spinner} aria-hidden="true" />}
              <div className={css.bannerText}>
                <strong>{t(environment === 'failed' ? '脱敏环境准备失败' : initialSetup ? '首次使用正在准备脱敏环境' : '正在检查脱敏环境')}</strong>
                <span>{environment === 'failed'
                  ? t('请重试，或在设置的高级路径中指定已有 Python。')
                  : ['python_runtime', 'python_packages'].includes(phase)
                    ? t(PHASE_MESSAGES[phase])
                    : t(initialSetup ? '首次将自动安装独立 Python 与依赖，完成后长期复用。' : '请稍候…')}</span>
              </div>
              {environment === 'failed' && (
                <Button size="sm" variant="outline" disabled={retryingEnvironment || pending} onClick={retryEnvironment}>
                  {retryingEnvironment ? t('重试中…') : t('重试')}
                </Button>
              )}
            </section>
          )}

          {environment === 'ready' && missingPrereq === 'package_missing' && isDownloadingPackage && (
            <section className={css.packageBanner} role="status" aria-live="polite">
              <div className={css.packageBannerHead}>
                <div className={css.packageBannerMain}>
                  <span className={css.spinner} aria-hidden="true" />
                  <div className={css.bannerText}>
                    <strong>
                      {t(packageDownload.state === 'verifying'
                        ? (packageDownload.source === 'cache' ? '正在校验并复用本地缓存模型包' : '正在校验脱敏模型包完整性')
                        : '正在从魔搭下载脱敏模型包')}
                    </strong>
                    <span className={css.packageMeta}>
                      {packageDownload.total > 0
                        ? `${Math.min(100, Math.round((packageDownload.received / packageDownload.total) * 100))}% · ${formatBytesMB(packageDownload.received)} / ${formatBytesMB(packageDownload.total)}`
                        : t('准备中…')}
                      {packageDownload.currentFile
                        ? ` · ${packageDownload.currentFile} (${packageDownload.fileIndex}/${packageDownload.fileCount})`
                        : ''}
                    </span>
                  </div>
                </div>
                <div className={css.setupActions}>
                  <Button size="sm" variant="outline" onClick={cancelPackageDownload}>{t('取消')}</Button>
                </div>
              </div>
              <div className={css.progressTrack} aria-hidden="true">
                <div
                  className={css.progressFill}
                  style={{ width: `${packageDownload.total > 0 ? Math.min(100, Math.round((packageDownload.received / packageDownload.total) * 100)) : 0}%` }}
                />
              </div>
            </section>
          )}

          {environment === 'ready' && missingPrereq === 'package_missing' && !isDownloadingPackage && (
            <section className={clsx(css.setupBanner, packageDownload?.state === 'failed' && css.bannerError)}
              role={packageDownload?.state === 'failed' ? 'alert' : 'status'}>
              <Icon
                name={packageDownload?.state === 'failed' ? 'warning-triangle-outline' : 'info-outline'}
                size={16}
                className={packageDownload?.state === 'failed' ? css.bannerIcon : css.setupIcon}
              />
              <div className={css.bannerText}>
                <strong>
                  {t(packageDownload?.state === 'failed'
                    ? '脱敏模型包下载未完成'
                    : readiness?.packageReusable
                      ? '检测到本机魔搭脱敏模型包缓存'
                      : '还差一步：下载脱敏模型包')}
                </strong>
                <span>
                  {packageDownload?.state === 'failed'
                    ? t('§0（已下载部分已保留，可断点续传）', packageDownload.error || t('网络连接中断'))
                    : readiness?.packageReusable
                      ? t('已就绪本机 1.7B 基座；可直接校验并复用本地缓存中的配对 LoRA 与定位头，无需重新下载。')
                      : t('已就绪本机 1.7B 基座；从魔搭下载配对 LoRA 与定位头（约 §0），校验完成后即可离线使用。', formatBytesMB(readiness?.packageTotalBytes || 140247697))}
                </span>
              </div>
              <div className={css.setupActions}>
                <Button size="sm" variant="primary" disabled={startingPackageDownload || pending} onClick={startPackageDownload}>
                  {startingPackageDownload
                    ? t('准备中…')
                    : packageDownload?.state === 'failed'
                      ? t('重试下载')
                      : readiness?.packageReusable
                        ? t('一键复用缓存')
                        : t('下载模型包')}
                </Button>
                <Button size="sm" variant="outline" onClick={() => openSettings(true)}>{t('手动指定目录')}</Button>
                <Button size="sm" variant="ghost" disabled={switchingBackend} onClick={switchToApi}>
                  {readiness?.apiModel ? t('切至 API 模式') : t('改用 API')}
                </Button>
              </div>
            </section>
          )}

          {environment === 'ready' && missingPrereq && missingPrereq !== 'package_missing' && (
            <section className={css.setupBanner} role="status">
              <Icon name="info-outline" size={16} className={css.setupIcon} />
              <div className={css.bannerText}>
                <strong>{t(missingPrereq === 'base_missing'
                  ? '本机离线脱敏需先准备 1.7B 模型'
                  : '尚未启用 API 模型服务')}</strong>
                <span>{t(missingPrereq === 'base_missing'
                  ? '在「设置 → 模型」下载或导入 Spark-X2.6-1.7B，或改用 API 服务。'
                  : '请在「设置 → 模型」启用一个 OpenAI 兼容服务后即可开始脱敏。')}</span>
              </div>
              <div className={css.setupActions}>
                <Button size="sm" variant="outline" onClick={() => useStore.getState().openSettings('models')}>{t('前往模型设置')}</Button>
                {settings?.backend === 'local' && (
                  <Button size="sm" variant="ghost" disabled={switchingBackend} onClick={switchToApi}>
                    {readiness?.apiModel ? t('切至 API 模式') : t('改用 API')}
                  </Button>
                )}
              </div>
            </section>
          )}

          {environment === 'ready' && !missingPrereq && missingRuntime && (
            <section className={css.setupBanner} role="status">
              <Icon name="info-outline" size={16} className={css.setupIcon} />
              <div className={css.bannerText}>
                <strong>{t('本机离线脱敏还需平台原生运行时')}</strong>
                <span>{t('1.7B 基座与脱敏模型包已就绪；请在设置中指定预编译原生运行时目录，或先切至 API 模式。')}</span>
              </div>
              <div className={css.setupActions}>
                <Button size="sm" variant="outline" onClick={() => openSettings(true)}>{t('指定运行时目录')}</Button>
                <Button size="sm" variant="ghost" disabled={switchingBackend} onClick={switchToApi}>
                  {readiness?.apiModel ? t('切至 API 模式') : t('改用 API')}
                </Button>
              </div>
            </section>
          )}

          {settings?.backend === 'api' && !missingPrereq && (
            <div className={css.apiBanner} role="note">
              <Icon name="info-outline" size={14} />
              <span>{t('当前使用 API 模型 §0，原文将发送至该服务处理。', configuration?.apiModel || '')}</span>
            </div>
          )}

          <div className={css.panes}>
            <section className={clsx(css.pane, dragging && css.paneDragging)}
              onDragOver={event => { event.preventDefault(); if (!dragging) setDragging(true) }}
              onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
              onDrop={onDrop}>
              <div className={css.paneHead}>
                <div className={css.paneTitle}>
                  <label htmlFor={inputId}>{t('原文')}</label>
                  <span className={clsx(css.counter, tooLong && css.overLimit)} aria-live="polite">
                    {characters.toLocaleString()} / {limit.toLocaleString()}
                  </span>
                </div>
                <div className={css.paneControls}>
                  <div className={css.segment} role="radiogroup" aria-label={t('文本格式')}>
                    <button type="button" role="radio" aria-checked={format === 'txt'}
                      className={clsx(css.segmentItem, format === 'txt' && css.segmentActive)}
                      onClick={() => editFormat('txt')}>{t('纯文本')}</button>
                    <button type="button" role="radio" aria-checked={format === 'md'}
                      className={clsx(css.segmentItem, format === 'md' && css.segmentActive)}
                      onClick={() => editFormat('md')}>Markdown</button>
                  </div>
                  <input ref={inputFile} type="file" accept=".txt,.md" className={css.fileInput} tabIndex={-1}
                    disabled={!configuration || settingsLoading} onChange={importFile} aria-label={t('导入文件')} />
                  <Button size="sm" variant="ghost" icon={<Icon name="upload-outline" size={14} />}
                    disabled={importing || !configuration || settingsLoading} onClick={() => inputFile.current?.click()}>
                    {importing ? t('读取中…') : t('导入')}
                  </Button>
                  {source.length === 0 ? (
                    <Button size="sm" variant="ghost" onClick={() => { editFormat('txt'); editSource(SAMPLE_TEXT) }}>
                      {t('示例')}
                    </Button>
                  ) : (
                    <Button size="sm" variant="ghost" icon={<Icon name="trash-outline" size={14} />}
                      aria-label={t('清空')} title={t('清空')} onClick={() => editSource('')} />
                  )}
                </div>
              </div>

              <div className={css.editorWrap}>
                <textarea id={inputId} value={source} onChange={event => editSource(event.target.value)}
                  onKeyDown={event => { if ((event.metaKey || event.ctrlKey) && event.key === 'Enter' && canSubmit) void submit() }}
                  placeholder={t('粘贴文本，或拖入 .txt / .md 文件…')} spellCheck={false} autoComplete="off"
                  autoCorrect="off" autoCapitalize="off" aria-invalid={tooLong || undefined} />
                {dragging && (
                  <div className={css.dropOverlay} aria-hidden="true">
                    <Icon name="upload-outline" size={20} />
                    <span>{t('松开即可导入 .txt / .md')}</span>
                  </div>
                )}
              </div>

              <div className={css.paneFoot}>
                <span className={clsx(css.footHint, tooLong && css.errorText)} role={tooLong ? 'alert' : undefined}>
                  {tooLong
                    ? t('已超出 §0 字上限，请分段处理。', limit.toLocaleString())
                    : t('仅暂存于当前页面，不写入本地记录')}
                </span>
                <Button type="submit" variant="primary" size="md" disabled={!canSubmit} className={css.submitButton}>
                  {pending && <span className={css.spinner} aria-hidden="true" />}
                  {pending ? t('脱敏中…') : t('开始脱敏')}
                </Button>
              </div>
            </section>

            <section className={css.pane} aria-busy={pending}>
              <div className={css.paneHead}>
                <div className={css.paneTitle}>
                  <label htmlFor={outputId}>{t('脱敏结果')}</label>
                  {currentResult && (
                    <span className={css.resultTag}>
                      {totalRedacted > 0 ? t('已遮盖 §0 处', totalRedacted.toLocaleString()) : t('未检出敏感项')}
                    </span>
                  )}
                </div>
                <div className={css.paneControls}>
                  <Button size="sm" variant="ghost"
                    icon={<Icon name={copied ? 'check-outline' : 'copy-outline'} size={14} />}
                    disabled={!currentResult} onClick={copyResult}>
                    {copied ? t('已复制') : t('复制')}
                  </Button>
                  <Button size="sm" variant="ghost" icon={<Icon name="download-outline" size={14} />}
                    disabled={!currentResult} onClick={downloadResult}>
                    {t('下载')}
                  </Button>
                </div>
              </div>

              <div className={css.editorWrap}>
                <textarea id={outputId} value={currentResult?.text ?? ''} readOnly spellCheck={false}
                  placeholder={t('脱敏结果将显示在这里。')} />
              </div>

              <div className={css.paneFoot}>
                {countEntries.length > 0 ? (
                  <div className={css.tagList} aria-label={t('已遮盖分类')}>
                    {countEntries.map(([label, count]) => (
                      <span key={label} className={css.countChip}>
                        {t(CATEGORY_LABELS[label] || label)} <b>{count}</b>
                      </span>
                    ))}
                  </div>
                ) : (
                  <span className={css.footHint}>
                    {currentResult ? t('请核对脱敏结果后再使用。') : t('支持导出与原文一致的格式')}
                  </span>
                )}
              </div>
            </section>
          </div>

          {notice && (
            <div className={clsx(css.notice, notice.error && css.noticeError)} role={notice.error ? 'alert' : 'status'}>
              <Icon name={notice.error ? 'warning-triangle-outline' : 'info-outline'} size={14} />
              <span>{t(notice.key, ...(notice.values || []))}</span>
            </div>
          )}

          <PrivacyProgress progress={currentProgress} waiting={waiting} phaseMessage={t(PHASE_MESSAGES[phase] || PHASE_MESSAGES.idle)} />
        </form>
      </main>
      {settingsOpen && (
        <PrivacySettings
          settings={settings}
          apiModel={configuration?.apiModel}
          readiness={readiness}
          packageDownload={packageDownload}
          onStartPackageDownload={startPackageDownload}
          onCancelPackageDownload={cancelPackageDownload}
          onPackageRemoved={packageRemoved}
          expandAdvanced={expandAdvanced}
          loading={settingsLoading}
          onClose={() => { setSettingsOpen(false); setExpandAdvanced(false) }}
          onSaved={settingsSaved}
        />
      )}
    </>
  )
}

export default PrivacyPage
