import { useId, useState } from 'react'
import clsx from 'clsx'
import { useTranslation } from '../../i18n.js'
import { Button, Modal } from '../../ui/primitives.jsx'
import { Icon } from '../../ui/Icon.jsx'
import { useStore } from '../../store.js'
import { privacyTextLimit } from '../../../shared/privacy.js'
import css from './PrivacyPage.module.css'

export const DEFAULT_PRIVACY_SETTINGS = {
  backend: 'local', pipeline: 'harness', python: '', baseModel: '', modelPackage: '',
  tokenizerPath: '', runtime: '', device: 'auto',
}

export function normalizePrivacySettings(value) {
  const input = value && typeof value === 'object' ? value : {}
  return Object.fromEntries(Object.entries(DEFAULT_PRIVACY_SETTINGS).map(([key, fallback]) => {
    if (key === 'backend') return [key, input[key] === 'api' ? 'api' : 'local']
    if (key === 'pipeline') return [key, input[key] === 'model_only' ? 'model_only' : 'harness']
    if (key === 'device') return [key, input[key] === 'cpu' ? 'cpu' : 'auto']
    return [key, typeof input[key] === 'string' ? input[key] : fallback]
  }))
}

export async function privacySettingsCall(method, ...args) {
  const response = await fetch(`/api/call/${method}`, {
    method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ args }),
  })
  const body = await response.json()
  if (!response.ok || !body || !Object.hasOwn(body, 'result')) throw new Error('settings_request_failed')
  return body.result
}

export function formatBytesMB(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB'
  const mb = bytes / (1024 * 1024)
  return `${mb >= 100 ? Math.round(mb) : mb.toFixed(1)} MB`
}

export function normalizePackageDownload(value) {
  if (!value || typeof value !== 'object') return null
  if (!['downloading', 'verifying', 'failed'].includes(value.state)) return null
  return {
    state: value.state,
    received: Number.isFinite(value.received) ? value.received : 0,
    total: Number.isFinite(value.total) ? value.total : 0,
    currentFile: typeof value.currentFile === 'string' ? value.currentFile : '',
    fileIndex: Number.isSafeInteger(value.fileIndex) ? value.fileIndex : 0,
    fileCount: Number.isSafeInteger(value.fileCount) ? value.fileCount : 0,
    source: value.source === 'cache' ? 'cache' : 'modelscope',
    error: typeof value.error === 'string' ? value.error : '',
  }
}

function normalizeReadiness(value) {
  const input = value && typeof value === 'object' ? value : {}
  return {
    baseModel: input.baseModel === true,
    modelPackage: input.modelPackage === true,
    nativeRuntime: input.nativeRuntime === true,
    apiModel: input.apiModel === true,
    defaultPackageDir: typeof input.defaultPackageDir === 'string' ? input.defaultPackageDir : '',
    packageManaged: input.packageManaged === true,
    packageReusable: input.packageReusable === true,
    packageTotalBytes: Number.isFinite(input.packageTotalBytes) ? input.packageTotalBytes : 0,
    packageDownload: normalizePackageDownload(input.packageDownload),
  }
}

export async function readPrivacySettings() {
  const value = await privacySettingsCall('readPrivacySettings')
  if (!value?.settings || value.revision == null) throw new Error('settings_request_failed')
  return {
    settings: normalizePrivacySettings(value.settings),
    revision: value.revision,
    apiModel: typeof value.apiModel === 'string' ? value.apiModel : '',
    readiness: normalizeReadiness(value.readiness),
  }
}

const SAVE_MESSAGES = {
  busy: '脱敏任务进行中，请完成后再保存。',
  invalid_config: '配置无效，请检查所选选项与路径。',
  failed: '保存失败，请稍后重试。',
}

export function PrivacySettings({
  settings,
  apiModel,
  readiness,
  packageDownload = null,
  onStartPackageDownload,
  onCancelPackageDownload,
  onPackageRemoved,
  expandAdvanced = false,
  loading,
  onClose,
  onSaved,
}) {
  const t = useTranslation()
  const formId = useId()
  const [draft, setDraft] = useState(() => normalizePrivacySettings(settings))
  const [saving, setSaving] = useState(false)
  const [removingPackage, setRemovingPackage] = useState(false)
  const [picking, setPicking] = useState(null)
  const [error, setError] = useState(null)
  const edit = (key, value) => { setDraft(current => ({ ...current, [key]: value })); setError(null) }
  const close = () => { if (!saving && !picking && !removingPackage) onClose() }

  const activeDownload = packageDownload ?? readiness?.packageDownload ?? null
  const downloadingPackage = activeDownload?.state === 'downloading' || activeDownload?.state === 'verifying'
  const downloadPercent = activeDownload?.total > 0
    ? Math.min(100, Math.round((activeDownload.received / activeDownload.total) * 100))
    : 0
  const localReady = readiness?.baseModel && readiness?.modelPackage && readiness?.nativeRuntime
  const localBadge = localReady
    ? t('已就绪')
    : !readiness?.baseModel
      ? t('缺 1.7B 模型')
      : !readiness?.modelPackage
        ? (downloadingPackage ? t('下载中') : t('缺脱敏模型包'))
        : t('缺原生运行时')
  const apiBadge = readiness?.apiModel ? t('已就绪') : t('待配置')

  async function removeManagedPackage() {
    if (removingPackage || saving || downloadingPackage) return
    setRemovingPackage(true)
    setError(null)
    try {
      const value = await privacySettingsCall('removePrivacyPackage')
      if (value?.status !== 'ok') {
        setError(value?.status === 'busy' ? SAVE_MESSAGES.busy : '删除脱敏模型包失败，请稍后重试。')
        return
      }
      onPackageRemoved?.({
        settings: normalizePrivacySettings(value.settings ?? settings),
        revision: value.revision,
        apiModel: typeof value.apiModel === 'string' ? value.apiModel : (apiModel || ''),
        readiness: normalizeReadiness(value.readiness ?? readiness),
      })
    } catch {
      setError('删除脱敏模型包失败，请稍后重试。')
    } finally {
      setRemovingPackage(false)
    }
  }

  async function pickPath(key, label, mode, extensions) {
    if (picking) return
    setPicking(key)
    setError(null)
    try {
      const value = await privacySettingsCall('pickPath', { mode, title: t(label), ...(extensions ? { extensions } : {}) })
      if (typeof value === 'string' && value) edit(key, value)
    } catch { setError('无法打开系统选择窗口，请直接填写路径。') }
    finally { setPicking(null) }
  }

  async function save(event) {
    event.preventDefault()
    if (saving || loading || picking) return
    setSaving(true)
    setError(null)
    try {
      const value = await privacySettingsCall('savePrivacySettings', normalizePrivacySettings(draft))
      if (value?.status !== 'ok' || !value.settings || value.revision == null) {
        setError(SAVE_MESSAGES[value?.status] || SAVE_MESSAGES.failed)
        return
      }
      onSaved({
        settings: normalizePrivacySettings(value.settings),
        revision: value.revision,
        apiModel: typeof value.apiModel === 'string' ? value.apiModel : (apiModel || ''),
        readiness: normalizeReadiness(value.readiness ?? readiness),
      })
    } catch {
      setError(SAVE_MESSAGES.failed)
    } finally { setSaving(false) }
  }

  const field = (key, label, hint, mode, extensions) => (
    <div className={css.settingsField}>
      <label htmlFor={`${formId}-${key}`}>{t(label)}</label>
      <div className={css.pathInput}>
        <input id={`${formId}-${key}`} value={draft[key]} onChange={event => edit(key, event.target.value)}
          placeholder={t('默认自动识别')} autoComplete="off" spellCheck={false} />
        {mode && (
          <Button size="sm" variant="outline" disabled={Boolean(picking)}
            aria-label={t('选择 §0', t(label))} onClick={() => pickPath(key, label, mode, extensions)}>
            {picking === key ? t('选择中…') : t('选择…')}
          </Button>
        )}
      </div>
      {hint && <small>{hint}</small>}
    </div>
  )

  return (
    <Modal open onClose={close} title={t('脱敏设置')} className={css.settingsDialog} contentClassName={css.settingsContent}
      footer={<>
        <Button variant="outline" disabled={saving || Boolean(picking)} onClick={close}>{t('取消')}</Button>
        <Button type="submit" form={formId} variant="primary" disabled={loading || saving || Boolean(picking)}>
          {saving ? t('保存中…') : t('保存')}
        </Button>
      </>}>
      <form id={formId} onSubmit={save} className={css.settingsForm}>
        <fieldset disabled={loading || saving || Boolean(picking)}>
          <div className={css.settingsGroup}>
            <span className={css.groupLabel}>{t('运行方式')}</span>
            <div className={css.choiceGrid} role="radiogroup" aria-label={t('运行方式')}>
              <button type="button" role="radio" aria-checked={draft.backend === 'local'}
                className={clsx(css.choiceCard, draft.backend === 'local' && css.choiceCardActive)}
                onClick={() => edit('backend', 'local')}>
                <div className={css.choiceHead}>
                  <Icon name="shield-outline" size={15} />
                  <strong>{t('本机离线')}</strong>
                  <em className={localReady ? css.badgeReady : css.badgeWarn}>{localBadge}</em>
                </div>
                <span>{t('复用本机 1.7B 权重 + 脱敏 LoRA 模型包，数据不离端')}</span>
              </button>
              <button type="button" role="radio" aria-checked={draft.backend === 'api'}
                className={clsx(css.choiceCard, draft.backend === 'api' && css.choiceCardActive)}
                onClick={() => edit('backend', 'api')}>
                <div className={css.choiceHead}>
                  <Icon name="api-outline" size={15} />
                  <strong>{t('API 服务')}</strong>
                  <em className={readiness?.apiModel ? css.badgeReady : css.badgeWarn}>{apiBadge}</em>
                </div>
                <span>{t('原文发送至全局已配置的模型服务')}</span>
              </button>
            </div>
          </div>

          <div className={css.settingsGroup}>
            <span className={css.groupLabel}>{t('脱敏模式')}</span>
            <div className={css.choiceGrid} role="radiogroup" aria-label={t('脱敏模式')}>
              <button type="button" role="radio" aria-checked={draft.pipeline === 'harness'}
                className={clsx(css.choiceCard, draft.pipeline === 'harness' && css.choiceCardActive)}
                onClick={() => edit('pipeline', 'harness')}>
                <div className={css.choiceHead}>
                  <strong>{t('智能脱敏')}</strong>
                  <em>{t('推荐')}</em>
                </div>
                <span>{t('模型 + 规则协同，单次最多 §0 字', privacyTextLimit('harness').toLocaleString())}</span>
              </button>
              <button type="button" role="radio" aria-checked={draft.pipeline === 'model_only'}
                className={clsx(css.choiceCard, draft.pipeline === 'model_only' && css.choiceCardActive)}
                onClick={() => edit('pipeline', 'model_only')}>
                <div className={css.choiceHead}>
                  <strong>{t('纯模型定位')}</strong>
                </div>
                <span>{t('仅按模型跨度替换，单次最多 §0 字', privacyTextLimit('model_only').toLocaleString())}</span>
              </button>
            </div>
          </div>

          {draft.backend === 'local' ? (
            <>
              <div className={css.settingsRow}>
                <div className={css.rowText}>
                  <span>{t('脱敏模型包')}</span>
                  <small>
                    {downloadingPackage
                      ? (activeDownload.state === 'verifying'
                        ? t('正在校验完整性…')
                        : t('正在从魔搭下载 · §0%（§1 / §2）', String(downloadPercent), formatBytesMB(activeDownload.received), formatBytesMB(activeDownload.total)))
                      : activeDownload?.state === 'failed'
                        ? t('下载失败：§0', activeDownload.error || t('请重试'))
                        : draft.modelPackage
                          ? t('已使用自定义目录')
                          : readiness?.packageManaged
                            ? t('已就绪（Spark-X2.6-1.7B 配对 LoRA 与定位头）')
                            : readiness?.packageReusable
                              ? t('检测到本机魔搭缓存，可直接校验复用')
                              : t('来自魔搭社区，约 §0，支持断点续传', formatBytesMB(readiness?.packageTotalBytes || 140247697))}
                  </small>
                </div>
                <div className={css.rowActions}>
                  {downloadingPackage ? (
                    <Button size="sm" variant="outline" onClick={() => onCancelPackageDownload?.()}>
                      {t('取消')}
                    </Button>
                  ) : !draft.modelPackage && readiness?.packageManaged ? (
                    <Button size="sm" variant="ghost" disabled={removingPackage} onClick={removeManagedPackage}>
                      {removingPackage ? t('删除中…') : t('删除')}
                    </Button>
                  ) : !draft.modelPackage ? (
                    <Button size="sm" variant="outline" onClick={() => onStartPackageDownload?.()}>
                      {activeDownload?.state === 'failed'
                        ? t('重试下载')
                        : readiness?.packageReusable
                          ? t('复用缓存')
                          : t('下载模型包')}
                    </Button>
                  ) : null}
                </div>
              </div>

              <div className={css.settingsRow}>
                <div className={css.rowText}>
                  <span>{t('推理设备')}</span>
                  <small>{t('自动优先使用显卡加速，也可固定为 CPU')}</small>
                </div>
                <div className={css.segment} role="radiogroup" aria-label={t('推理设备')}>
                  <button type="button" role="radio" aria-checked={draft.device === 'auto'}
                    className={clsx(css.segmentItem, draft.device === 'auto' && css.segmentActive)}
                    onClick={() => edit('device', 'auto')}>{t('自动')}</button>
                  <button type="button" role="radio" aria-checked={draft.device === 'cpu'}
                    className={clsx(css.segmentItem, draft.device === 'cpu' && css.segmentActive)}
                    onClick={() => edit('device', 'cpu')}>CPU</button>
                </div>
              </div>
            </>
          ) : (
            <div className={css.apiRow}>
              <div className={css.rowText}>
                <span>{t('当前服务模型')}</span>
                <strong>{apiModel || t('尚未配置')}</strong>
              </div>
              <Button size="sm" variant="outline" onClick={() => { close(); useStore.getState().openSettings('models') }}>
                {t('模型设置')}
              </Button>
            </div>
          )}

          <details className={css.advanced} open={expandAdvanced || undefined}>
            <summary>{t('高级路径配置')}</summary>
            <div className={css.advancedFields}>
              {field('python', 'Python 解释器', t('留空自动准备独立环境。'))}
              {draft.backend === 'local' && <>
                {field('baseModel', '基座 GGUF 文件', t('留空复用本机 Spark-X2.6-1.7B。'), 'file', ['gguf'])}
                {field('modelPackage', '脱敏模型包目录', readiness?.defaultPackageDir
                  ? t('留空自动使用下载至 §0 的配对模型包，也可手动指定本地目录。', readiness.defaultPackageDir)
                  : t('留空自动使用魔搭下载的配对模型包，也可手动指定本地目录。'), 'directory')}
                {field('tokenizerPath', '分词文件目录', t('留空自动匹配基座分词文件。'), 'directory')}
                {field('runtime', '原生运行时目录', t('留空使用应用内置运行时。'), 'directory')}
              </>}
            </div>
          </details>
        </fieldset>
        {loading && <p className={css.dialogStatus} role="status">{t('读取配置中…')}</p>}
        {error && <p className={css.dialogError} role="alert">{t(error)}</p>}
      </form>
    </Modal>
  )
}
