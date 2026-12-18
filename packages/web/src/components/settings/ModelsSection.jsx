import { inferenceLayouts } from '@sparkaceharness/core/local-model'
import { useNotice, useTranslation } from '../../i18n.js'
import { useEffect, useId, useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Button } from '../../ui/primitives.jsx'
import { Card, Fold, Row, Section, Status } from './parts.jsx'
import { ConfirmDialog, Field, MoreActions, Switch, button, inputClass } from '../forms.jsx'
import models from '../../ui/ModelsSection.module.css'

const gb = bytes => `${(bytes / 1024 ** 3).toFixed(2)} GB`
const RUNTIME = { loading: '加载中', ready: '运行中', stopped: '未运行' }
const KV_LAYOUT = { token32: 'token32 V8', q8: 'Q8', default: '运行时默认' }
const CONTEXT_PRESETS = [8, 16, 32, 64, 128, 256]
const OUTPUT_PRESETS = [1, 2, 4, 8, 16, 32]
// Fields that take 'auto' as well as a count.
const AUTO_FIELDS = ['gpuLayers', 'threads']

/** Turns typed text into the settings value: a number, 'auto' where allowed, or the device id as typed. */
function parseField(key, raw) {
  if (key === 'device') return raw.trim()
  const text = raw.trim()
  if (AUTO_FIELDS.includes(key) && text === 'auto') return 'auto'
  return /^\d+$/.test(text) ? Number(text) : text
}

function TokenLimitField({ label, value, onChange, presets, below }) {
  const t = useTranslation()
  const id = useId()
  const invalidNumber = value !== '' && (!Number.isSafeInteger(value) || value <= 0)
  const exceedsContext = Number.isSafeInteger(value) && Number.isSafeInteger(below) && below > 0 && value >= below
  const error = invalidNumber ? t('请输入正整数') : exceedsContext ? t('单次输出上限必须小于上下文窗口') : null
  return (
    <div className={models.field}>
      <label className={models.fieldLabel} htmlFor={id}>{label}</label>
      <div className={models.tokenControl}>
        <input id={id} className={inputClass} inputMode="numeric" value={value} placeholder={t('输入 token 数')}
          aria-invalid={error ? true : undefined} aria-describedby={error ? `${id}-error` : undefined}
          onChange={event => onChange(parseField('tokens', event.target.value))} />
        <select className={clsx(inputClass, models.selectInput, models.tokenPresets)} aria-label={t('§0预设', label)}
          value="" onChange={event => onChange(Number(event.target.value))}>
          <option value="" disabled>{t('预设')}</option>
          {presets.map(size => {
            const tokens = size * 1024
            return <option key={tokens} value={tokens} disabled={below > 0 && tokens >= below}>{size}K</option>
          })}
        </select>
      </div>
      {error && <p id={`${id}-error`} className={models.error}>{error}</p>}
    </div>
  )
}

function TokenLimits({ values, onChange }) {
  const t = useTranslation()
  return (
    <div className={models.fieldPair}>
      <TokenLimitField label={t('上下文窗口')} value={values.contextWindow}
        presets={CONTEXT_PRESETS} onChange={value => onChange('contextWindow', value)} />
      <TokenLimitField label={t('单次输出上限')} value={values.outputTokenLimit}
        presets={OUTPUT_PRESETS} below={values.contextWindow} onChange={value => onChange('outputTokenLimit', value)} />
    </div>
  )
}

/** Context, output limit and the hardware fields of one model, as llama-server runs it. */
function ModelSettings({ model, devices, onDone }) {
  const t = useTranslation()
  const { api, guard, refreshModels } = useStore.getState()
  const [draft, setDraft] = useState(() => ({ ...(model.settings ?? model.recommended) }))
  const [hardware, setHardware] = useState(false)
  const setValue = (key, value) => setDraft(current => ({
    ...current, [key]: value, ...(key === 'device' && value === 'none' && { gpuLayers: 0 }),
  }))
  const set = key => event => setValue(key, parseField(key, event.target.value))
  const number = (key, label) => <Field label={label}><input className={inputClass} inputMode="numeric" value={draft[key]} onChange={set(key)} /></Field>
  const save = () => guard(async () => { await api('configureModel', model.id, draft); await refreshModels(); onDone() })
  const deviceName = draft.device === 'none' ? 'CPU' : devices?.find(device => device.id === draft.device)?.name ?? draft.device
  const autoLayout = devices && inferenceLayouts(model, { ...draft, kvCache: 'auto' }, devices).layouts[0]
  return (
    <div className={models.editor}>
      <TokenLimits values={draft} onChange={setValue} />
      {!model.settings && model.draftStatus && <div className={models.accelerationControl}>
        <span>{t("生成加速")}</span>
        <Switch checked={draft.generationAcceleration !== false} label={t("生成加速")} onChange={value => setValue('generationAcceleration', value)} />
      </div>}
      <Fold title={t("硬件与运行")} meta={t("§0 · §1 · 空闲 §2 秒卸载", deviceName, draft.threads === 'auto' ? t("自动线程") : t("§0 线程", draft.threads), draft.idleSeconds)} open={hardware} onToggle={setHardware}>
        <div className={models.fieldPair}>
          <Field label={t("推理设备")}>
            <select className={clsx(inputClass, models.selectInput)} value={draft.device} onChange={set('device')}>
              <option value="none">CPU</option>
              {devices?.map(device => <option key={device.id} value={device.id}>{device.name}（{device.id}）</option>)}
              {draft.device !== 'none' && !devices?.some(device => device.id === draft.device) && <option value={draft.device}>{draft.device}</option>}
            </select>
          </Field>
          <Field label={t("GPU 卸载层数（auto 或层数）")}><input className={inputClass} value={draft.gpuLayers} disabled={draft.device === 'none'} onChange={set('gpuLayers')} /></Field>
          <Field label={t("KV 缓存布局")}>
            <select className={clsx(inputClass, models.selectInput)} value={draft.kvCache ?? 'auto'} onChange={event => setValue('kvCache', event.target.value)}>
              <option value="auto">{autoLayout ? t("自动（优先 §0）", t(KV_LAYOUT[autoLayout])) : t("自动")}</option>
              <option value="f16">FP16</option>
              <option value="q8">Q8</option>
              <option value="token32">token32 V8</option>
            </select>
          </Field>
          <Field label={t("CPU 线程（auto 或个数）")}><input className={inputClass} value={draft.threads} onChange={set('threads')} /></Field>
          {number('idleSeconds', t("空闲卸载（秒）"))}
        </div>
      </Fold>
      <div className={models.editorActions}>
        <Button variant="ghost" size="sm" onClick={() => setDraft(current => ({ ...model.recommended, ...(current.generationAcceleration !== undefined && { generationAcceleration: current.generationAcceleration }) }))}>{t("恢复推荐值")}</Button>
        <Button variant="outline" size="sm" onClick={onDone}>{t("取消")}</Button>
        <Button variant="primary" size="sm" onClick={save}>{model.settings ? t("保存") : t("保存并启用")}</Button>
      </div>
    </div>
  )
}

function facts(model, devices, t, notice) {
  const settings = model.settings
  if (model.downloading) {
    const pct = Math.min(100, Math.floor((model.downloaded / model.files[0].size) * 100))
    return model.importing ? t("正在校验本机文件 §0%", pct) : t("下载中 §0 / §1 · §2%", gb(model.downloaded), gb(model.files[0].size), pct)
  }
  if (!model.installed && model.reusable) return t("本机已有该模型文件，可直接使用")
  if (!model.installed && model.downloaded > 0) return t("已暂停 · §0 / §1", gb(model.downloaded), gb(model.files[0].size))
  if (!settings) return model.installed ? t("已下载，启用后即可使用") : notice(model.description)
  const device = settings.device === 'none' ? 'CPU' : devices?.find(item => item.id === settings.device)?.name ?? settings.device
  return t("§0 · 上下文 §1 · 单次输出 §2 · 空闲 §3 秒卸载", device, settings.contextWindow.toLocaleString(), settings.outputTokenLimit.toLocaleString(), settings.idleSeconds)
}

function LocalModel({ model, current, runtime, devices }) {
  const t = useTranslation(), notice = useNotice()
  const { api, guard, pick, refreshModels, updateSettings } = useStore.getState()
  const [editing, setEditing] = useState(false), [removing, setRemoving] = useState(false)
  const [savingAcceleration, setSavingAcceleration] = useState(false)
  const call = (method, ...args) => guard(async () => { await api(method, ...args); await refreshModels() })
  const setAcceleration = async value => {
    setSavingAcceleration(true)
    try { await call('configureModel', model.id, { ...model.settings, generationAcceleration: value }) }
    finally { setSavingAcceleration(false) }
  }
  const running = runtime?.status ?? 'stopped'
  const activeLayout = running === 'ready' ? KV_LAYOUT[runtime.layout] : null
  const pct = Math.min(100, Math.floor((model.downloaded / model.files[0].size) * 100))
  const canFetch = !model.installed && !model.downloading
  const draft = model.draftStatus
  const draftPct = draft?.phase === 'downloading' ? Math.min(100, Math.floor((draft.received / draft.total) * 100)) : null
  const status = current ? <Status tone="ok">{running === 'ready' ? t("正在使用 · 运行中") : running === 'loading' ? t("正在使用 · 加载中") : t("正在使用")}</Status>
    : model.settings ? <Status>{t("已启用")}</Status> : model.installed ? <Status>{t("已下载")}</Status> : null
  const more = [
    ...(canFetch ? [{ label: t("从本机文件导入…"), icon: 'upload-outline', onSelect: () => guard(async () => { const file = await pick({ mode: 'file', title: t("选择 §0 的 GGUF 文件", model.name), extensions: ['gguf'] }); if (file) await call('importModel', model.id, file) }) }] : []),
    ...(model.settings && !current ? [{ label: t("停用（保留文件）"), icon: 'archive-outline', onSelect: () => call('disableModel', model.id) }] : []),
    ...(model.installed || model.downloaded > 0 ? [{ label: t("删除模型文件"), icon: 'trash-outline', onSelect: () => setRemoving(true) }] : []),
  ]
  return (
    <Card name={model.name} tags={[gb(model.files[0].size)]} status={status} open={editing}
      actions={!editing && <>
        {model.downloading && <Button variant="outline" size="sm" onClick={() => call('cancelDownload', model.id)}>{model.importing ? t("取消") : t("暂停")}</Button>}
        {canFetch && model.reusable && <Button variant="primary" size="sm" title={model.reusable} onClick={() => call('reuseModel', model.id)}>{t("使用本机文件")}</Button>}
        {canFetch && <Button variant={model.reusable ? 'outline' : 'primary'} size="sm" onClick={() => call('downloadModel', model.id)}>{model.downloaded > 0 ? t("继续下载") : t("下载")}</Button>}
        {model.installed && !model.settings && <Button variant="primary" size="sm" onClick={() => setEditing(true)}>{t("启用")}</Button>}
        {model.settings && !current && <Button variant="primary" size="sm" onClick={() => guard(() => updateSettings({ model: { source: 'local', id: model.id } }))}>{t("使用")}</Button>}
        {model.settings && current && running !== 'ready' && running !== 'loading' && <Button variant="outline" size="sm" onClick={() => call('startModel', model.id)}>{t("启动")}</Button>}
        {model.settings && <Button variant="outline" size="sm" disabled={savingAcceleration} onClick={() => setEditing(true)}>{t("参数")}</Button>}
        {more.length > 0 && <MoreActions label={t("§0 的更多操作", model.name)} actions={more} />}
      </>}>
      <p className={models.advancedHint}>
        {facts(model, devices, t, notice)}
      </p>
      {activeLayout && <p className={models.advancedHint}>
        {runtime.settings.device === 'none' ? 'CPU' : runtime.settings.device}
        {runtime.driver && runtime.driver !== 'unknown' && <> · {t("驱动 §0", runtime.driver)}</>}
        {runtime.device && runtime.settings.device !== 'none' && runtime.device !== runtime.settings.device && <> · {t("KV 所在设备 §0", runtime.device)}</>}
        {runtime.preferredLayout && <> · {t("首选 KV §0", t(KV_LAYOUT[runtime.preferredLayout]))}</>}
        {' · '}{t("当前 KV 缓存 §0", t(activeLayout))}
        {runtime.kvFallback && <> · {t(runtime.kvFallback)}</>}
      </p>}
      {model.downloading && <progress max={100} value={pct} aria-label={t("§0 下载进度", model.name)} style={{ width: '100%', accentColor: 'var(--dsw-alias-state-business-primary)' }} />}
      {model.error && <p className={models.error} role="alert">{notice(model.error)}</p>}
      {draft && (model.installed || model.downloading) && <div className={models.accelerationRow}>
        {model.settings && <div className={models.accelerationControl}>
          <span>{t("生成加速")}</span>
          <Switch checked={model.settings.generationAcceleration !== false} label={t("生成加速")} disabled={editing || savingAcceleration} onChange={setAcceleration} />
        </div>}
        <div className={models.accelerationStatus}>
          {draft.phase === 'preparing' && <span>{t("正在检查加速组件")}</span>}
          {draft.phase === 'downloading' && <span>{t("正在下载加速组件 §0%", draftPct)}</span>}
          {draft.phase === 'quantizing' && <span>{t("正在准备加速组件")}</span>}
          {draft.phase === 'ready' && <span>{t("加速组件已就绪")}</span>}
          {draft.phase === 'failed' && <p className={models.error} role="alert">{t("加速组件准备失败 · §0", notice(draft.error))}</p>}
          {model.installed && (draft.phase === 'missing' || draft.phase === 'failed') &&
            <Button variant="outline" size="sm" onClick={() => call('downloadDraft', model.id)}>{draft.phase === 'failed' ? t("重试下载加速组件") : t("下载加速组件")}</Button>}
        </div>
      </div>}
      {editing && <ModelSettings model={model} devices={devices} onDone={() => setEditing(false)} />}
      <ConfirmDialog open={removing} onClose={() => setRemoving(false)} title={t("删除 §0 的模型文件？", model.name)}
        description={t("会删除这台电脑上约 §0 的文件，之后需要重新下载或导入。", gb(model.installed ? model.files[0].size : model.downloaded))}
        confirmLabel={t("删除")} onConfirm={() => call('removeModel', model.id)} />
    </Card>
  )
}

/** Any OpenAI-compatible service; folded until the user opens it. */
function CustomService() {
  const t = useTranslation()
  const model = useStore(state => state.settings.model)
  const { updateSettings, guard } = useStore.getState()
  const using = model.source === 'custom', saved = using ? model : {}
  const [open, setOpen] = useState(false)
  const [form, setForm] = useState({ baseUrl: saved.baseUrl ?? '', modelId: saved.modelId ?? '', contextWindow: saved.contextWindow ?? '', outputTokenLimit: saved.outputTokenLimit ?? '', apiKey: saved.apiKey ?? '' })
  const setValue = (key, value) => setForm(current => ({ ...current, [key]: value }))
  const field = (key, label, type = 'text', placeholder) => (
    <Field label={label}>
      <input className={inputClass} type={type} value={form[key]} placeholder={placeholder} spellCheck={false}
        onChange={event => setValue(key, event.target.value)} />
    </Field>
  )
  const { apiKey, ...rest } = form
  return (
    <Card name={t("自定义模型服务")} tags={[t("OpenAI 兼容")]} open={open} status={using && <Status tone="ok">{t("正在使用")}{model.modelId}</Status>}
      actions={<button type="button" className={button('secondaryButton')} aria-expanded={open} onClick={() => setOpen(!open)}>{open ? t("收起") : using ? t("修改") : t("配置")}</button>}>
      {open && (
        <div className={models.editor}>
          <div className={models.fieldPair}>{field('baseUrl', t("服务地址"), 'text', 'http://127.0.0.1:8080/v1')}{field('modelId', t("模型 ID"))}</div>
          <TokenLimits values={form} onChange={setValue} />
          {field('apiKey', t("API Key（可选）"), 'password')}
          <div className={models.editorActions}>
            <button type="button" className={button('primaryButton')} onClick={() => guard(async () => { await updateSettings({ model: { source: 'custom', ...rest, ...(apiKey ? { apiKey } : {}) } }); setOpen(false) })}>{t("使用这个服务")}</button>
          </div>
        </div>
      )}
    </Card>
  )
}

export function ModelsSection() {
  const t = useTranslation(), notice = useNotice()
  const list = useStore(state => state.models), settings = useStore(state => state.settings)
  const { api, guard, pick, refreshModels } = useStore.getState()
  const [devices, setDevices] = useState(null)
  const [moving, setMoving] = useState(false)
  const [storageError, setStorageError] = useState('')
  useEffect(() => { void guard(async () => {
    const [listedDevices] = await Promise.all([api('modelDevices'), refreshModels()])
    setDevices(listedDevices)
  }) }, [])
  const runtime = list.runtime
  const runningName = runtime.modelId && list.models.find(model => model.id === runtime.modelId)?.name
  const storage = list.storage
  const changeDirectory = async () => {
    setMoving(true); setStorageError('')
    try {
      const parent = await pick({ mode: 'directory', title: t("选择模型存储位置") })
      if (parent) { await api('moveModelDirectory', parent); await refreshModels() }
    } catch (error) { setStorageError(error.message) }
    finally { setMoving(false) }
  }
  return (
    <Section title={t("模型")} intro={t("本地模型在这台电脑上运行，文件不离开本机。")}
      actions={<div className={models.addActions} style={{ alignItems: 'center', gap: 8 }}>
        <Status tone={runtime.status === 'ready' ? 'ok' : undefined}>{t(RUNTIME[runtime.status])}{runningName && runtime.status !== 'stopped' ? ` · ${runningName}` : ''}</Status>
        {runtime.status !== 'stopped' && <Button variant="outline" size="sm" onClick={() => guard(async () => { await api('stopModels'); await refreshModels() })}>{t("停止服务")}</Button>}
      </div>}>
      {storage && <Row title={t("模型存储位置")} description={<>
        <span style={{ overflowWrap: 'anywhere' }}>{storage.directory ?? t("首次下载时自动选择存储位置，可手动更改。")}</span>
        {storage.warning && <><br />{notice(storage.warning)}</>}
        {storageError && <><br /><span role="alert" className={models.error}>{notice(storageError)}</span></>}
      </>}>
        <Button variant="outline" size="sm" disabled={moving || list.models.some(model => model.downloading)} onClick={changeDirectory}>
          {moving ? t("正在更改位置…") : t("更改位置")}
        </Button>
      </Row>}
      <ul className={models.rows}>
        {list.models.map(model => (
          <LocalModel key={model.id} model={model} devices={devices} runtime={runtime.modelId === model.id ? runtime : null}
            current={settings.model.source === 'local' && settings.model.id === model.id && Boolean(model.settings)} />
        ))}
        <CustomService />
      </ul>
    </Section>
  )
}
