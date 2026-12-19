import { useTranslation } from '../../i18n.js'
import css from './PrivacyPage.module.css'

const STAGE_LABELS = {
  verify_assets: '校验资源',
  start_worker: '启动服务',
  load_model: '加载模型',
  warmup: '预热',
  checking_api: '检查连接',
  redact: '识别脱敏',
}

const validMilliseconds = value => typeof value === 'number' && Number.isFinite(value) && value >= 0

export function validPrivacyTiming(value) {
  if (!value || typeof value !== 'object' || !Array.isArray(value.stages)) return null
  return {
    elapsedMs: validMilliseconds(value.elapsedMs) ? value.elapsedMs : null,
    redactionMs: validMilliseconds(value.redactionMs) ? value.redactionMs : null,
    stages: value.stages.slice(0, 64).filter(item => item && typeof item.stage === 'string' && Object.hasOwn(STAGE_LABELS, item.stage)
      && validMilliseconds(item.durationMs)).map(item => ({
      stage: item.stage, durationMs: item.durationMs, active: item.active === true,
    })),
  }
}

function duration(t, milliseconds) {
  if (milliseconds < 1000) return t('§0 毫秒', Math.round(milliseconds).toLocaleString())
  if (milliseconds < 60000) return t('§0 秒', (milliseconds / 1000).toFixed(1))
  return t('§0 分 §1 秒', Math.floor(milliseconds / 60000), ((milliseconds % 60000) / 1000).toFixed(1))
}

export function PrivacyProgress({ progress, waiting, phaseMessage }) {
  const t = useTranslation()
  if (!progress) return null
  const running = progress.status === 'running'
  const stages = progress.timing?.stages || []
  const active = stages.findLast(item => item.active)
  const state = running ? 'running' : progress.status === 'ok' ? 'complete' : 'failed'
  const summary = running
    ? waiting ? t('服务正忙，排队等待中…') : active ? t(STAGE_LABELS[active.stage]) : (phaseMessage || t('准备中…'))
    : t(progress.status === 'ok' ? '已完成' : '处理未完成')

  return (
    <section className={css.progressBar} aria-label={t('脱敏处理进度')} data-state={state}>
      <div className={css.progressLeft}>
        {running && <span className={css.spinner} aria-hidden="true" />}
        <span className={css.progressSummary} role="status" aria-live="polite">{summary}</span>
        {stages.length > 0 && (
          <ol className={css.stagePills} aria-label={t('处理阶段')}>
            {stages.map((item, index) => {
              const stepState = running && item.active ? 'active'
                : state === 'failed' && index === stages.length - 1 ? 'stopped' : 'complete'
              return (
                <li key={`${item.stage}-${index}`} className={css.stagePill} data-state={stepState}>
                  <span>{t(STAGE_LABELS[item.stage])}</span>
                  <small>{duration(t, item.durationMs)}</small>
                </li>
              )
            })}
          </ol>
        )}
      </div>
      <div className={css.timingCompact}>
        <span>{t('总耗时')} <b>{duration(t, progress.browserElapsedMs)}</b></span>
        {progress.timing?.redactionMs != null && (
          <span>{t('脱敏')} <b>{duration(t, progress.timing.redactionMs)}</b></span>
        )}
      </div>
    </section>
  )
}
