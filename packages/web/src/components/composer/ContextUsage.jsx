import { useTranslation } from '../../i18n.js'
import { useState } from 'react'
import { useStore } from '../../store.js'
import { Menu } from '../../ui/primitives.jsx'
import { contextUsage, formatTokens, runTelemetry } from './context-usage.js'
import css from '../../ui/slim.module.css'

/** The last measured context window, with per-turn diagnostics. */
export function ContextUsage({ conversation }) {
  const t = useTranslation()
  const [open, setOpen] = useState(false)
  const selectedWindow = useStore(({ settings, models }) => settings.model.source === 'custom'
    ? settings.model.contextWindow
    : models.models.find(model => model.id === settings.model.id)?.settings?.contextWindow)
  const usage = contextUsage(conversation, t)
  const telemetry = open ? runTelemetry(conversation, t) : []
  const { used, capacity, percent } = usage
  const windowSize = capacity ?? (!conversation?.messages.length ? selectedWindow : null)
  const reading = percent === null ? t("上下文用量") : t("上下文已用 §0%", percent)
  return (
    <Menu open={open} onClose={() => setOpen(false)} side="top" align="end" role="dialog" label={t("上下文用量")} listClassName={css.usagePanel}
      anchor={
        <button type="button" className={css.ring} aria-label={reading} aria-haspopup="dialog" aria-expanded={open} data-context-state={usage.state} title={reading} onClick={() => setOpen(!open)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="3.25" opacity="0.22" />
            {usage.state === 'compacting' && <circle className={css.compacting} cx="12" cy="12" r="9" pathLength="100" stroke="currentColor" strokeWidth="3.25" strokeLinecap="round" strokeDasharray="26 100" />}
            {percent > 0 && <circle cx="12" cy="12" r="9" pathLength="100" stroke="currentColor" strokeWidth="3.25" strokeLinecap="round" strokeDasharray={`${percent} 100`} transform="rotate(-90 12 12)" />}
          </svg>
        </button>
      }>
      <div className={css.usage}>
        <h2 className={css.usageTitle}>{t("上下文用量")}</h2>
        {used === null ? <>
          {windowSize && <div className={css.usageMeta}>{t("窗口容量")}{formatTokens(windowSize)} tokens</div>}
          <p className={css.usageDetail}>{usage.detail}</p>
        </> : <>
          <div className={css.usageFigure}>
            {percent !== null && <span className={css.usagePercent}>{percent.toFixed(1)}%</span>}
            <span className={css.usageMeta}>{t("已使用")}{formatTokens(used)}{capacity ? ` / ${formatTokens(capacity)}` : ''} tokens</span>
          </div>
          {percent !== null && <div className={css.bar} role="progressbar" aria-label={t("上下文占用比例")} aria-valuenow={percent}><div className={css.barFill} style={{ width: `${percent}%` }} /></div>}
          <p className={css.usageDetail}>{usage.detail}</p>
        </>}
        {telemetry.length > 0 && <ul className={css.telemetry}>{telemetry.map(line => <li key={line}>{line}</li>)}</ul>}
      </div>
    </Menu>
  )
}
