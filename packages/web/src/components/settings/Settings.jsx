import { useTranslation } from '../../i18n.js'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { GeneralSection } from './GeneralSection.jsx'
import { ModelsSection } from './ModelsSection.jsx'
import css from '../../ui/SettingsRoot.module.css'

const SECTIONS = [
  { id: 'general', label: '通用', icon: 'settings-outline', View: GeneralSection },
  { id: 'models', label: '模型', icon: 'database-outline', View: ModelsSection },
]

/** deepseek-harness SettingsPanel: section navigation on the left, the active section on the right. */
export function Settings() {
  const t = useTranslation()
  const tab = useStore(state => state.settingsTab)
  const { openSettings } = useStore.getState()
  const close = () => openSettings(null)
  useEffect(() => {
    if (tab === null) return
    // Escape belongs to an open menu or confirmation dialog first.
    const key = event => { if (event.key === 'Escape' && !document.querySelector('[role=menu]') && document.querySelectorAll('[role=dialog]').length === 1) close() }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [tab])
  if (tab === null) return null
  const active = SECTIONS.find(section => section.id === tab)
  return createPortal(
    <div className={css.overlay} role="presentation">
      <div className={css.mask} aria-hidden="true" onClick={close} />
      <div className={css.panel} role="dialog" aria-modal="true" aria-label={t("设置")}>
        <div className={css.navTitle}>{t("设置")}</div>
        <nav className={css.nav}>
          <div className={css.navList}>
            {SECTIONS.map(section => (
              <button key={section.id} type="button" className={clsx(css.navCell, section.id === tab && css.active)} aria-current={section.id === tab ? 'page' : undefined} onClick={() => openSettings(section.id)}>
                <span className={css.navIcon} aria-hidden="true"><Icon name={section.icon} /></span>
                <span className={css.navLabel}>{t(section.label)}</span>
              </button>
            ))}
          </div>
        </nav>
        <div className={css.header}>
          <div className={css.actions} />
          <button type="button" className={css.close} onClick={close}><Icon name="close-outline" size={14} /><span className={css.hiddenLabel}>{t("关闭")}</span></button>
        </div>
        <div className={css.options}><active.View /></div>
      </div>
    </div>,
    document.body,
  )
}
