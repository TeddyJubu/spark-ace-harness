import { useTranslation } from '../../i18n.js'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { SkillDetail, SkillsList } from './SkillsTab.jsx'
import { McpDetail, McpList } from './McpTab.jsx'
import { PromptDetail, PromptsList } from './PromptsTab.jsx'
import root from '../../ui/SettingsRoot.module.css'
import css from './extensions.module.css'

const TABS = [
  { id: 'skills', label: '技能', icon: 'skill-outline', List: SkillsList, Detail: ({ item }) => <SkillDetail id={item} /> },
  { id: 'mcp', label: 'MCP 服务', icon: 'plugin-pinwheel-outline', List: McpList, Detail: ({ item }) => <McpDetail name={item} /> },
  { id: 'prompts', label: '指令与模板', icon: 'list-pen-outline', List: PromptsList, Detail: ({ item }) => <PromptDetail name={item} /> },
]

/**
 * Skills, MCP servers, instructions and templates in one dialog, in the settings dialog's frame:
 * sections on the left, one-line rows on the right, and an item's detail in place of its list.
 */
export function Extensions() {
  const t = useTranslation()
  const route = useStore(state => state.extensions)
  const { openExtensions, refreshSkills, refreshTemplates, guard } = useStore.getState()
  const tab = TABS.find(item => item.id === route.tab)
  const close = () => openExtensions(null)
  useEffect(() => { void guard(async () => { await Promise.all([refreshSkills(), refreshTemplates()]) }) }, [])
  useEffect(() => {
    // Escape belongs to an open menu or confirmation first; inside a detail it goes back to the list.
    const key = event => {
      if (event.key !== 'Escape' || document.querySelector('[role=menu]') || document.querySelectorAll('[role=dialog]').length > 1) return
      const current = useStore.getState().extensions
      if (current?.item) openExtensions(current.tab)
      else close()
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [])
  return createPortal(
    <div className={root.overlay} role="presentation">
      <div className={root.mask} aria-hidden="true" onClick={close} />
      <div className={root.panel} role="dialog" aria-modal="true" aria-label={t("扩展")}>
        <div className={root.navTitle}>{t("扩展")}</div>
        <nav className={root.nav}>
          <div className={root.navList}>
            {TABS.map(item => (
              <button key={item.id} type="button" className={clsx(root.navCell, item.id === tab.id && root.active)} aria-current={item.id === tab.id ? 'page' : undefined} onClick={() => openExtensions(item.id)}>
                <span className={root.navIcon} aria-hidden="true"><Icon name={item.icon} /></span>
                <span className={root.navLabel}>{t(item.label)}</span>
              </button>
            ))}
          </div>
        </nav>
        <div className={root.header}>
          <div className={root.actions} />
          <button type="button" className={root.close} onClick={close}><Icon name="close-outline" size={14} /><span className={root.hiddenLabel}>{t("关闭")}</span></button>
        </div>
        <div className={root.options}>
          <div className={css.body}>
            {route.item ? <>
              <button type="button" className={css.back} onClick={() => openExtensions(tab.id)}>
                <Icon name="chevron-left-outline" size={14} />{t(tab.label)}
              </button>
              <tab.Detail key={route.item} item={route.item} />
            </> : <tab.List />}
          </div>
        </div>
      </div>
    </div>,
    document.body,
  )
}
