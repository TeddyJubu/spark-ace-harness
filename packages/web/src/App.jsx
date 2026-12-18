import { useLanguage, useNotice, useTranslation } from './i18n.js'
import { useEffect, useState } from 'react'
import { useStore } from './store.js'
import { Sidebar } from './components/Sidebar.jsx'
import { Conversation } from './components/Conversation.jsx'
import { PrivacyPage } from './components/privacy/PrivacyPage.jsx'
import { Extensions } from './components/extensions/Extensions.jsx'
import { Settings } from './components/settings/Settings.jsx'
import { Icon } from './ui/Icon.jsx'
import { Toast } from './ui/primitives.jsx'
import css from './ui/AppFrame.module.css'
import sidebarCss from './ui/SidebarRoot.module.css'

const SIDEBAR_WIDTH = 280
const SIDEBAR_RAIL = 56
const DRAWER_BREAKPOINT = 768

function useNarrow() {
  const query = `(max-width: ${DRAWER_BREAKPOINT - 1}px)`
  const [narrow, setNarrow] = useState(() => matchMedia(query).matches)
  useEffect(() => {
    const media = matchMedia(query)
    const change = () => setNarrow(media.matches)
    media.addEventListener('change', change)
    return () => media.removeEventListener('change', change)
  }, [query])
  return narrow
}

/** Publishes one device pixel (at least half a CSS pixel) as --dsh-hairline-width, as deepseek-harness's theme plugin does. */
function useHairline() {
  useEffect(() => {
    let media
    const update = () => {
      const dpr = devicePixelRatio
      document.documentElement.style.setProperty('--dsh-hairline-width', `${Math.max(1, Math.floor(0.5 * dpr)) / dpr}px`)
      media?.removeEventListener('change', update)
      media = matchMedia(`(resolution: ${dpr}dppx)`)
      media.addEventListener('change', update)
    }
    update()
    return () => media.removeEventListener('change', update)
  }, [])
}

function useTheme() {
  const theme = useStore(state => state.theme)
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)')
    const apply = () => document.body.toggleAttribute('data-ds-dark-theme', theme === 'dark' || (theme === 'system' && media.matches))
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [theme])
}

export function App() {
  const t = useTranslation(), language = useLanguage(), notice = useNotice()
  useEffect(() => { document.documentElement.lang = language }, [language])
  const ready = useStore(state => state.ready), connected = useStore(state => state.connected)
  const error = useStore(state => state.error), sidebarCollapsed = useStore(state => state.sidebarCollapsed), drawerOpen = useStore(state => state.drawerOpen)
  // Dialogs render outside the frame; while one is open the frame behind it takes no focus or input.
  const covered = useStore(state => state.settingsTab !== null || state.extensions !== null)
  const extensions = useStore(state => state.extensions)
  const currentConversation = useStore(state => state.currentId)
  const [privacyOpen, setPrivacyOpen] = useState(false)
  const openPrivacy = () => {
    setPrivacyOpen(true)
    useStore.setState({ drawerOpen: false })
  }
  const closePrivacy = () => setPrivacyOpen(false)
  useEffect(() => setPrivacyOpen(false), [currentConversation])
  const { dismissError } = useStore.getState()
  const narrow = useNarrow()
  const collapsed = narrow ? !drawerOpen : sidebarCollapsed
  const toggleSidebar = narrow ? () => useStore.setState({ drawerOpen: !drawerOpen }) : useStore.getState().toggleSidebar
  useTheme()
  useHairline()
  useEffect(() => {
    const disconnect = useStore.getState().connect()
    void useStore.getState().load().catch(failure => useStore.setState({ error: failure.message }))
    return disconnect
  }, [])
  useEffect(() => { if (!narrow) useStore.setState({ drawerOpen: false }) }, [narrow])
  const columns = narrow ? '0px minmax(0px, 1fr)' : `${collapsed ? SIDEBAR_RAIL : SIDEBAR_WIDTH}px minmax(0px, 1fr)`
  return (
    <div className={css.frame} inert={covered || undefined} data-sidebar-collapsed={collapsed || undefined} data-sidebar-drawer={narrow || undefined} style={{ gridTemplateColumns: columns }}>
      {narrow && <div className={css.drawerMask} aria-hidden="true" onClick={collapsed ? undefined : toggleSidebar} />}
      <div className={css.sidebarCol} style={narrow ? { width: SIDEBAR_WIDTH } : undefined} inert={narrow && collapsed ? true : undefined}>
        {ready && <Sidebar collapsed={collapsed && !narrow} drawer={narrow} onToggle={toggleSidebar} privacyOpen={privacyOpen} onOpenPrivacy={openPrivacy} onClosePrivacy={closePrivacy} />}
      </div>
      <div className={css.centerCol} inert={narrow && !collapsed ? true : undefined}>
        {!connected && ready && <div role="status" style={{ padding: '6px 16px', textAlign: 'center', fontSize: 12, background: 'var(--dsw-alias-state-warn-tertiary)', color: 'var(--dsw-alias-state-warn-label)' }}>{t("与本地服务的连接已断开，正在重连；如果服务已重启，请用终端里新打印的链接打开")}</div>}
        {ready ? <><div style={{ display: privacyOpen ? 'none' : 'contents' }}><Conversation /></div>{privacyOpen && <PrivacyPage onBack={closePrivacy} />}</> : <div style={{ margin: 'auto', color: 'var(--dsw-alias-label-tertiary)', fontSize: 14 }}>{t("正在连接本地服务…")}</div>}
      </div>
      {narrow && collapsed && (
        <div className={css.leadingSeat}>
          <button type="button" className={sidebarCss.iconButton} aria-label={t("展开侧边栏")} onClick={toggleSidebar}><Icon name="panel-left-outline" className={sidebarCss.panelIcon} /></button>
        </div>
      )}
      {ready && <Settings />}
      {ready && extensions && <Extensions />}
      {error && <Toast tone="error" text={notice(error)} onClose={dismissError} />}
    </div>
  )
}
