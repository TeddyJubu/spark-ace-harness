import { useTranslation } from '../i18n.js'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import clsx from 'clsx'
import { folderName, useStore, workspaces } from '../store.js'
import { Icon } from '../ui/Icon.jsx'
import { Menu, MenuItem, StateDot } from '../ui/primitives.jsx'
import { SparkMark } from './SparkMark.jsx'
import css from '../ui/SidebarRoot.module.css'
import browser from '../ui/WorkspaceBrowser.module.css'
import rows from '../ui/Rows.module.css'
import settingsCss from '../ui/SettingsRoot.module.css'

const VISIBLE_SESSIONS = 5

function relativeTime(time, now, t) {
  const minutes = Math.floor((now - time) / 60_000)
  if (minutes < 1) return t("刚刚")
  if (minutes < 60) return t("§0分钟", minutes)
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return t("§0小时", hours)
  const days = Math.floor(hours / 24)
  if (days < 30) return t("§0天", days)
  const months = Math.floor(days / 30)
  return months < 12 ? t("§0个月", months) : t("§0年", Math.floor(days / 365))
}

/** The title as an input (deepseek-harness rename field): Enter or leaving the field saves, Escape cancels. */
function RenameField({ title, onDone }) {
  const t = useTranslation()
  const [value, setValue] = useState(title)
  const done = useRef(false)
  const finish = save => { if (done.current) return; done.current = true; onDone(save && value.trim() && value.trim() !== title ? value.trim() : null) }
  return (
    <input className={rows.renameInput} value={value} autoFocus maxLength={80} aria-label={t("会话标题")} onClick={event => event.stopPropagation()}
      onFocus={event => event.target.select()} onChange={event => setValue(event.target.value)} onBlur={() => finish(true)}
      onKeyDown={event => { event.stopPropagation(); if (event.key === 'Enter') finish(true); if (event.key === 'Escape') finish(false) }} />
  )
}

const SessionRow = memo(function SessionRow({ item, selected, running, now, onSelect }) {
  const t = useTranslation()
  const [menu, setMenu] = useState(false), [renaming, setRenaming] = useState(false)
  const { select, remove, guard, rename } = useStore.getState()
  const activate = () => guard(() => { onSelect?.(); select(item.id) })
  return (
    <div className={clsx(rows.sessionRow, selected && rows.selected, menu && rows.menuOpen)} role="treeitem" aria-selected={selected} tabIndex={0}
      title={item.title} onClick={activate}
      onKeyDown={event => { if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); void activate() } }}>
      <span className={rows.slot}>{running && <StateDot state="ongoing" size={10} className={rows.dot} />}</span>
      {renaming
        ? <RenameField title={item.title} onDone={title => { setRenaming(false); if (title) void guard(() => rename(item.id, title)) }} />
        : <span className={rows.title} onDoubleClick={() => setRenaming(true)}>{item.title}</span>}
      <span className={rows.rowResting}><span className={clsx(rows.time, rows.timestamp)}>{relativeTime(item.updatedAt, now, t)}</span></span>
      <span className={rows.rowActions} onClick={event => event.stopPropagation()}>
        <Menu open={menu} onClose={() => setMenu(false)} align="end"
          anchor={<button type="button" className={rows.iconButton} aria-label={t("会话“§0”的操作", item.title)} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(!menu)}><Icon name="ellipsis-outline" size={14} /></button>}>
          <MenuItem icon={<Icon name="edit-outline" />} label={t("重命名")} onSelect={() => { setMenu(false); setRenaming(true) }} />
          <MenuItem danger icon={<Icon name="trash-outline" />} label={t("删除会话")} onSelect={() => { setMenu(false); void guard(() => remove(item.id)) }} />
        </Menu>
      </span>
    </div>
  )
})

function WorkspaceGroup({ folder, items, active, draft, expanded, onToggle, currentId, running, now, onSelectSession }) {
  const t = useTranslation()
  const [menu, setMenu] = useState(false), [all, setAll] = useState(false)
  const { newConversation, api, guard } = useStore.getState()
  const label = folderName(folder)
  const shown = all ? items : items.slice(0, VISIBLE_SESSIONS)
  return (
    <div className={browser.groupSection}>
      <div className={clsx(rows.projectRow, menu && rows.menuOpen)} role="treeitem" aria-expanded={expanded} title={folder} onClick={onToggle}>
        <span className={clsx(rows.slot, rows.folder, active && rows.folderActive)}><Icon name={expanded ? 'folder-open' : 'folder-close'} /></span>
        <span className={clsx(rows.slot, rows.chevron)}><Icon name="triangle-right-fill" className={clsx(rows.arrow, expanded && rows.arrowOpen)} /></span>
        <span className={rows.projectText}><span className={rows.title}>{label}</span></span>
        <span className={rows.rowActions} onClick={event => event.stopPropagation()}>
          <Menu open={menu} onClose={() => setMenu(false)} align="end"
            anchor={<button type="button" className={rows.iconButton} aria-label={t("工作区“§0”的操作", label)} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(!menu)}><Icon name="ellipsis-outline" size={14} /></button>}>
            <MenuItem icon={<Icon name="folder-open-outline" />} label={t("在文件管理器中打开")} onSelect={() => { setMenu(false); void guard(() => api('openPath', folder)) }} />
          </Menu>
          <button type="button" className={rows.iconButton} aria-label={t("在“§0”中新建会话", label)} title={t("新建会话")} onClick={() => { onSelectSession?.(); newConversation(folder) }}><Icon name="new-chat-outline" size={14} /></button>
        </span>
      </div>
      {expanded && draft && (
        <div className={clsx(rows.sessionRow, rows.selected)} role="treeitem" aria-selected="true" tabIndex={0} onClick={() => onSelectSession?.()}>
          <span className={rows.slot} />
          <span className={rows.title}>{t("新会话")}</span>
        </div>
      )}
      {expanded && shown.map(item => <SessionRow key={item.id} item={item} selected={item.id === currentId} running={running.has(item.id)} now={now} onSelect={onSelectSession} />)}
      {expanded && items.length > VISIBLE_SESSIONS && (
        <button type="button" className={browser.sessionOverflowButton} aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? t("收起") : t("展开其余 §0 个会话", items.length - VISIBLE_SESSIONS)}
        </button>
      )}
    </div>
  )
}

function useNow() {
  const [now, setNow] = useState(Date.now)
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 60_000); return () => clearInterval(timer) }, [])
  return now
}

function WorkspaceBrowser({ onSelectSession }) {
  const t = useTranslation()
  const settings = useStore(state => state.settings), conversations = useStore(state => state.conversations)
  const currentId = useStore(state => state.currentId), draftWorkspace = useStore(state => state.draftWorkspace), open = useStore(state => state.open)
  const { pick, newConversation, guard } = useStore.getState()
  const [query, setQuery] = useState(null), [collapsedGroups, setCollapsedGroups] = useState(() => new Set())
  const search = useRef(null)
  const now = useNow()
  const activeFolder = currentId ? open[currentId]?.workspace : draftWorkspace
  const folders = useMemo(() => {
    const list = workspaces(settings, conversations)
    return draftWorkspace && !list.includes(draftWorkspace) ? [...list, draftWorkspace] : list
  }, [settings, conversations, draftWorkspace])
  const running = useMemo(() => new Set(Object.values(open).filter(item => item.run).map(item => item.id)), [open])
  const needle = query?.trim().toLowerCase()
  const matches = item => !needle || item.title.toLowerCase().includes(needle)
  const toggle = folder => setCollapsedGroups(current => { const next = new Set(current); next.has(folder) ? next.delete(folder) : next.add(folder); return next })
  const searching = query !== null
  return (
    <div className={browser.root}>
      <div className={browser.sectionHeader}>
        <span className={clsx(browser.sectionLabel, browser.wide, searching && browser.sectionLabelHidden)}>{t("工作区")}</span>
        <div className={clsx(browser.searchSlot, searching && browser.searchSlotExpanded)}>
          <div className={clsx(browser.search, searching && browser.searchExpanded)}>
            <button type="button" className={browser.searchButton} aria-label={t("搜索会话")} aria-expanded={searching}
              onClick={() => { if (searching) setQuery(null); else { setQuery(''); requestAnimationFrame(() => search.current?.focus()) } }}>
              <Icon name="search-outline" />
            </button>
            <input ref={search} className={browser.searchInput} type="text" placeholder={t("搜索会话…")} maxLength={500} tabIndex={searching ? 0 : -1}
              value={query ?? ''} onChange={event => setQuery(event.target.value)} onKeyDown={event => { if (event.key === 'Escape') setQuery(null) }} />
          </div>
        </div>
        <div className={clsx(browser.headerActions, searching && browser.headerActionsHidden)}>
          <button type="button" className={browser.iconButton} aria-label={t("添加工作区")} title={t("添加工作区")}
            onClick={() => guard(async () => { const folder = await pick({ mode: 'directory', title: t("添加工作区"), start: settings.workspace }); if (folder) newConversation(folder) })}>
            <Icon name="project-add-outline" />
          </button>
        </div>
      </div>
      <div className={browser.listArea}>
        <div className={clsx(browser.treeBody, browser.wide)}>
          <div className={browser.list} role="tree" aria-label={t("会话")}>
            {folders.map(folder => {
              const items = conversations.filter(item => item.workspace === folder && matches(item))
              if (searching && needle && !items.length) return null
              return <WorkspaceGroup key={folder} folder={folder} items={items} active={folder === activeFolder} draft={!currentId && !searching && folder === draftWorkspace} expanded={searching || !collapsedGroups.has(folder)}
                onToggle={() => toggle(folder)} currentId={currentId} running={running} now={now} onSelectSession={onSelectSession} />
            })}
          </div>
        </div>
      </div>
    </div>
  )
}

export function Sidebar({ collapsed, drawer, onToggle, privacyOpen, onOpenPrivacy, onClosePrivacy }) {
  const t = useTranslation()
  const settingsTab = useStore(state => state.settingsTab), onExtensions = useStore(state => state.extensions !== null)
  const { newConversation, openSettings, openExtensions } = useStore.getState()
  const [pointerInside, setPointerInside] = useState(false)
  const wide = !collapsed
  const toggleLabel = collapsed ? t("展开侧边栏") : t("收起侧边栏")
  return (
    <div className={clsx(css.root, !wide && css.collapsed, !pointerInside && css.quietBars)} role={drawer ? 'dialog' : undefined} aria-label={drawer ? t("导航") : undefined}
      onPointerEnter={() => setPointerInside(true)} onPointerLeave={() => setPointerInside(false)}>
      <div className={css.logoRow}>
        {wide && (
          <button type="button" className={clsx(css.brand, css.wide)} aria-label={t("新建会话")} onClick={() => { onClosePrivacy(); newConversation() }}>
            <span className={css.brandIdentity} aria-hidden="true">
              <span className={css.brandMark}><SparkMark size={24} /></span>
              <span className={css.brandName}>SparkACEHarness</span>
            </span>
          </button>
        )}
        <button type="button" className={clsx(css.iconButton, css.toggle)} aria-label={toggleLabel} title={toggleLabel} onClick={onToggle}>
          {!wide && <span className={css.railMark} aria-hidden="true"><SparkMark size={24} /></span>}
          <Icon name="panel-left-outline" size={wide ? 16 : 18} className={css.panelIcon} />
        </button>
      </div>
      <div className={css.newSessionRow}>
        <button type="button" className={css.newSession} aria-label={t("新建会话")} title={wide ? undefined : t("新建会话")} onClick={() => { onClosePrivacy(); newConversation() }}>
          <span className={css.newSessionLabelMask}><span className={css.newSessionContent}>
            <Icon name="new-chat-outline" weight={wide ? 'medium' : 'regular'} size={wide ? 14 : 18} />
            {wide && <span className={clsx(css.newSessionLabel, css.wide)}>{t("新会话")}</span>}
          </span></span>
        </button>
      </div>
      <div className={css.scrollRegion}>
        <div className={css.scrollArea}>
          {wide && <div className={css.regionArea}><WorkspaceBrowser onSelectSession={onClosePrivacy} /></div>}
        </div>
        <span className={css.scrollFade} aria-hidden="true" />
      </div>
      <div className={css.footArea}>
        <div className={css.settingsArea}>
          <div className={clsx(settingsCss.triggerRow, !wide && settingsCss.railRow)}>
            <button type="button" className={clsx(settingsCss.trigger, !wide && settingsCss.rail)} aria-label={t("文本脱敏")} aria-pressed={privacyOpen}
              title={wide ? undefined : t("文本脱敏")} onClick={() => (privacyOpen ? onClosePrivacy() : onOpenPrivacy())}>
              <Icon name="shield-outline" size={wide ? 16 : 18} />
              {wide && <span className={settingsCss.triggerLabel}>{t("文本脱敏")}</span>}
            </button>
          </div>
          <div className={clsx(settingsCss.triggerRow, !wide && settingsCss.railRow)}>
            <button type="button" className={clsx(settingsCss.trigger, !wide && settingsCss.rail)} aria-label={t("扩展")} aria-haspopup="dialog" aria-expanded={onExtensions}
              title={wide ? undefined : t("扩展")} onClick={() => openExtensions()}>
              <Icon name="plugin-pinwheel-outline" size={wide ? 16 : 18} />
              {wide && <span className={settingsCss.triggerLabel}>{t("扩展")}</span>}
            </button>
          </div>
          <div className={clsx(settingsCss.triggerRow, !wide && settingsCss.railRow)}>
            <button type="button" className={clsx(settingsCss.trigger, !wide && settingsCss.rail)} aria-label={t("设置")} aria-haspopup="dialog" aria-expanded={settingsTab !== null}
              title={wide ? undefined : t("设置")} onClick={() => openSettings('general')}>
              <Icon name="settings-outline" size={wide ? 16 : 18} />
              {wide && <span className={settingsCss.triggerLabel}>{t("设置")}</span>}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
