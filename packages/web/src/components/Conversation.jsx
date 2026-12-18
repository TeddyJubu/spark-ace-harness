import { useLanguage, useTranslation } from '../i18n.js'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import clsx from 'clsx'
import { useStickToBottom } from 'use-stick-to-bottom'
import { folderName, useStore, workspaces } from '../store.js'
import { Icon } from '../ui/Icon.jsx'
import { Button, Menu, MenuItem } from '../ui/primitives.jsx'
import { SparkMark } from './SparkMark.jsx'
import { ChatFlow } from './chat/ChatFlow.jsx'
import { Composer } from './composer/Composer.jsx'
import { ApprovalPanel, QuestionPanel } from './chat/Interactions.jsx'
import css from '../ui/ConversationRoot.module.css'
import hero from '../ui/HeroShell.module.css'
import chatCss from '../ui/ChatView.module.css'

/** Publishes the body's live width as the px custom properties the deepseek-harness width rules read. */
function useBodyWidth() {
  const ref = useRef(null)
  useLayoutEffect(() => {
    const node = ref.current
    const observer = new ResizeObserver(([entry]) => {
      const width = `${Math.round(entry.contentRect.width)}px`
      node.style.setProperty('--dsh-conversation-column-width', width)
      node.style.setProperty('--dsh-conversation-viewport-width', width)
    })
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  return ref
}

/** Publishes the composer seat's height on the scroll body for the back-to-bottom control. */
function useSeatHeight(scrollBody) {
  const ref = useRef(null)
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => scrollBody.current?.style.setProperty('--dsh-composer-height', `${Math.round(entry.borderBoxSize[0].blockSize)}px`))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [scrollBody])
  return ref
}

function WorkspaceChip() {
  const t = useTranslation()
  const settings = useStore(state => state.settings), conversations = useStore(state => state.conversations), draftWorkspace = useStore(state => state.draftWorkspace)
  const { newConversation, pick, guard } = useStore.getState()
  const [open, setOpen] = useState(false)
  const folders = workspaces(settings, conversations)
  if (!folders.includes(draftWorkspace)) folders.push(draftWorkspace)
  return (
    <Menu open={open} onClose={() => setOpen(false)}
      anchor={
        <button type="button" className={hero.workspace} title={draftWorkspace} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
          <Icon name={open ? 'folder-open' : 'folder-close'} size={16} className={hero.folder} />
          <span className={hero.workspaceLabel}>{folderName(draftWorkspace)}</span>
          <Icon name="chevron-down-outline" size={12} className={hero.chevron} />
        </button>
      }
      footer={<MenuItem icon={<Icon name="project-add-outline" />} label={t("添加工作区…")} onSelect={() => {
        setOpen(false)
        void guard(async () => { const folder = await pick({ mode: 'directory', title: t("选择工作区"), start: draftWorkspace }); if (folder) newConversation(folder) })
      }} />}>
      {folders.map(folder => <MenuItem key={folder} icon={<Icon name="folder-close" />} label={folderName(folder)} selected={folder === draftWorkspace} onSelect={() => { setOpen(false); newConversation(folder) }} />)}
    </Menu>
  )
}

function HeroShell() {
  const t = useTranslation()
  return (
    <div className={hero.root}>
      <div className={hero.stack}>
        <div className={hero.headline}>
          <span className={hero.fishHitbox}><SparkMark size={34} className={hero.fish} /></span>
          <span className={hero.titleGroup}><span>{t("小模型，干大活。")}</span></span>
        </div>
        <div className={hero.body} />
      </div>
    </div>
  )
}

const interfaceLanguages = [
  { id: 'zh-CN', label: '简体中文' },
  { id: 'en', label: 'English' },
]

function LanguageMenu() {
  const t = useTranslation()
  const language = useLanguage()
  const { guard, updateSettings } = useStore.getState()
  const [open, setOpen] = useState(false), [saving, setSaving] = useState(false)
  const trigger = useRef(null)
  const current = interfaceLanguages.find(item => item.id === language)
  const label = t('界面语言')
  const close = () => {
    setOpen(false)
    trigger.current?.focus()
  }
  const choose = async id => {
    close()
    if (id === language) return
    setSaving(true)
    try { await guard(() => updateSettings({ language: id })) } finally {
      setSaving(false)
    }
  }
  const moveFocus = event => {
    const options = [...event.currentTarget.querySelectorAll('[role="menuitemradio"]')]
    const index = options.indexOf(document.activeElement)
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    options[(index + (event.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length]?.focus()
  }
  return (
    <Menu open={open} onClose={event => { if (event.key === 'Escape') close(); else setOpen(false) }}
      onKeyDown={moveFocus} align="end" label={label}
      anchor={
        <Button ref={trigger} variant="ghost" size="sm" className={css.languageButton}
          icon={<Icon name="globe-outline" size={15} />} aria-label={t('界面语言：§0', current.label)} title={label}
          aria-haspopup="menu" aria-expanded={open} aria-busy={saving || undefined}
          onClick={() => { if (!saving) setOpen(!open) }}>
          <span lang={current.id} className={css.languageLabel}>{current.label}</span>
          <Icon name="chevron-down-outline" size={12} className={css.languageChevron} />
        </Button>
      }>
      {interfaceLanguages.map(item => (
        <MenuItem key={item.id} label={<span lang={item.id}>{item.label}</span>}
          checked={item.id === language} autoFocus={item.id === language} onSelect={() => choose(item.id)} />
      ))}
    </Menu>
  )
}

function Header({ conversation }) {
  const t = useTranslation()
  const title = useStore(state => state.conversations.find(item => item.id === state.currentId)?.title) ?? conversation?.title
  const { api, guard } = useStore.getState()
  useEffect(() => { document.title = title ? `${title} · SparkACEHarness` : 'SparkACEHarness' }, [title])
  return (
    <header className={clsx(css.header, !conversation && css.headerBlank)}>
      <div className={css.headerLeading} />
      <div className={css.titleRow}>
        {conversation && (
          <div className={css.titleCluster}>
            <nav className={css.crumbs} aria-label={t("位置")}>
              <span className={css.crumbSeg}>
                <button type="button" className={css.crumb} title={t("在文件管理器中打开 §0", conversation.workspace)} onClick={() => guard(() => api('openPath', conversation.workspace))}>{folderName(conversation.workspace)}</button>
              </span>
              <span className={css.crumbSep} aria-hidden="true">/</span>
              <span className={css.crumbSeg}><span className={clsx(css.crumb, css.crumbCurrent)} aria-current="page">{title}</span></span>
            </nav>
          </div>
        )}
        <div className={css.headerUtilities}><LanguageMenu /></div>
      </div>
    </header>
  )
}

function ToBottom({ visible, onClick }) {
  const t = useTranslation()
  if (!visible) return null
  return (
    <div className={chatCss.toBottomSlot}>
      <button type="button" className={chatCss.toBottom} aria-label={t("回到底部")} onClick={onClick}><Icon name="chevron-down-outline" size={16} /></button>
    </div>
  )
}

/** deepseek-harness ConversationRoot: header, the scroll body holding the transcript, and the composer seat (hero-centered before the first message). */
export function Conversation() {
  const conversation = useStore(state => state.open[state.currentId])
  const draftWorkspace = useStore(state => state.draftWorkspace)
  const body = useBodyWidth()
  const { scrollRef, contentRef, isAtBottom, scrollToBottom } = useStickToBottom({ resize: 'smooth', initial: 'instant' })
  const seat = useSeatHeight(scrollRef)
  const phase = conversation ? 'active' : 'hero'
  const running = Boolean(conversation?.run)
  const interaction = conversation?.interactions?.[0]
  return (
    <div className={css.root} data-phase={phase}>
      <Header conversation={conversation} />
      <div ref={body} className={css.body}>
        <div ref={scrollRef} className={css.scrollBody} data-conversation-scroll="">
          {conversation && (
            <div ref={contentRef} className={css.viewArea}>
              <ChatFlow conversation={conversation} />
              <ToBottom visible={!isAtBottom} onClick={() => scrollToBottom()} />
            </div>
          )}
          <div ref={seat} className={css.composerSeat} data-composer-seat="">
            <div className={clsx(css.composerStack, !conversation && css.composerHero)}>
              {!conversation && <HeroShell />}
              {!conversation && <div className={css.heroWorkspaceRow}><WorkspaceChip /></div>}
              {interaction?.kind === 'permission' && <ApprovalPanel key={interaction.id} interaction={interaction} />}
              {interaction?.kind === 'question' && <QuestionPanel key={interaction.id} interaction={interaction} />}
              <div hidden={interaction !== undefined}>
                <Composer key={conversation?.id ?? `draft:${draftWorkspace}`} hero={!conversation} running={running} conversation={conversation} />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
