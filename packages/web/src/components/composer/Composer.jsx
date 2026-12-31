import { useLanguage, useTranslation } from '../../i18n.js'
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { FileTypeIcon, fileExtension } from '../../ui/FileTypeIcon.jsx'
import css from '../../ui/InputBar.module.css'
import { PermissionSelect } from './PermissionSelect.jsx'
import { ModelSelect } from './ModelSelect.jsx'
import { ContextUsage } from './ContextUsage.jsx'
import { CommandMenu, slashCommands } from './CommandMenu.jsx'
import { LibrarySwitch } from '../knowledge/LibrarySwitch.jsx'
import fileCss from '../../ui/FileCard.module.css'
import railCss from '../../ui/AttachmentRail.module.css'
import dropCss from '../../ui/DropOverlay.module.css'
import attachmentsCss from '../../ui/ComposerAttachments.module.css'

const ACCEPT = '.docx,.xlsx,.xlsm,.csv,.tsv,.pdf,.txt,.md,.pptx,.json'

function FileCard({ file, onRemove }) {
  const t = useTranslation()
  return (
    <div className={railCss.item} title={file.name}>
      <div className={fileCss.card}>
        <span className={fileCss.icon}>{file.path ? <FileTypeIcon path={file.name} size={28} /> : <span className={fileCss.spinner} aria-label={t("上传中")} />}</span>
        <span className={fileCss.body}>
          <span className={fileCss.name}>{file.name}</span>
          <span className={fileCss.meta}>{file.path ? fileExtension(file.name).toUpperCase() : t("上传中…")}</span>
        </span>
        <button type="button" className={fileCss.remove} aria-label={t("移除 §0", file.name)} onClick={onRemove}><Icon name="close-fill" size={12} /></button>
      </div>
    </div>
  )
}

const SEND = 'M8.3125 0.980183C8.66767 1.0531 8.97902 1.20418 9.2627 1.43233C9.48724 1.61297 9.73029 1.85793 9.97949 2.10714L14.707 6.83468L13.293 8.24874L9 3.95577V15.0417H7V3.95577L2.70703 8.24874L1.29297 6.83468L6.02051 2.10714C6.26971 1.85793 6.51277 1.61297 6.7373 1.43233C6.97662 1.23986 7.28445 1.04402 7.6875 0.980183C7.8973 0.947006 8.1031 0.95516 8.3125 0.980183Z'

/** deepseek-harness InputBar: auto-growing draft, attachment rail, permission and model selectors, and the primary send/stop button. */
export function Composer({ hero, running, conversation }) {
  const t = useTranslation(), language = useLanguage()
  const [text, setText] = useState(''), [files, setFiles] = useState([]), [dragging, setDragging] = useState(false), [sending, setSending] = useState(false)
  const composing = useRef(false), input = useRef(null), area = useRef(null)
  const { send, stop, guard, upload, setLibraryMode, askLibraryChat, clearComposerDraft } = useStore.getState()
  const templates = useStore(state => state.templates), skills = useStore(state => state.skills)
  const libraryMode = useStore(state => state.libraryMode)
  const composerDraft = useStore(state => state.composerDraft)
  const kbWorking = useStore(state => Boolean(conversation?.id && state.libraryPending[conversation.id]?.working))
  const libraryOn = libraryMode.enabled && !running && files.length === 0
  const anchor = `--composer-${useId().replace(/[^a-zA-Z0-9]/g, '')}`
  const [active, setActive] = useState(0), [dismissed, setDismissed] = useState(null)
  const commands = dismissed === text ? [] : slashCommands({ text, templates, skills, language })
  const pick = item => { setText(`/${item.command} `); setActive(0); area.current.focus() }
  useEffect(() => {
    if (!composerDraft) return
    setText(composerDraft.text)
    clearComposerDraft()
    requestAnimationFrame(() => {
      const el = area.current
      if (!el) return
      el.focus()
      el.setSelectionRange(el.value.length, el.value.length)
    })
  }, [composerDraft])
  useLayoutEffect(() => {
    const node = area.current
    node.style.height = 'auto'
    node.style.height = `${node.scrollHeight}px`
  }, [text])
  const attach = list => {
    const chosen = [...list].map(file => ({ file, name: file.name, id: crypto.randomUUID(), path: null }))
    if (!chosen.length) return
    setFiles(current => [...current, ...chosen])
    void guard(async () => {
      const paths = await upload(chosen.map(item => item.file))
      setFiles(current => current.map(item => { const index = chosen.findIndex(entry => entry.id === item.id); return index < 0 ? item : { ...item, path: paths[index] } }))
    }).then(() => setFiles(current => current.filter(item => !chosen.some(entry => entry.id === item.id) || item.path)))
  }
  const uploading = files.some(file => !file.path)
  const canSend = Boolean(text.trim()) && !uploading && !sending && !kbWorking
  const submit = () => {
    if (!canSend) return
    const rawText = text
    const value = text.trim(), currentFiles = files, paths = files.map(file => file.path)
    const kbMatch = /^\/kb(?:\s+([\s\S]+))?$/i.exec(value)
    if (kbMatch || libraryOn) {
      const q = kbMatch ? (kbMatch[1] || '').trim() : value
      if (!q) return
      setText(''); setSending(true)
      void askLibraryChat(q, libraryMode.sourceId, libraryMode.docId)
        .catch(error => {
          setText(cur => cur || rawText)
          useStore.setState({ error: error.message })
        })
        .finally(() => setSending(false))
      return
    }
    setText(''); setFiles([]); setSending(true)
    void send(value, paths)
      .catch(error => {
        setText(cur => cur || rawText)
        setFiles(cur => (cur.length ? cur : currentFiles))
        useStore.setState({ error: error.message })
      })
      .finally(() => setSending(false))
  }
  const placeholder = libraryOn
    ? (language === 'zh-CN' ? '向本地知识库提问，回答将附带原文引用；关闭开关恢复普通对话' : 'Ask your local knowledge library with citations…')
    : running ? t("补充要求，会在下一步送达…") : hero ? t("说出想要的结果，可以拖入 Word、Excel、PDF 等文件；输入 / 使用模板或技能") : t("继续提要求，Enter 发送，Shift+Enter 换行，/ 使用模板或技能")
  return (
    <div className={clsx(css.root, hero && css.hero)}
      onDragOver={event => { if (!running && event.dataTransfer.types.includes('Files')) { event.preventDefault(); setDragging(true) } }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
      onDrop={event => { if (event.dataTransfer.files.length) { event.preventDefault(); setDragging(false); attach(event.dataTransfer.files) } }}>
      {commands.length > 0 && <CommandMenu anchor={anchor} items={commands} active={Math.min(active, commands.length - 1)} onPick={pick} onHover={setActive} />}
      <div className={css.card} data-composer-card="" style={{ anchorName: anchor }} onClick={event => { if (event.target === event.currentTarget) area.current.focus() }}>
        {dragging && (
          <div className={dropCss.wrap} aria-hidden="true">
            <div className={dropCss.mask} />
            <div className={dropCss.title}>{t("松开即可添加文件")}</div>
            <div className={dropCss.desc}>{t("文件会复制到工作区，随下一条消息发送")}</div>
          </div>
        )}
        {files.length > 0 && (
          <div className={attachmentsCss.rail}><div className={railCss.root}><div className={railCss.rail}>
            {files.map(file => <FileCard key={file.id} file={file} onRemove={() => setFiles(current => current.filter(item => item !== file))} />)}
          </div></div></div>
        )}
        <div className={css.scroll}>
          <div className={css.grow}>
            <textarea ref={area} className={css.input} rows={1} value={text} aria-label={placeholder}
              style={{ display: 'block', width: '100%', border: 0, background: 'transparent', resize: 'none', overflow: 'hidden', fontSize: 'inherit', lineHeight: 'inherit' }}
              onChange={event => { setText(event.target.value); setActive(0) }}
              onPaste={event => { if (!running && event.clipboardData.files.length) { event.preventDefault(); attach(event.clipboardData.files) } }}
              onCompositionStart={() => { composing.current = true }} onCompositionEnd={() => { composing.current = false }}
              onKeyDown={event => {
                if (composing.current || event.nativeEvent.isComposing) return
                if (commands.length) {
                  const index = Math.min(active, commands.length - 1)
                  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); setActive((index + (event.key === 'ArrowDown' ? 1 : commands.length - 1)) % commands.length); return }
                  if (event.key === 'Enter' || event.key === 'Tab') { event.preventDefault(); pick(commands[index]); return }
                  if (event.key === 'Escape') { event.preventDefault(); setDismissed(text); return }
                }
                if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submit() }
              }} />
            {!text && <div className={css.placeholder} aria-hidden="true">{placeholder}</div>}
          </div>
        </div>
        <div className={css.row}>
          <div className={css.tools}>
            <button type="button" className={css.add} aria-label={t("添加文件")} title={libraryOn ? (language === 'zh-CN' ? '关闭知识库模式后可添加附件' : 'Disable Library mode to attach files') : running ? t("任务进行中，结束后再添加文件") : t("添加文件")} disabled={running || libraryOn} onClick={() => input.current.click()}>
              <Icon name="plus-outline" weight="medium" size={14} />
            </button>
            <input ref={input} type="file" multiple accept={ACCEPT} hidden onChange={event => { attach(event.target.files); event.target.value = '' }} />
            <LibrarySwitch enabled={libraryOn} sourceId={libraryMode.sourceId} docId={libraryMode.docId} locked={running || kbWorking || files.length > 0}
              onToggle={enabled => setLibraryMode({ enabled })} onScopeChange={({ sourceId, docId }) => setLibraryMode({ sourceId, docId })} />
            {!libraryOn && <div className={css.modes}><PermissionSelect locked={false} /></div>}
          </div>
          <div className={css.trailing}>
            <div className={css.standardControls}>
              {!libraryOn && <ContextUsage conversation={conversation} />}
              <ModelSelect locked={running || kbWorking} />
            </div>
            {running && (
              <button type="button" className={css.primary} aria-label={t("停止")} title={t("停止")} onClick={() => guard(stop)}>
                <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><rect x="3" y="3" width="10" height="10" rx="3" fill="currentColor" /></svg>
              </button>
            )}
            {(!running || text.trim()) && (
              <button type="button" className={css.primary} aria-label={running ? t("插话") : t("发送")} title={running ? t("插话") : t("发送")} aria-busy={sending} data-sending={sending ? '' : undefined} disabled={!canSend} onClick={submit}>
                {sending
                  ? <svg className={css.sendingSpinner} viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" strokeOpacity="0.35" strokeWidth="2" /><path d="M8 2a6 6 0 0 1 6 6" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
                  : <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d={SEND} fill="currentColor" /></svg>}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
