import { useEffect, useMemo, useRef, useState } from 'react'
import clsx from 'clsx'
import { useLanguage, useNotice, useTranslation } from '../../i18n.js'
import { useStore } from '../../store.js'
import { Menu } from '../../ui/primitives.jsx'
import { Icon } from '../../ui/Icon.jsx'
import { FileTypeIcon } from '../../ui/FileTypeIcon.jsx'
import { Markdown } from '../../ui/Markdown.jsx'
import { displaySourceName } from './LibrarySwitch.jsx'
import css from './KnowledgePage.module.css'

const UPLOAD_ACCEPT = '.docx,.xlsx,.pptx,.pdf,.md,.markdown,.txt,.csv,.tsv,.json,.yaml,.yml,.sql,.log,.html,.htm,.mhtml,.mht,.eml,.emlx,.mbox'

function downloadBase64({ name, content }) {
  const bytes = Uint8Array.from(atob(content), c => c.charCodeAt(0))
  const url = URL.createObjectURL(new Blob([bytes]))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 15_000)
}

function kindClass(kind) {
  if (kind === '决策' || kind === '共识') return css.kindDecision
  if (kind === '待办') return css.kindTodo
  if (kind === '风险' || kind === '差异') return css.kindRisk
  return css.kindFact
}

function SlimToggle({ checked, onChange, label, disabled }) {
  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={label} disabled={disabled}
      className={css.slimSwitch} onClick={e => { e.stopPropagation(); onChange(!checked) }}>
      <span className={css.slimThumb} />
    </button>
  )
}

export function KnowledgePage({ onBack }) {
  const t = useTranslation()
  const zh = useLanguage().startsWith('zh')
  const notice = useNotice()
  const { api, pick, guard } = useStore.getState()
  const settings = useStore(s => s.settings)
  const kbBuild = useStore(s => s.kbBuild)
  const kbDistill = useStore(s => s.kbDistill)
  const isLocal = settings?.model?.source === 'local'

  const [tab, setTab] = useState('qa')
  const [qaView, setQaView] = useState('ask') // 'ask' | 'threads' | 'decisions' | 'stats'
  const [overview, setOverview] = useState(null)
  const [documents, setDocuments] = useState([])
  const [docSearch, setDocSearch] = useState('')
  const [collapsedSources, setCollapsedSources] = useState(() => new Set())
  const [selectedDocId, setSelectedDocId] = useState(null)
  const [docDetail, setDocDetail] = useState(null)
  const [checkedDocs, setCheckedDocs] = useState(() => new Set())
  const [topics, setTopics] = useState([])
  const [rawOpen, setRawOpen] = useState(false)
  const [openQuotes, setOpenQuotes] = useState({})

  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [webFormOpen, setWebFormOpen] = useState(false)
  const [webUrl, setWebUrl] = useState('')
  const [webBrowserMode, setWebBrowserMode] = useState(false)
  const [webBusy, setWebBusy] = useState(false)
  const [mailPanelOpen, setMailPanelOpen] = useState(false)
  const [connectors, setConnectors] = useState([])
  const [connectorBusy, setConnectorBusy] = useState(false)
  const [refreshMenuOpen, setRefreshMenuOpen] = useState(false)
  const uploadInputRef = useRef(null)

  const [question, setQuestion] = useState('')
  const [qaScope, setQaScope] = useState('')
  const [qaBusy, setQaBusy] = useState(false)
  const [qaItems, setQaItems] = useState([])
  const [openExcerpt, setOpenExcerpt] = useState({})
  const [customPreview, setCustomPreview] = useState(null)
  const [previewRefs, setPreviewRefs] = useState(() => new Set())
  const [previewRedact, setPreviewRedact] = useState(true)
  const [previewError, setPreviewError] = useState('')

  const [mailThreads, setMailThreads] = useState([])
  const [mailDecisions, setMailDecisions] = useState([])
  const [statsData, setStatsData] = useState(null)
  const [filterText, setFilterText] = useState('')

  const [distillBusy, setDistillBusy] = useState(false)
  const [topicName, setTopicName] = useState('')
  const [topicBusy, setTopicBusy] = useState(false)
  const [flash, setFlash] = useState('')

  const showFlash = msg => {
    setFlash(msg)
    setTimeout(() => setFlash(cur => (cur === msg ? '' : cur)), 3200)
  }

  async function refreshAll() {
    const [ov, docs, tps] = await Promise.all([
      api('kbOverview'),
      api('kbDocuments', { search: docSearch }),
      api('kbTopics'),
    ])
    setOverview(ov)
    setDocuments(docs)
    setTopics(tps)
    if (selectedDocId && docs.some(d => d.id === selectedDocId)) {
      setDocDetail(await api('kbDocumentDetail', selectedDocId).catch(() => null))
    } else if (docs.length && !selectedDocId) {
      setSelectedDocId(docs[0].id)
    }
  }

  useEffect(() => { void guard(() => refreshAll()) }, [])
  useEffect(() => { if (kbBuild && !kbBuild.running) void guard(() => refreshAll()) }, [kbBuild?.running])
  useEffect(() => { if (kbDistill && !kbDistill.running) void guard(() => refreshAll()) }, [kbDistill?.running])

  useEffect(() => {
    if (qaView === 'threads') {
      void guard(async () => setMailThreads(await api('kbMailThreads', { query: filterText, sourceId: qaScope })))
    } else if (qaView === 'decisions') {
      void guard(async () => setMailDecisions(await api('kbMailDecisions', { query: filterText, sourceId: qaScope })))
    } else if (qaView === 'stats') {
      void guard(async () => setStatsData(await api('kbStatistics', { query: filterText, sourceId: qaScope })))
    }
  }, [qaView, qaScope, filterText, overview?.stats?.docCount])

  useEffect(() => {
    const timer = setTimeout(() => {
      void guard(async () => setDocuments(await api('kbDocuments', { search: docSearch })))
    }, 150)
    return () => clearTimeout(timer)
  }, [docSearch])

  useEffect(() => {
    setRawOpen(false)
    setOpenQuotes({})
    if (!selectedDocId) { setDocDetail(null); return }
    void guard(async () => setDocDetail(await api('kbDocumentDetail', selectedDocId)))
  }, [selectedDocId])

  const sources = overview?.sources || []
  const stats = overview?.stats || { docCount: 0, noteCount: 0, topicCount: 0 }
  const enabledSources = useMemo(() => sources.filter(s => s.enabled), [sources])
  const summarizedDocs = useMemo(() => documents.filter(d => d.note), [documents])

  const docsBySource = useMemo(() => {
    const map = new Map()
    for (const d of documents) {
      if (!map.has(d.sourceId)) map.set(d.sourceId, [])
      map.get(d.sourceId).push(d)
    }
    return map
  }, [documents])

  const toggleCollapse = id => setCollapsedSources(cur => {
    const next = new Set(cur)
    next.has(id) ? next.delete(id) : next.add(id)
    return next
  })

  const openDocument = docId => {
    setSelectedDocId(docId)
    setTab('docs')
  }

  async function handleUploadFiles(fileList) {
    const files = [...(fileList || [])]
    if (!files.length) return
    setUploading(true)
    try {
      const form = new FormData()
      for (const f of files) form.append('files', f)
      const res = await fetch('/api/knowledge/upload', { method: 'POST', body: form })
      const payload = await res.json()
      if (!res.ok) throw new Error(payload.error || `HTTP ${res.status}`)
      await refreshAll()
      showFlash(zh ? `已入库 ${payload.result.saved.length} 份文件` : `Indexed ${payload.result.saved.length} file(s)`)
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setUploading(false)
    }
  }

  async function handleAddFolder() {
    const folder = await pick({ mode: 'directory', title: zh ? '选择文件夹' : 'Select folder' })
    if (!folder) return
    await guard(async () => {
      const added = await api('kbAddFolder', folder)
      await refreshAll()
      showFlash(zh ? `已接入「${added.name}」（${added.docCount} 篇）` : `Added ${added.name}`)
    })
  }

  async function handleAddWeb(event) {
    event.preventDefault()
    if (!webUrl.trim()) return
    setWebBusy(true)
    try {
      const added = webBrowserMode
        ? await api('kbAddBrowserWeb', webUrl.trim())
        : await api('kbAddWeb', webUrl.trim())
      setWebUrl('')
      setWebFormOpen(false)
      await refreshAll()
      showFlash(zh ? `已导入「${added.name}」` : `Imported ${added.name}`)
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setWebBusy(false)
    }
  }

  async function handleBrowserLogin() {
    if (!webUrl.trim()) return
    setWebBusy(true)
    try {
      await api('kbBrowserLogin', webUrl.trim())
      showFlash(zh ? '已打开本机浏览器，登录并停留目标页后点「采集入库」' : 'Browser opened; sign in then click Capture')
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setWebBusy(false)
    }
  }

  async function handleOpenMailPanel() {
    const next = !mailPanelOpen
    setMailPanelOpen(next)
    setWebFormOpen(false)
    if (next) {
      setConnectorBusy(true)
      try {
        setConnectors(await api('kbDiscoverConnectors'))
      } catch {
        setConnectors([])
      } finally {
        setConnectorBusy(false)
      }
    }
  }

  async function handlePrepareMailFolder() {
    const folder = await pick({ mode: 'directory', title: zh ? '选择邮件目录（EML / EMLX / MBOX）' : 'Select mail folder' })
    if (!folder) return
    await guard(async () => {
      const res = await api('kbPrepareMailFolder', folder)
      setMailPanelOpen(false)
      await refreshAll()
      showFlash(zh ? `已登记「${res.source.name}」（发现 ${res.fileCount} 个邮件文件），点击「构建」开始索引` : `Staged ${res.source.name} (${res.fileCount} files)`)
    })
  }

  async function handleBuildPending() {
    await guard(async () => {
      const res = await api('kbBuildKnowledge')
      await refreshAll()
      showFlash(zh ? `已完成 ${res.built.length} 个来源构建` : `Built ${res.built.length} source(s)`)
    })
  }

  async function handleImportSamples() {
    await guard(async () => {
      await api('kbImportSamples')
      await refreshAll()
      showFlash(zh ? '已导入星港示例资料' : 'Imported samples')
    })
  }

  async function handleAsk(promptText = question) {
    const q = String(promptText || '').trim()
    if (!q || qaBusy) return
    setQaBusy(true)
    setCustomPreview(null)
    setPreviewError('')
    try {
      const history = qaItems.slice(-2).map(it => ({ question: it.query, answer: it.answer }))
      const scopeParams = qaScope.startsWith('doc:')
        ? { docId: qaScope.slice(4) }
        : qaScope.startsWith('src:')
          ? { sourceId: qaScope.slice(4) }
          : { sourceId: qaScope }
      const res = await api('kbAsk', { query: q, ...scopeParams, history })
      if (res.preview) {
        setCustomPreview(res.preview)
        setPreviewRefs(new Set(res.preview.hits.map(h => h.ref)))
      } else {
        setQaItems(cur => [...cur, { id: crypto.randomUUID(), ...res }])
        setQuestion('')
      }
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setQaBusy(false)
    }
  }

  async function handleConfirmCustom() {
    if (!customPreview || qaBusy) return
    setQaBusy(true)
    setPreviewError('')
    try {
      const res = await api('kbConfirmAsk', {
        token: customPreview.token,
        selectedRefs: [...previewRefs],
        redact: previewRedact,
      })
      setQaItems(cur => [...cur, { id: crypto.randomUUID(), query: customPreview.query, ...res }])
      setCustomPreview(null)
      setPreviewError('')
      setQuestion('')
    } catch (error) {
      setPreviewError(error.message)
      useStore.setState({ error: error.message })
    } finally {
      setQaBusy(false)
    }
  }

  async function handleExport(item, format) {
    await guard(async () => {
      const file = await api('kbExport', {
        token: item.exportToken,
        format,
        title: item.query.slice(0, 24),
        question: item.query,
        answer: item.answer,
        citations: item.hits,
        table: item.table || null,
      })
      downloadBase64(file)
      showFlash(zh ? `已导出 ${file.name}` : `Exported ${file.name}`)
    })
  }

  async function handleSaveAsNote(item) {
    await guard(async () => {
      const refsText = (item.hits || []).map((h, i) => `- [${i + 1}] ${h.title} (${h.location})`).join('\n')
      const content = zh
        ? `## 问题\n\n${item.query}\n\n## 结论\n\n${item.answer}${refsText ? `\n\n## 来源\n\n${refsText}` : ''}`
        : `## Question\n\n${item.query}\n\n## Answer\n\n${item.answer}${refsText ? `\n\n## Sources\n\n${refsText}` : ''}`
      const saved = await api('kbSaveNoteDoc', { title: item.query.slice(0, 32), content, tags: [zh ? '问答沉淀' : 'Q&A Note'] })
      await refreshAll()
      showFlash(zh ? `已沉淀至 ${saved.fileName}` : `Saved ${saved.fileName}`)
    })
  }

  async function handleDistill(docId) {
    setDistillBusy(true)
    try {
      const updated = await api('kbDistillNote', docId)
      setDocDetail(updated)
      await refreshAll()
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setDistillBusy(false)
    }
  }

  async function handleCreateTopic(event) {
    event.preventDefault()
    const ids = [...checkedDocs]
    if (!topicName.trim() || ids.length < 2) return
    setTopicBusy(true)
    try {
      await api('kbSaveTopic', { name: topicName.trim(), docIds: ids })
      setTopicName('')
      setCheckedDocs(new Set())
      await refreshAll()
      setTab('topics')
      showFlash(zh ? '主题已生成' : 'Topic created')
    } catch (error) {
      useStore.setState({ error: error.message })
    } finally {
      setTopicBusy(false)
    }
  }

  const refreshPlan = overview?.refreshPlan || { enabled: false, intervalMinutes: 60, includeWeb: false }

  return (
    <div className={css.page}>
      <header className={css.topbar}>
        <div className={css.titleGroup}>
          <button type="button" className={css.backButton} aria-label={t('返回对话')} onClick={onBack}>
            <Icon name="chevron-left-outline" size={18} />
          </button>
          <h1>{zh ? '本地知识库' : 'Local Library'}</h1>
        </div>

        <nav className={css.tabs} role="tablist">
          <button type="button" role="tab" aria-selected={tab === 'qa'}
            className={clsx(css.tab, tab === 'qa' && css.tabActive)} onClick={() => setTab('qa')}>
            <Icon name="search-outline" size={14} />
            <span>{zh ? '问答' : 'Ask'}</span>
          </button>
          <button type="button" role="tab" aria-selected={tab === 'docs'}
            className={clsx(css.tab, tab === 'docs' && css.tabActive)} onClick={() => setTab('docs')}>
            <Icon name="deliver-doc" size={14} />
            <span>{zh ? '文档' : 'Document'}</span>
            {stats.docCount > 0 && <span className={css.tabCount}>{stats.docCount}</span>}
          </button>
          <button type="button" role="tab" aria-selected={tab === 'topics'}
            className={clsx(css.tab, tab === 'topics' && css.tabActive)} onClick={() => setTab('topics')}>
            <Icon name="layers-outline" size={14} />
            <span>{zh ? '主题' : 'Topics'}</span>
            {stats.topicCount > 0 && <span className={css.tabCount}>{stats.topicCount}</span>}
          </button>
        </nav>

        <div className={css.topActions}>
          <div className={css.modelPill}>
            <span className={isLocal ? css.dotLocal : css.dotCloud} />
            <span>{isLocal ? (settings?.model?.id || 'spark-x2.6-1.7b') : (settings?.model?.modelId || 'Custom')}</span>
          </div>

          <Menu open={refreshMenuOpen} onClose={() => setRefreshMenuOpen(false)} align="end"
            anchor={
              <button type="button" className={css.iconBtn} title={zh ? '定时更新' : 'Auto refresh'}
                onClick={() => setRefreshMenuOpen(v => !v)}>
                <Icon name="clock-outline" size={15} />
              </button>
            }>
            <div className={css.refreshPopover} onClick={e => e.stopPropagation()}>
              <div className={css.rowBetween}>
                <strong>{zh ? '定时增量更新' : 'Auto refresh'}</strong>
                <SlimToggle checked={refreshPlan.enabled} label="refresh"
                  onChange={enabled => void guard(async () => { await api('kbSaveRefreshPlan', { enabled }); await refreshAll() })} />
              </div>
              <div className={css.rowBetween}>
                <span>{zh ? '周期' : 'Interval'}</span>
                <select className={css.scopeSelect} value={refreshPlan.intervalMinutes}
                  onChange={e => void guard(async () => { await api('kbSaveRefreshPlan', { intervalMinutes: Number(e.target.value) }); await refreshAll() })}>
                  <option value={15}>{zh ? '15 分钟' : '15 min'}</option>
                  <option value={60}>{zh ? '1 小时' : '1 hour'}</option>
                  <option value={240}>{zh ? '4 小时' : '4 hours'}</option>
                  <option value={1440}>{zh ? '每天' : 'Daily'}</option>
                </select>
              </div>
              <label className={css.rowBetween}>
                <span>{zh ? '含公开网页' : 'Include web'}</span>
                <input type="checkbox" checked={refreshPlan.includeWeb}
                  onChange={e => void guard(async () => { await api('kbSaveRefreshPlan', { includeWeb: e.target.checked }); await refreshAll() })} />
              </label>
            </div>
          </Menu>
        </div>
      </header>

      {flash && (
        <div className={css.topbar} style={{ display: 'block', marginBottom: 10 }}>
          <div className={css.flashBanner}>
            <span>{flash}</span>
            <button type="button" className={css.miniBtn} onClick={() => setFlash('')}><Icon name="close-outline" size={13} /></button>
          </div>
        </div>
      )}

      <div className={css.body}>
        {/* Column 1: Unified Source -> Document tree */}
        <aside className={css.libraryRail}>
          <div
            className={clsx(css.dropzone, dragging && css.dropzoneActive)}
            onClick={() => uploadInputRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => { e.preventDefault(); setDragging(false); void handleUploadFiles(e.dataTransfer.files) }}
          >
            <div className={css.formatFan} aria-hidden="true">
              {['a.docx', 'b.xlsx', 'c.pptx', 'd.pdf', 'e.md'].map(sample => (
                <span key={sample} className={css.formatFanItem}><FileTypeIcon path={sample} size={25} /></span>
              ))}
            </div>
            <div className={css.dropTitle}>
              {uploading ? (zh ? '正在索引…' : 'Indexing…') : (zh ? '拖入或上传文档' : 'Drop or upload files')}
            </div>
            <input ref={uploadInputRef} type="file" multiple accept={UPLOAD_ACCEPT} hidden
              onChange={e => { void handleUploadFiles(e.target.files); e.target.value = '' }} />
          </div>

          <div className={css.addActions}>
            <button type="button" className={css.addBtn} onClick={() => void handleAddFolder()}>
              <Icon name="folder-open-outline" size={14} />
              <span>{zh ? '文件夹' : 'Folder'}</span>
            </button>
            <button type="button" className={css.addBtn} onClick={() => { setWebFormOpen(v => !v); setMailPanelOpen(false) }}>
              <Icon name="globe-outline" size={14} />
              <span>{zh ? '网页' : 'Web'}</span>
            </button>
            <button type="button" className={css.addBtn} onClick={() => void handleOpenMailPanel()}>
              <Icon name="mail-read-outline" size={14} />
              <span>{zh ? '邮件' : 'Mail'}</span>
            </button>
          </div>

          {webFormOpen && (
            <form className={css.webAddBox} onSubmit={handleAddWeb}>
              <input className={css.input} type="url" required placeholder="https://..." value={webUrl}
                onChange={e => setWebUrl(e.target.value)} />
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--dsw-alias-label-secondary)' }}>
                <input type="checkbox" checked={webBrowserMode} onChange={e => setWebBrowserMode(e.target.checked)} />
                <span>{zh ? '需要登录的网页（本机浏览器采集）' : 'Authenticated page (local browser CDP)'}</span>
              </label>
              <div className={css.rowBetween}>
                <button type="button" className={css.ghostBtn} onClick={() => setWebFormOpen(false)}>{t('取消')}</button>
                <div style={{ display: 'flex', gap: 6 }}>
                  {webBrowserMode && (
                    <button type="button" className={css.ghostBtn} disabled={webBusy || !webUrl.trim()} onClick={() => void handleBrowserLogin()}>
                      {zh ? '打开登录' : 'Open'}
                    </button>
                  )}
                  <button type="submit" className={clsx(css.primaryBtn, css.primaryBtnSm)} disabled={webBusy}>
                    {webBusy ? (zh ? '采集中…' : 'Working…') : webBrowserMode ? (zh ? '采集入库' : 'Capture') : (zh ? '导入' : 'Import')}
                  </button>
                </div>
              </div>
            </form>
          )}

          {mailPanelOpen && (
            <div className={css.webAddBox}>
              <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)} style={{ width: '100%' }} onClick={() => void handlePrepareMailFolder()}>
                {zh ? '选择本地邮件目录（EML / EMLX / MBOX）' : 'Select Mail Folder'}
              </button>
              {connectorBusy && <div style={{ fontSize: 12, color: 'var(--dsw-alias-label-secondary)' }}>{zh ? '正在检测已安装邮件连接器…' : 'Checking mail connectors…'}</div>}
              {!connectorBusy && connectors.map(conn => (
                <div key={conn.id} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div style={{ fontSize: 12, fontWeight: 600 }}>{conn.name}</div>
                  {conn.scopes.slice(0, 6).map(sc => (
                    <button key={sc.id} type="button" className={css.ghostBtn} style={{ textAlign: 'left' }}
                      onClick={() => void guard(async () => {
                        await api('kbAddConnectorSource', { connectorId: conn.id, scope: sc.scope, name: sc.label, stageOnly: true })
                        setMailPanelOpen(false)
                        await refreshAll()
                        showFlash(zh ? `已登记「${sc.label}」，点击构建即可索引` : `Staged ${sc.label}`)
                      })}>
                      {sc.label}{sc.count ? ` (${sc.count})` : ''}
                    </button>
                  ))}
                </div>
              ))}
            </div>
          )}

          {stats.pendingSourceCount > 0 && (
            <div className={css.pendingBar}>
              <span>{zh ? `${stats.pendingSourceCount} 个来源待构建` : `${stats.pendingSourceCount} pending`}</span>
              <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)} disabled={kbBuild?.running} onClick={() => void handleBuildPending()}>
                {kbBuild?.running ? (zh ? '构建中…' : 'Building…') : (zh ? '立即构建' : 'Build')}
              </button>
            </div>
          )}

          <div className={css.treeCard}>
            <div className={css.treeSearchWrap}>
              <input className={clsx(css.input, css.treeSearch)} type="search" value={docSearch}
                onChange={e => setDocSearch(e.target.value)} placeholder={zh ? '搜索资料…' : 'Filter files…'} />
            </div>

            <div className={css.treeScroll}>
              {sources.map(src => {
                const expanded = docSearch.trim() ? true : !collapsedSources.has(src.id)
                const srcDocs = docsBySource.get(src.id) || []
                const syncing = kbBuild?.running && kbBuild.sourceId === src.id
                const pct = syncing && kbBuild.total > 0 ? Math.min(100, Math.round((kbBuild.processed / kbBuild.total) * 100)) : 0
                return (
                  <div key={src.id} className={css.sourceGroup}>
                    <div className={css.sourceHeader} onClick={() => toggleCollapse(src.id)}>
                      <span className={clsx(css.chevron, expanded && css.chevronOpen)}>
                        <Icon name="triangle-right-fill" size={10} />
                      </span>
                      <span className={css.sourceTitle} title={src.uri}>{displaySourceName(src, zh)}</span>
                      <span className={css.sourceActions} onClick={e => e.stopPropagation()}>
                        {(src.kind === 'default' || src.kind === 'folder' || src.kind === 'mail') && (
                          <button type="button" className={css.miniBtn} title={zh ? '打开目录' : 'Open folder'}
                            onClick={() => void guard(() => api('openPath', src.kind === 'mail' ? (src.config?.dir || src.uri.replace(/^mail:\/\//, '')) : src.uri))}>
                            <Icon name="folder-open-outline" size={13} />
                          </button>
                        )}
                        <button type="button" className={css.miniBtn} title={zh ? '刷新索引' : 'Sync'} disabled={syncing}
                          onClick={() => void guard(async () => { await api('kbSyncSource', src.id); await refreshAll() })}>
                          <Icon name="refresh-outline" size={13} />
                        </button>
                        {src.kind !== 'default' && (
                          <button type="button" className={clsx(css.miniBtn, css.miniBtnDanger)} title={zh ? '移除' : 'Remove'}
                            onClick={() => void guard(async () => { await api('kbRemoveSource', src.id); await refreshAll() })}>
                            <Icon name="trash-outline" size={13} />
                          </button>
                        )}
                      </span>
                      <SlimToggle checked={src.enabled} label={src.name}
                        onChange={enabled => void guard(async () => { await api('kbSetSourceEnabled', src.id, enabled); await refreshAll() })} />
                    </div>

                    {syncing && (
                      <div className={css.progressTrack}>
                        <div className={css.progressFill} style={{ width: `${Math.max(15, pct)}%` }} />
                      </div>
                    )}
                    {src.lastError && <div className={css.sourceError}>{src.lastError}</div>}

                    {expanded && (
                      <div className={css.docList}>
                        {!srcDocs.length && !docSearch && (
                          <div className={css.emptyTree}>{zh ? '暂无文档' : 'Empty'}</div>
                        )}
                        {srcDocs.map(doc => (
                          <div key={doc.id}
                            className={clsx(css.docRow, tab === 'docs' && selectedDocId === doc.id && css.docRowActive)}
                            title={doc.relPath} onClick={() => openDocument(doc.id)}>
                            <FileTypeIcon path={doc.title} size={20} />
                            <span className={css.docRowTitle}>{doc.title}</span>
                            {doc.note && (
                              <span className={clsx(css.statusDot, doc.note.stale ? css.statusStale : css.statusReady)}
                                title={doc.note.stale ? (zh ? '源已变更' : 'Stale') : (zh ? '已沉淀' : 'Distilled')} />
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        </aside>

        {/* Column 2: Single clean focused canvas (no nested third column) */}
        <section className={css.mainPane}>
          {tab === 'qa' && (
            <div className={css.qaWrap}>
              <div className={css.subBar}>
                <div className={css.subPills}>
                  {[
                    ['ask', zh ? '智能问答' : 'Ask'],
                    ['threads', zh ? '邮件线程' : 'Threads'],
                    ['decisions', zh ? '明确决策' : 'Decisions'],
                    ['stats', zh ? '周期统计' : 'Metrics'],
                  ].map(([id, label]) => (
                    <button key={id} type="button"
                      className={clsx(css.subPill, qaView === id && css.subPillActive)}
                      onClick={() => setQaView(id)}>
                      {label}
                    </button>
                  ))}
                </div>
                {qaView !== 'ask' && (
                  <input className={clsx(css.input, css.subFilter)} type="search" value={filterText}
                    onChange={e => setFilterText(e.target.value)}
                    placeholder={qaView === 'stats' ? (zh ? '按指标或日期筛选，如：最近7天 UV…' : 'Filter metrics or dates…') : (zh ? '按主题或关键词筛选…' : 'Filter…')} />
                )}
              </div>

              {qaView === 'threads' && (
                <div className={css.qaScroll}>
                  {!mailThreads.length ? (
                    <div className={css.emptyState}>
                      <h2 className={css.emptyTitle}>{zh ? '暂无匹配的邮件线程' : 'No email threads'}</h2>
                    </div>
                  ) : mailThreads.map(th => (
                    <div key={th.threadKey} className={css.summaryHero}>
                      <div className={css.rowBetween}>
                        <strong>{th.subject}</strong>
                        <span className={css.detailMeta}>{th.messageCount} {zh ? '封' : 'msgs'} · {th.sourceName}</span>
                      </div>
                      <div className={css.takeaways} style={{ marginTop: 8 }}>
                        {th.messages.map(m => (
                          <div key={m.docId} className={css.takeawayRow} style={{ cursor: 'pointer' }} onClick={() => openDocument(m.docId)}>
                            <div className={css.takeawayMain}>
                              <strong>{m.sender || (zh ? '未知发件人' : 'Unknown')}</strong>
                              <span className={css.detailMeta}>{m.sentAt ? new Date(m.sentAt).toLocaleString() : ''}</span>
                            </div>
                            {m.snippet && <div className={css.detailMeta} style={{ marginTop: 4 }}>{m.snippet}</div>}
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {qaView === 'decisions' && (
                <div className={css.qaScroll}>
                  {!mailDecisions.length ? (
                    <div className={css.emptyState}>
                      <h2 className={css.emptyTitle}>{zh ? '暂无匹配到的明确决策句' : 'No explicit decisions found'}</h2>
                    </div>
                  ) : mailDecisions.map((d, idx) => (
                    <div key={`${d.docId}-${idx}`} className={css.takeawayRow} style={{ cursor: 'pointer' }} onClick={() => openDocument(d.docId)}>
                      <div className={css.takeawayMain}>
                        <span className={clsx(css.kindBadge, css.kindDecision)}>{zh ? '决策' : 'Decision'}</span>
                        <span style={{ flex: 1 }}>{d.decision}</span>
                      </div>
                      <div className={css.detailMeta} style={{ marginTop: 4 }}>
                        {d.subject} · {d.sender}{d.sentAt ? ` · ${new Date(d.sentAt).toLocaleDateString()}` : ''}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {qaView === 'stats' && (
                <div className={css.qaScroll}>
                  {!statsData?.rows?.length ? (
                    <div className={css.emptyState}>
                      <h2 className={css.emptyTitle}>{zh ? '未识别到带业务日期和数值指标的文档' : 'No dated metric documents found'}</h2>
                    </div>
                  ) : (
                    <div className={css.summaryHero}>
                      <div className={css.rowBetween}>
                        <strong>
                          {zh
                            ? `覆盖 ${statsData.rows.length} 天 · 缺报 ${statsData.missingDays} 天 · 冲突 ${statsData.conflicts} 天`
                            : `${statsData.rows.length} days · ${statsData.missingDays} missing · ${statsData.conflicts} conflicts`}
                        </strong>
                        <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)}
                          onClick={() => void guard(async () => {
                            const columns = ['日期', ...statsData.metrics, '版本数', '冲突指标']
                            const rows = statsData.rows.map(r => {
                              const o = { '日期': r.day, '版本数': r.versions, '冲突指标': r.conflicts.join('、') || '' }
                              for (const m of statsData.metrics) o[m] = typeof r.values[m] === 'number' ? r.values[m] : ''
                              return o
                            })
                            const file = await api('kbExport', {
                              format: 'xlsx',
                              title: '知识库周期统计',
                              question: filterText || '周期指标统计',
                              answer: statsData.summary.map(s => `${s.metric}: 有效 ${s.count} 天${s.sum !== undefined ? `，合计 ${s.sum}${s.unit || ''}` : ''}，最新 ${s.last ?? '-'}${s.unit || ''}`).join('\n'),
                              table: { columns, rows },
                            })
                            downloadBase64(file)
                            showFlash(zh ? `已导出 ${file.name}` : `Exported ${file.name}`)
                          })}>
                          <Icon name="download-outline" size={13} />
                          <span>{zh ? '导出 Excel' : 'Export Excel'}</span>
                        </button>
                      </div>
                      <div className={css.statsTableWrap}>
                        <table className={css.statsTable}>
                          <thead>
                            <tr>
                              <th>{zh ? '日期' : 'Date'}</th>
                              {statsData.metrics.map(m => <th key={m}>{m}</th>)}
                              <th>{zh ? '状态' : 'Status'}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {statsData.rows.map(r => (
                              <tr key={r.day} onClick={() => openDocument(r.docId)} style={{ cursor: 'pointer' }}>
                                <td>{r.day}</td>
                                {statsData.metrics.map(m => (
                                  <td key={m}>{typeof r.values[m] === 'number' ? `${r.values[m]}${r.units[m] || ''}` : '—'}</td>
                                ))}
                                <td>{r.conflicts.length ? `${zh ? '冲突' : 'Conflict'}: ${r.conflicts.join('、')}` : (r.versions > 1 ? `${r.versions} 版` : '正常')}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {qaView === 'ask' && (
              <div className={css.qaScroll}>
                {!qaItems.length && !customPreview && (
                  <div className={css.emptyState}>
                    <div className={css.emptyIcon}><Icon name="database-outline" size={22} /></div>
                    <h2 className={css.emptyTitle}>
                      {stats.docCount > 0 ? (zh ? '向你的本地资料提问' : 'Ask your local library') : (zh ? '导入资料即可开始提问' : 'Add files to get started')}
                    </h2>
                    <div className={css.emptyActions}>
                      {stats.docCount === 0 ? (
                        <button type="button" className={css.primaryBtn} onClick={() => void handleImportSamples()}>
                          {zh ? '导入星港示例资料' : 'Import sample docs'}
                        </button>
                      ) : (
                        [
                          zh ? '星港项目二期的上线日期、负责人和预算上限？' : 'Launch date, owner, and budget cap?',
                          zh ? '梳理当前所有待办和责任人' : 'List all action items and owners',
                          zh ? '汇总当前主要风险与约束' : 'Summarize key risks',
                        ].map(sample => (
                          <button key={sample} type="button" className={css.promptChip} onClick={() => void handleAsk(sample)}>
                            <Icon name="sparkle" size={13} />
                            <span>{sample}</span>
                          </button>
                        ))
                      )}
                    </div>
                  </div>
                )}

                {qaItems.map(item => {
                  const expandedIdx = openExcerpt[item.id]
                  const activeHit = expandedIdx !== undefined ? item.hits?.[expandedIdx] : null
                  return (
                    <article key={item.id} className={css.qaItem}>
                      <div className={css.qaQuestion}>{item.query}</div>
                      <div className={css.qaAnswer}><Markdown text={item.answer} /></div>
                      {item.table?.columns?.length > 0 && item.table?.rows?.length > 0 && (
                        <div className={css.statsTableWrap}>
                          <table className={css.statsTable}>
                            <thead>
                              <tr>{item.table.columns.map(col => <th key={col}>{col}</th>)}</tr>
                            </thead>
                            <tbody>
                              {item.table.rows.map((row, rIdx) => (
                                <tr key={rIdx}>{item.table.columns.map(col => <td key={col}>{row[col] ?? ''}</td>)}</tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                      {item.hits?.length > 0 && (
                        <>
                          <div className={css.citationsRow}>
                            {item.hits.map((hit, idx) => (
                              <button key={hit.ref} type="button"
                                className={clsx(css.citationChip, expandedIdx === idx && css.citationChipOpen)}
                                onClick={() => setOpenExcerpt(cur => ({ ...cur, [item.id]: cur[item.id] === idx ? undefined : idx }))}>
                                <span className={css.citationIndex}>[{idx + 1}]</span>
                                <FileTypeIcon path={hit.title} size={15} />
                                <span className={css.citationLabel}>{hit.title}</span>
                              </button>
                            ))}
                          </div>
                          {activeHit && (
                            <div className={css.excerptBox}>
                              <div className={css.excerptHead}>
                                <span>{activeHit.title} · {activeHit.location}</span>
                                <button type="button" className={css.miniBtn} onClick={() => setOpenExcerpt(cur => ({ ...cur, [item.id]: undefined }))}>
                                  <Icon name="close-outline" size={13} />
                                </button>
                              </div>
                              <pre className={css.excerptBody}>{activeHit.text}</pre>
                            </div>
                          )}
                        </>
                      )}
                      <div className={css.answerToolbar}>
                        <button type="button" className={css.toolLink} onClick={() => void handleSaveAsNote(item)}>
                          <Icon name="save-outline" size={13} />
                          <span>{zh ? '沉淀笔记' : 'Save note'}</span>
                        </button>
                        {item.hits?.length > 0 && (
                          <>
                            <button type="button" className={css.toolLink} onClick={() => void handleExport(item, 'docx')}>
                              <Icon name="download-outline" size={13} />
                              <span>Word</span>
                            </button>
                            <button type="button" className={css.toolLink} onClick={() => void handleExport(item, 'xlsx')}>
                              <Icon name="download-outline" size={13} />
                              <span>Excel</span>
                            </button>
                          </>
                        )}
                      </div>
                    </article>
                  )
                })}

                {customPreview && (
                  <div className={css.previewCard}>
                    <div className={css.previewTitle}>
                      <Icon name="shield-outline" size={15} />
                      <span>{zh ? `确认外发至 ${customPreview.origin}（${previewRefs.size} 段）` : `Confirm send to ${customPreview.origin}`}</span>
                    </div>
                    {previewError && (
                      <div role="alert" style={{ padding: '7px 10px', borderRadius: 8, fontSize: 12.5, background: 'var(--dsw-alias-state-error-tertiary)', color: 'var(--dsw-alias-state-error-primary)' }}>
                        {notice(previewError)}
                      </div>
                    )}
                    <div className={css.previewList}>
                      {customPreview.hits.map((h, i) => (
                        <label key={h.ref} className={css.previewRow}>
                          <input type="checkbox" checked={previewRefs.has(h.ref)}
                            onChange={e => setPreviewRefs(cur => {
                              const next = new Set(cur)
                              e.target.checked ? next.add(h.ref) : next.delete(h.ref)
                              return next
                            })} />
                          <div>
                            <strong>[{i + 1}] {h.title}</strong>
                            <div style={{ color: 'var(--dsw-alias-label-secondary)', marginTop: 2 }}>{h.text.slice(0, 120)}…</div>
                          </div>
                        </label>
                      ))}
                    </div>
                    <div className={css.rowBetween}>
                      <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
                        <input type="checkbox" checked={previewRedact} onChange={e => setPreviewRedact(e.target.checked)} />
                        <span>{zh ? '先本机脱敏' : 'Redact locally'}</span>
                      </label>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <button type="button" className={css.ghostBtn} onClick={() => setCustomPreview(null)}>{t('取消')}</button>
                        <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)} disabled={qaBusy || !previewRefs.size} onClick={() => void handleConfirmCustom()}>
                          {qaBusy ? (zh ? '发送中…' : 'Sending…') : (zh ? '确认发送' : 'Send')}
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
              )}

              {qaView === 'ask' && (
              <div className={css.qaComposer}>
                <div className={css.qaComposerBox}>
                  <select className={css.scopeSelect} value={qaScope} onChange={e => setQaScope(e.target.value)}>
                    <option value="">{zh ? '全部来源' : 'All sources'}</option>
                    {enabledSources.length > 0 && (
                      <optgroup label={zh ? '按来源' : 'Sources'}>
                        {enabledSources.map(s => <option key={s.id} value={`src:${s.id}`}>{displaySourceName(s, zh)}</option>)}
                      </optgroup>
                    )}
                    {documents.filter(d => d.sourceEnabled).length > 0 && (
                      <optgroup label={zh ? '指定文件' : 'Specific file'}>
                        {documents.filter(d => d.sourceEnabled).map(d => <option key={d.id} value={`doc:${d.id}`}>{d.title}</option>)}
                      </optgroup>
                    )}
                  </select>
                  <textarea className={css.qaTextarea} rows={1} value={question}
                    placeholder={zh ? '输入问题，Enter 发送…' : 'Ask a question…'}
                    onChange={e => setQuestion(e.target.value)}
                    onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void handleAsk() } }} />
                  <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)} disabled={qaBusy || !question.trim()} onClick={() => void handleAsk()}>
                    {qaBusy ? (zh ? '思考中…' : 'Thinking…') : (zh ? '提问' : 'Ask')}
                  </button>
                </div>
              </div>
              )}
            </div>
          )}

          {tab === 'docs' && (
            <div className={css.readerWrap}>
              {kbDistill?.running && (
                <div className={css.pendingBar} style={{ margin: '0 0 12px' }}>
                  <span>{zh ? `后台提炼中 (${kbDistill.processed}/${kbDistill.total})：${kbDistill.currentTitle}` : `Distilling (${kbDistill.processed}/${kbDistill.total})`}</span>
                  <button type="button" className={css.ghostBtn} onClick={() => void guard(() => api('kbStopDistill'))}>
                    {zh ? '停止' : 'Stop'}
                  </button>
                </div>
              )}
              {!docDetail ? (
                <div className={css.emptyState}>
                  <div className={css.emptyIcon}><Icon name="deliver-doc" size={22} /></div>
                  <h2 className={css.emptyTitle}>{zh ? '在左侧选择一份文档' : 'Select a document from the left'}</h2>
                  {stats.docCount > stats.noteCount && !kbDistill?.running && (
                    <button type="button" className={css.primaryBtn} onClick={() => void guard(() => api('kbStartDistill', {}))}>
                      <Icon name="sparkle" size={14} />
                      <span>{zh ? `后台批量提炼 (${stats.docCount - stats.noteCount} 篇)` : 'Batch distill'}</span>
                    </button>
                  )}
                </div>
              ) : (
                <div className={css.readerInner}>
                  <div className={css.detailHead}>
                    <div className={css.detailTitleRow}>
                      <FileTypeIcon path={docDetail.title} size={34} />
                      <div>
                        <h2>{docDetail.title}</h2>
                        <div className={css.detailMeta}>
                          {docDetail.sourceName} · {docDetail.charCount.toLocaleString()} {zh ? '字' : 'chars'}
                          {docDetail.mail?.sender ? ` · ${docDetail.mail.sender}` : ''}
                          {docDetail.mail?.sentAt ? ` · ${new Date(docDetail.mail.sentAt).toLocaleString()}` : ''}
                        </div>
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 8 }}>
                      {stats.docCount > stats.noteCount && !kbDistill?.running && (
                        <button type="button" className={css.ghostBtn} onClick={() => void guard(() => api('kbStartDistill', {}))}>
                          {zh ? '批量提炼' : 'Distill all'}
                        </button>
                      )}
                      <button type="button" className={clsx(css.primaryBtn, css.primaryBtnSm)} disabled={distillBusy}
                        onClick={() => void handleDistill(docDetail.id)}>
                        <Icon name="sparkle" size={13} />
                        <span>{distillBusy ? (zh ? '提炼中…' : 'Distilling…') : docDetail.note ? (zh ? '更新提炼' : 'Refresh') : (zh ? 'AI 提炼' : 'Distill')}</span>
                      </button>
                    </div>
                  </div>

                  {docDetail.note ? (
                    <>
                      <div className={css.summaryHero}>
                        <p className={css.summaryText}>{docDetail.note.summary}</p>
                        {docDetail.note.tags?.length > 0 && (
                          <div className={css.tagsRow}>
                            {docDetail.note.tags.map(tag => <span key={tag} className={css.tagPill}>#{tag}</span>)}
                          </div>
                        )}
                      </div>

                      {docDetail.note.facts?.length > 0 && (
                        <div className={css.takeaways}>
                          {docDetail.note.facts.map((fact, idx) => (
                            <div key={idx} className={css.takeawayRow}>
                              <div className={css.takeawayMain}>
                                <span className={clsx(css.kindBadge, kindClass(fact.kind))}>{fact.kind}</span>
                                <span style={{ flex: 1 }}>{fact.text}</span>
                                {fact.quote && (
                                  <button type="button" className={css.quoteBtn}
                                    onClick={() => setOpenQuotes(cur => ({ ...cur, [idx]: !cur[idx] }))}>
                                    {openQuotes[idx] ? (zh ? '收起' : 'Hide') : (zh ? '引文' : 'Quote')}
                                  </button>
                                )}
                              </div>
                              {openQuotes[idx] && fact.quote && (
                                <div className={css.quoteReveal}>
                                  “{fact.quote}”{fact.location ? ` · ${fact.location}` : ''}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <div className={css.emptyState}>
                      <button type="button" className={css.primaryBtn} disabled={distillBusy}
                        onClick={() => void handleDistill(docDetail.id)}>
                        <Icon name="sparkle" size={14} />
                        <span>{distillBusy ? (zh ? '正在提炼…' : 'Distilling…') : (zh ? 'AI 提炼笔记' : 'Distill Note')}</span>
                      </button>
                    </div>
                  )}

                  <button type="button" className={css.sourceToggle} onClick={() => setRawOpen(v => !v)}>
                    <Icon name={rawOpen ? 'chevron-up-outline' : 'chevron-down-outline'} size={13} />
                    <span>{rawOpen ? (zh ? '收起原文' : 'Hide source') : (zh ? `查看原文（${docDetail.chunks.length} 段）` : `View source (${docDetail.chunks.length})`)}</span>
                  </button>

                  {rawOpen && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      {docDetail.chunks.slice(0, 12).map(ch => (
                        <div key={ch.id} className={css.chunkCard}>
                          <div className={css.chunkLoc}>{ch.location}</div>
                          <div style={{ whiteSpace: 'pre-wrap' }}>{ch.text}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {tab === 'topics' && (
            <div className={css.topicsWrap}>
              <div className={css.topicsInner}>
                <form className={css.topicBuilder} onSubmit={handleCreateTopic}>
                  <div className={css.topicInputRow}>
                    <input className={css.input} placeholder={zh ? '输入主题名，勾选 2 篇以上文档跨篇归纳…' : 'Topic title (select 2+ docs)…'}
                      value={topicName} onChange={e => setTopicName(e.target.value)} />
                    <button type="submit" className={css.primaryBtn} disabled={topicBusy || !topicName.trim() || checkedDocs.size < 2}>
                      <Icon name="sparkle" size={14} />
                      <span>{topicBusy ? (zh ? '归纳中…' : 'Working…') : (zh ? '生成主题' : 'Synthesize')}</span>
                    </button>
                  </div>
                  {summarizedDocs.length > 0 && (
                    <div className={css.citationsRow}>
                      {summarizedDocs.map(doc => {
                        const active = checkedDocs.has(doc.id)
                        return (
                          <button key={doc.id} type="button"
                            className={clsx(css.docPickChip, active && css.docPickChipActive)}
                            onClick={() => setCheckedDocs(cur => {
                              const next = new Set(cur)
                              active ? next.delete(doc.id) : next.add(doc.id)
                              return next
                            })}>
                            <FileTypeIcon path={doc.title} size={15} />
                            <span className={css.citationLabel}>{doc.title}</span>
                            {active && <Icon name="check-outline" size={12} />}
                          </button>
                        )
                      })}
                    </div>
                  )}
                </form>

                {!topics.length ? (
                  <div className={css.emptyState}>
                    <div className={css.emptyIcon}><Icon name="layers-outline" size={22} /></div>
                    <h2 className={css.emptyTitle}>{zh ? '勾选上方文档，生成跨文档主题' : 'Select docs above to synthesize a topic'}</h2>
                  </div>
                ) : (
                  topics.map(tp => (
                    <article key={tp.id} className={css.topicCard}>
                      <div className={css.topicHeader}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <h3>{tp.name}</h3>
                          {tp.stale && <span className={clsx(css.kindBadge, css.kindRisk)}>{zh ? '待更新' : 'Stale'}</span>}
                        </div>
                        <div style={{ display: 'flex', gap: 2 }}>
                          <button type="button" className={css.miniBtn} title={zh ? '重新归纳' : 'Refresh'} disabled={topicBusy}
                            onClick={() => void guard(async () => {
                              setTopicBusy(true)
                              try { await api('kbSaveTopic', { id: tp.id, name: tp.name, docIds: tp.docs.map(d => d.id) }); await refreshAll() }
                              finally { setTopicBusy(false) }
                            })}>
                            <Icon name="refresh-outline" size={14} />
                          </button>
                          <button type="button" className={clsx(css.miniBtn, css.miniBtnDanger)} title={zh ? '删除' : 'Delete'}
                            onClick={() => void guard(async () => { await api('kbDeleteTopic', tp.id); await refreshAll() })}>
                            <Icon name="trash-outline" size={14} />
                          </button>
                        </div>
                      </div>

                      <div className={css.summaryHero}>
                        <p className={css.summaryText}>{tp.summary}</p>
                      </div>

                      <div className={css.takeaways}>
                        {tp.points.map((pt, idx) => (
                          <div key={idx} className={css.takeawayRow}>
                            <div className={css.takeawayMain}>
                              <span className={clsx(css.kindBadge, kindClass(pt.kind))}>{pt.kind}</span>
                              <span style={{ flex: 1 }}>{pt.text}</span>
                              {pt.refs?.length > 0 && (
                                <span style={{ fontSize: 11.5, color: 'var(--dsw-alias-label-tertiary)', whiteSpace: 'nowrap' }}>
                                  {pt.refs.map(r => tp.docs[r - 1]?.title).filter(Boolean).join(' · ')}
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>

                      <div className={css.citationsRow}>
                        {tp.docs.map(d => (
                          <span key={d.id} className={css.citationChip} style={{ cursor: 'default' }}>
                            <FileTypeIcon path={d.title} size={14} />
                            <span className={css.citationLabel}>{d.title}</span>
                          </span>
                        ))}
                      </div>
                    </article>
                  ))
                )}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
