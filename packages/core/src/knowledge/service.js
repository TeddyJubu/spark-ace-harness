import { randomUUID } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { readJson, writeJson } from '../engine/store.js'
import { deliverableProblem } from '../policy/delivery-check.js'
import { BrowserLibrary, safeBrowserUrl } from './browser.js'
import { listConnectors, runConnector } from './connectors.js'
import {
  ALL_SUPPORTED_EXTS,
  BINARY_EXTS,
  HTML_EXTS,
  MAIL_EXTS,
  MBOX_EXTS,
  MHTML_EXTS,
  canonicalRoot,
  chunkSections,
  extractHtmlMarkdown,
  fetchPublicWebDocument,
  runPythonHelper,
  scanLocalFolder,
  sha256File,
} from './ingest.js'
import { computeThreadKey, extractEmlDocument, extractMhtmlDocument } from './mail.js'
import {
  computeMetricStatistics,
  extractDocumentMetrics,
  formatStatisticsSummary,
  isPeriodicStatisticsQuery,
} from './metrics.js'
import { KnowledgeStore } from './store.js'
import { KnowledgeSynthesizer, preferEnglish } from './synthesizer.js'

const MAIL_SOURCE_EXTS = new Set([...MAIL_EXTS, ...MBOX_EXTS])

const SAMPLE_DOCS = [
  {
    name: '星港项目二期周报.md',
    content: `# 星港项目二期周报（示例资料）

- **项目负责人**：陈明远
- **目标上线日期**：2026年12月30日
- **本周进展**：端侧 1.7B 模型离线问答已完成 20 项办公场景回归，交付可用率达到 90%。
- **待办事项**：
  1. 李晓峰：12月26日前完成 Windows 集显 Vulkan 驱动兼容性回归。
  2. 王思琪：12月28日前输出客户试点验收清单与培训手册。
- **当前风险**：部分客户内网文档仅支持离线导出，需确保本地知识库支持 Word / Excel / PDF / Markdown 无网索引。
`,
  },
  {
    name: '星港项目预算审批单.txt',
    content: `审批单号：FIN-2026-0891
归属项目：星港项目二期
预算上限：38.5万元（含测试终端采购 24 万元、外场联调差旅 8.5 万元、预备金 6 万元）
最终审批人：周建华
审批状态：已通过
备注：任何单笔超 5 万元支出需提前 3 个工作日书面报备财务部。
`,
  },
  {
    name: '星港交付里程碑.csv',
    content: `阶段,任务名称,负责人,目标日期,状态
M1,端侧原型验证,陈明远,2026-12-10,已完成
M2,跨格式办公联调,李晓峰,2026-12-22,进行中
M3,试点验收手册,王思琪,2026-12-28,进行中
M4,全量灰度发布,陈明远,2026-12-30,待开始
`,
  },
]

function safeFileName(name) {
  const base = path.basename(String(name || '')).replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').trim()
  return base || `note-${Date.now()}.md`
}

function chunksText(chunks) {
  return (chunks || []).map(c => c.text).join('\n')
}

function buildStatisticsTable(stats) {
  if (!stats?.rows?.length || !stats?.metrics?.length) return null
  const columns = ['日期', ...stats.metrics, '版本数', '冲突指标']
  const rows = stats.rows.map(r => {
    const out = { '日期': r.day, '版本数': r.versions, '冲突指标': r.conflicts.join('、') || '' }
    for (const m of stats.metrics) {
      out[m] = typeof r.values[m] === 'number' ? r.values[m] : ''
    }
    return out
  })
  return { columns, rows }
}

export class KnowledgeService {
  constructor(engine) {
    this.engine = engine
    this.dataDir = path.join(engine.dataDir, 'knowledge')
    this.defaultDocsDir = path.join(os.homedir(), 'SparkACEHarness', 'knowledge-docs')
    this.store = null
    this.synthesizer = new KnowledgeSynthesizer(engine)
    this.browser = new BrowserLibrary(engine.dataDir)
    this.buildState = { running: false, sourceId: null, sourceName: '', processed: 0, total: 0, errors: [] }
    this.buildListeners = new Set()
    this.buildTail = Promise.resolve()
    this.distillState = { running: false, processed: 0, total: 0, currentTitle: '', stopped: false, errors: [] }
    this.distillListeners = new Set()
    this.distillStopRequested = false
    this.distillPromise = null
    this.refreshTimer = null
    this.activeChatIds = new Set()
    this.exports = new Map()
  }

  async initialize() {
    await fs.mkdir(this.dataDir, { recursive: true, mode: 0o700 })
    await fs.mkdir(this.defaultDocsDir, { recursive: true })
    const resolvedDefault = await fs.realpath(this.defaultDocsDir)
    this.defaultDocsDir = resolvedDefault
    this.store = new KnowledgeStore(path.join(this.dataDir, 'library.db'))

    const existingDefault = this.store.listSources().find(s => s.kind === 'default')
    if (!existingDefault) {
      this.store.createSource({ kind: 'default', name: '我的知识目录', uri: this.defaultDocsDir })
    }
    this.#applyRefreshSchedule()
  }

  async close() {
    if (this.refreshTimer) {
      clearInterval(this.refreshTimer)
      this.refreshTimer = null
    }
    this.distillStopRequested = true
    await this.distillPromise?.catch(() => {})
    await this.buildTail.catch(() => {})
    await this.browser.close()
    await this.synthesizer.close()
    this.store?.close()
    this.store = null
  }

  onBuildChange(listener) {
    this.buildListeners.add(listener)
    return () => this.buildListeners.delete(listener)
  }

  onDistillChange(listener) {
    this.distillListeners.add(listener)
    return () => this.distillListeners.delete(listener)
  }

  #emitBuild(patch) {
    this.buildState = { ...this.buildState, ...patch }
    for (const fn of this.buildListeners) {
      try { fn(this.buildState) } catch {}
    }
  }

  #emitDistill(patch) {
    this.distillState = { ...this.distillState, ...patch }
    for (const fn of this.distillListeners) {
      try { fn(this.distillState) } catch {}
    }
  }

  #ensurePythonExecutable() {
    const py = this.engine.python?.pythonExecutable
    if (!py) throw new Error('托管 Python 运行时尚未就绪，请稍候片刻重试')
    return py
  }

  async #ensurePythonReady() {
    if (this.engine.pythonStatus?.state !== 'ready') {
      await this.engine.python.prepare()
      this.engine.pythonStatus = { state: 'ready' }
    }
    return this.#ensurePythonExecutable()
  }

  overview() {
    const sources = this.store.listSources()
    const totalDocs = sources.reduce((sum, s) => sum + s.docCount, 0)
    const totalChunks = sources.reduce((sum, s) => sum + s.chunkCount, 0)
    const totalNotes = sources.reduce((sum, s) => sum + s.noteCount, 0)
    const totalMails = sources.reduce((sum, s) => sum + (s.mailCount || 0), 0)
    const topics = this.store.listTopics()
    const refreshPlan = this.getRefreshPlan()
    return {
      defaultDir: this.defaultDocsDir,
      sources,
      stats: {
        sourceCount: sources.length,
        enabledSourceCount: sources.filter(s => s.enabled).length,
        pendingSourceCount: sources.filter(s => s.status === 'pending').length,
        docCount: totalDocs,
        chunkCount: totalChunks,
        noteCount: totalNotes,
        mailCount: totalMails,
        topicCount: topics.length,
      },
      build: this.buildState,
      distill: this.distillState,
      refreshPlan,
    }
  }

  getRefreshPlan() {
    return this.store.getMeta('refreshPlan', { enabled: false, intervalMinutes: 60, includeWeb: false, lastRunAt: 0 })
  }

  saveRefreshPlan(patch) {
    const current = this.getRefreshPlan()
    const enabled = Boolean(patch?.enabled)
    const intervalMinutes = Number(patch?.intervalMinutes ?? current.intervalMinutes)
    if (!Number.isSafeInteger(intervalMinutes) || intervalMinutes < 5 || intervalMinutes > 1440) {
      throw new Error('刷新间隔需在 5 到 1440 分钟之间')
    }
    const next = {
      enabled,
      intervalMinutes,
      includeWeb: Boolean(patch?.includeWeb ?? current.includeWeb),
      lastRunAt: current.lastRunAt || 0,
    }
    this.store.setMeta('refreshPlan', next)
    this.#applyRefreshSchedule()
    return next
  }

  #applyRefreshSchedule() {
    if (this.refreshTimer) {
      clearInterval(this.refreshTimer)
      this.refreshTimer = null
    }
    const plan = this.getRefreshPlan()
    if (!plan.enabled) return
    this.refreshTimer = setInterval(() => {
      void this.#tickRefresh()
    }, 60_000)
    this.refreshTimer.unref()
  }

  async #tickRefresh() {
    const plan = this.getRefreshPlan()
    if (!plan.enabled || this.buildState.running) return
    if (Date.now() - (plan.lastRunAt || 0) < plan.intervalMinutes * 60_000) return
    const sources = this.store.listSources().filter(s => s.enabled && s.status !== 'pending' && (s.kind !== 'web' && s.kind !== 'browser' || plan.includeWeb))
    this.store.setMeta('refreshPlan', { ...plan, lastRunAt: Date.now() })
    for (const src of sources) {
      await this.syncSource(src.id).catch(() => {})
    }
  }

  // --- Source registration (1-step immediate or 2-stage prepare -> build) ---

  async prepareFolder(folderPath, name = '') {
    const resolved = await canonicalRoot(folderPath)
    const files = await scanLocalFolder(resolved)
    const label = String(name || '').trim() || path.basename(resolved)
    const source = this.store.createSource({
      kind: 'folder',
      name: label,
      uri: resolved,
      config: { previewCount: files.length },
      status: 'pending',
    })
    return { source, fileCount: files.length }
  }

  async addFolder(folderPath, name = '') {
    const resolved = await canonicalRoot(folderPath)
    const label = String(name || '').trim() || path.basename(resolved)
    const source = this.store.createSource({ kind: 'folder', name: label, uri: resolved })
    return this.syncSource(source.id)
  }

  async prepareMailFolder(folderPath, name = '') {
    const resolved = await canonicalRoot(folderPath)
    const files = await scanLocalFolder(resolved, { exts: MAIL_SOURCE_EXTS })
    const label = String(name || '').trim() || path.basename(resolved)
    const source = this.store.createSource({
      kind: 'mail',
      name: label,
      uri: `mail://${resolved}`,
      config: { dir: resolved, previewCount: files.length },
      status: 'pending',
    })
    return { source, fileCount: files.length }
  }

  async addMailFolder(folderPath, name = '') {
    const resolved = await canonicalRoot(folderPath)
    const label = String(name || '').trim() || path.basename(resolved)
    const source = this.store.createSource({
      kind: 'mail',
      name: label,
      uri: `mail://${resolved}`,
      config: { dir: resolved },
    })
    return this.syncSource(source.id)
  }

  async prepareWeb(url, { name = '', browser = false } = {}) {
    const cleanUrl = browser ? safeBrowserUrl(url).href : url.trim()
    const label = String(name || '').trim() || new URL(cleanUrl).hostname
    const source = this.store.createSource({
      kind: browser ? 'browser' : 'web',
      name: label,
      uri: cleanUrl,
      config: { browser: Boolean(browser) },
      status: 'pending',
    })
    return { source }
  }

  async addWebSource(url, name = '') {
    const fetched = await fetchPublicWebDocument(url)
    const label = String(name || '').trim() || fetched.title
    const source = this.store.createSource({ kind: 'web', name: label, uri: fetched.url })
    const chunks = chunkSections([{ location: '正文', text: fetched.markdown }])
    const metrics = extractDocumentMetrics(fetched.title, fetched.markdown)
    this.store.upsertDocument(source.id, {
      relPath: 'page.md',
      title: fetched.title,
      ext: '.md',
      sizeBytes: fetched.sizeBytes,
      mtimeMs: Date.now(),
      sha256: fetched.sha256,
      chunks,
      metrics,
    })
    this.store.refreshSourceStats(source.id, null)
    this.synthesizer.invalidatePreviews()
    return this.store.getSource(source.id)
  }

  /** Opens the user's system Chrome/Edge window via loopback CDP so they can log in interactively. */
  async browserLogin(url) {
    return this.browser.login(url)
  }

  /** Captures an authenticated web page through the user's own browser CDP session and indexes it cleanly. */
  async addBrowserSource(url, name = '') {
    const fetched = await this.browser.read(url)
    const label = String(name || '').trim() || fetched.title
    const source = this.store.createSource({ kind: 'browser', name: label, uri: fetched.url, config: { browser: true } })
    const chunks = chunkSections([{ location: '正文', text: fetched.markdown }])
    const metrics = extractDocumentMetrics(fetched.title, fetched.markdown)
    this.store.upsertDocument(source.id, {
      relPath: 'page.md',
      title: fetched.title,
      ext: '.md',
      sizeBytes: fetched.sizeBytes,
      mtimeMs: Date.now(),
      sha256: fetched.sha256,
      chunks,
      metrics,
    })
    this.store.refreshSourceStats(source.id, null)
    this.synthesizer.invalidatePreviews()
    return this.store.getSource(source.id)
  }

  /** Discovers optional external connectors (e.g. Coremail adapter installed under <dataDir>/connectors/). */
  async discoverConnectors() {
    const connectors = await listConnectors(this.engine.dataDir)
    const pythonExecutable = this.engine.python?.pythonExecutable || null
    const items = []
    for (const connector of connectors) {
      try {
        const res = await runConnector(connector, 'discover', {}, { pythonExecutable })
        items.push({
          id: connector.id,
          name: connector.name,
          kind: connector.kind,
          description: connector.description,
          available: true,
          scopes: Array.isArray(res?.scopes) ? res.scopes : [],
        })
      } catch (err) {
        items.push({
          id: connector.id,
          name: connector.name,
          kind: connector.kind,
          description: connector.description,
          available: false,
          error: err.message,
          scopes: [],
        })
      }
    }
    return items
  }

  async listConnectorChildren(connectorId, scope) {
    const connectors = await listConnectors(this.engine.dataDir)
    const connector = connectors.find(c => c.id === connectorId)
    if (!connector) throw new Error(`未安装连接器：${connectorId}`)
    const pythonExecutable = this.engine.python?.pythonExecutable || null
    return runConnector(connector, 'list', { scope }, { pythonExecutable })
  }

  async addConnectorSource({ connectorId, scope, name = '', stageOnly = false }) {
    const connectors = await listConnectors(this.engine.dataDir)
    const connector = connectors.find(c => c.id === connectorId)
    if (!connector) throw new Error(`未安装连接器：${connectorId}`)
    const scopeKey = typeof scope === 'string' ? scope : JSON.stringify(scope || {})
    const uri = `connector://${connector.id}/${encodeURIComponent(scopeKey)}`
    const label = String(name || '').trim() || `${connector.name}`
    const source = this.store.createSource({
      kind: 'connector',
      name: label,
      uri,
      config: { connectorId: connector.id, scope },
      status: stageOnly ? 'pending' : 'idle',
    })
    if (stageOnly) return source
    return this.syncSource(source.id)
  }

  /** Builds all pending sources (or specific sourceIds) in one batch. */
  async buildKnowledge(sourceIds = null) {
    const all = this.store.listSources()
    const targets = Array.isArray(sourceIds) && sourceIds.length
      ? all.filter(s => sourceIds.includes(s.id))
      : all.filter(s => s.status === 'pending' || (s.enabled && s.updatedAt === 0 && s.kind !== 'default'))
    const built = []
    for (const src of targets) {
      built.push(await this.syncSource(src.id))
    }
    return { built }
  }

  /** Saves uploaded browser files directly into the default knowledge folder and indexes them immediately. */
  async uploadFilesToDefault(files) {
    if (!Array.isArray(files) || !files.length) throw new Error('请选择要上传的资料文件')
    const defaultSource = this.store.listSources().find(s => s.kind === 'default')
    if (!defaultSource) throw new Error('默认知识目录尚未初始化')

    const saved = []
    for (const file of files) {
      const safe = safeFileName(file.name)
      const ext = path.extname(safe).toLowerCase()
      if (!ALL_SUPPORTED_EXTS.has(ext)) {
        throw new Error(`暂不支持的文件格式：${safe}（支持 Word/Excel/PPT/PDF/MD/TXT/CSV/HTML/MHTML/EML/EMLX/MBOX）`)
      }
      const target = path.join(this.defaultDocsDir, safe)
      await fs.writeFile(target, file.buffer)
      saved.push(safe)
    }
    const synced = await this.syncSource(defaultSource.id)
    return { saved, source: synced }
  }

  /** Drops bundled sample project documents into the default knowledge folder and indexes them. */
  async importSamples() {
    const defaultSource = this.store.listSources().find(s => s.kind === 'default')
    if (!defaultSource) throw new Error('默认知识目录尚未初始化')
    const sampleDir = path.join(this.defaultDocsDir, '星港项目示例')
    await fs.mkdir(sampleDir, { recursive: true })
    for (const item of SAMPLE_DOCS) {
      await fs.writeFile(path.join(sampleDir, item.name), item.content, 'utf8')
    }
    return this.syncSource(defaultSource.id)
  }

  /** Persists a valuable Q&A or note as a Markdown document inside the default knowledge directory and indexes it. */
  async saveNoteDocument({ title, content, tags = [] }) {
    const cleanTitle = String(title || '').trim().slice(0, 60) || `知识沉淀-${new Date().toISOString().slice(0, 10)}`
    const body = String(content || '').trim()
    if (!body) throw new Error('沉淀内容不能为空')
    const notesDir = path.join(this.defaultDocsDir, '沉淀笔记')
    await fs.mkdir(notesDir, { recursive: true })
    const fileName = safeFileName(`${cleanTitle}.md`)
    const frontmatter = tags.length ? `> 标签：${tags.join('、')}\n\n` : ''
    const md = `# ${cleanTitle}\n\n${frontmatter}${body}\n`
    await fs.writeFile(path.join(notesDir, fileName), md, 'utf8')
    const defaultSource = this.store.listSources().find(s => s.kind === 'default')
    const source = await this.syncSource(defaultSource.id)
    return { fileName, source }
  }

  setSourceEnabled(id, enabled) {
    this.synthesizer.invalidatePreviews()
    return this.store.setSourceEnabled(id, enabled)
  }

  removeSource(id) {
    this.synthesizer.invalidatePreviews()
    this.store.removeSource(id)
    return { ok: true }
  }

  /** Incrementally indexes one source (folder/default/mail/web/browser/connector). */
  syncSource(sourceId) {
    const task = this.buildTail.then(() => this.#syncSourceNow(sourceId))
    this.buildTail = task.catch(() => {})
    return task
  }

  async #syncSourceNow(sourceId) {
    const source = this.store.getSource(sourceId)
    if (!source) throw new Error('资料来源不存在')
    this.store.setSourceStatus(sourceId, 'indexing', null)
    this.#emitBuild({ running: true, sourceId, sourceName: source.name, processed: 0, total: 1, errors: [] })

    const errors = []
    try {
      if (source.kind === 'web' || source.kind === 'browser') {
        const fetched = source.kind === 'browser'
          ? await this.browser.read(source.uri)
          : await fetchPublicWebDocument(source.uri)
        const chunks = chunkSections([{ location: '正文', text: fetched.markdown }])
        const metrics = extractDocumentMetrics(fetched.title, fetched.markdown)
        this.store.upsertDocument(sourceId, {
          relPath: 'page.md',
          title: fetched.title,
          ext: '.md',
          sizeBytes: fetched.sizeBytes,
          mtimeMs: Date.now(),
          sha256: fetched.sha256,
          chunks,
          metrics,
        })
        this.store.refreshSourceStats(sourceId, null)
        this.synthesizer.invalidatePreviews()
        this.#emitBuild({ running: false, processed: 1, total: 1, errors: [] })
        return this.store.getSource(sourceId)
      }

      if (source.kind === 'connector') {
        const connectors = await listConnectors(this.engine.dataDir)
        const connector = connectors.find(c => c.id === source.config?.connectorId)
        if (!connector) throw new Error(`连接器 ${source.config?.connectorId || ''} 未安装或已移除`)
        const pythonExecutable = this.engine.python?.pythonExecutable || null
        const res = await runConnector(connector, 'extract', { scope: source.config?.scope }, { pythonExecutable })
        const items = Array.isArray(res?.documents) ? res.documents : []
        const existingMap = this.store.listSourceDocsMap(sourceId)
        const seen = new Set()
        this.#emitBuild({ running: true, sourceId, sourceName: source.name, processed: 0, total: items.length, errors: [] })
        let processed = 0
        for (const item of items) {
          const relPath = String(item.relPath || `item-${processed + 1}.eml`)
          seen.add(relPath)
          const chunks = chunkSections(item.sections || [])
          if (chunks.length) {
            const mailMeta = item.mailMeta ? {
              ...item.mailMeta,
              threadKey: item.mailMeta.threadKey || computeThreadKey(item.mailMeta),
            } : null
            const title = String(item.title || relPath)
            const metrics = extractDocumentMetrics(title, chunksText(chunks))
            this.store.upsertDocument(sourceId, {
              relPath,
              title,
              ext: item.ext || '.eml',
              sizeBytes: item.sizeBytes || chunksText(chunks).length,
              mtimeMs: item.mtimeMs || Date.now(),
              sha256: item.sha256 || `${relPath}:${chunks.length}`,
              chunks,
              mailMeta,
              metrics,
            })
          }
          processed += 1
          this.#emitBuild({ processed })
        }
        const removedIds = []
        for (const [relPath, doc] of existingMap.entries()) {
          if (!seen.has(relPath)) removedIds.push(doc.id)
        }
        if (removedIds.length) this.store.deleteDocumentsByIds(removedIds)
        this.store.refreshSourceStats(sourceId, null)
        this.synthesizer.invalidatePreviews()
        this.#emitBuild({ running: false, processed: items.length, total: items.length, errors: [] })
        return this.store.getSource(sourceId)
      }

      const rawDir = source.kind === 'mail' ? (source.config?.dir || source.uri.replace(/^mail:\/\//, '')) : source.uri
      const rootDir = await canonicalRoot(rawDir)
      const exts = source.kind === 'mail' ? MAIL_SOURCE_EXTS : ALL_SUPPORTED_EXTS
      const scanned = await scanLocalFolder(rootDir, { exts })
      const existingMap = this.store.listSourceDocsMap(sourceId)
      const seenPaths = new Set()
      for (const f of scanned) seenPaths.add(f.relPath)

      // Determine changed/new files
      const toIndex = []
      const mboxFiles = []
      for (const file of scanned) {
        if (MBOX_EXTS.has(file.ext)) {
          mboxFiles.push(file)
          continue
        }
        const prev = existingMap.get(file.relPath)
        if (prev && prev.mtime_ms === file.mtimeMs && prev.size_bytes === file.sizeBytes) continue
        toIndex.push(file)
      }

      const total = toIndex.length + mboxFiles.length
      let processed = 0
      this.#emitBuild({ running: true, sourceId, sourceName: source.name, processed: 0, total, errors: [] })

      const binaryBatch = []
      for (const file of toIndex) {
        if (BINARY_EXTS.has(file.ext)) {
          binaryBatch.push(file)
          continue
        }
        try {
          const { buf, sha256 } = await sha256File(file.fullPath)
          const prev = existingMap.get(file.relPath)
          if (prev && prev.sha256 === sha256) {
            processed += 1
            this.#emitBuild({ processed })
            continue
          }
          let title = file.title
          let sections
          let mailMeta = null
          if (MAIL_EXTS.has(file.ext)) {
            const folder = path.dirname(file.relPath) === '.' ? '' : path.dirname(file.relPath)
            const parsed = await extractEmlDocument(buf, { fallbackTitle: file.title, folder })
            title = parsed.title || file.title
            sections = parsed.sections
            mailMeta = parsed.mailMeta
          } else if (MHTML_EXTS.has(file.ext)) {
            const parsed = await extractMhtmlDocument(buf, file.title)
            title = parsed.title || file.title
            sections = parsed.sections
          } else if (HTML_EXTS.has(file.ext)) {
            const rawText = buf.toString('utf8').replace(/^\uFEFF/, '')
            const parsed = await extractHtmlMarkdown(rawText)
            title = parsed.title || file.title
            sections = [{ location: '正文', text: parsed.content }]
          } else {
            const rawText = buf.toString('utf8').replace(/^\uFEFF/, '')
            sections = [{ location: '正文', text: rawText }]
          }
          const chunks = chunkSections(sections)
          if (!chunks.length) {
            errors.push(`${file.relPath}: 未提取到有效文本`)
          } else {
            const metrics = extractDocumentMetrics(title, chunksText(chunks))
            this.store.upsertDocument(sourceId, {
              relPath: file.relPath,
              title,
              ext: file.ext,
              sizeBytes: file.sizeBytes,
              mtimeMs: file.mtimeMs,
              sha256,
              chunks,
              mailMeta,
              metrics,
            })
          }
        } catch (err) {
          errors.push(`${file.relPath}: ${err.message}`)
        }
        processed += 1
        this.#emitBuild({ processed, errors: [...errors] })
      }

      if (binaryBatch.length || mboxFiles.length) {
        const pythonExe = await this.#ensurePythonReady()
        for (let i = 0; i < binaryBatch.length; i += 12) {
          const slice = binaryBatch.slice(i, i + 12)
          const res = await runPythonHelper(pythonExe, 'extract', {
            files: slice.map(f => ({ path: f.fullPath })),
          })
          const resultByPath = new Map((res.results || []).map(r => [r.path, r]))
          for (const file of slice) {
            try {
              const item = resultByPath.get(file.fullPath)
              if (!item || !item.ok) {
                errors.push(`${file.relPath}: ${item?.error || '解析失败'}`)
              } else {
                const { sha256 } = await sha256File(file.fullPath)
                const chunks = chunkSections(item.sections || [])
                if (!chunks.length) {
                  errors.push(`${file.relPath}: 未提取到有效文本（扫描版 PDF 暂不支持 OCR）`)
                } else {
                  const metrics = extractDocumentMetrics(file.title, chunksText(chunks))
                  this.store.upsertDocument(sourceId, {
                    relPath: file.relPath,
                    title: file.title,
                    ext: file.ext,
                    sizeBytes: file.sizeBytes,
                    mtimeMs: file.mtimeMs,
                    sha256,
                    chunks,
                    metrics,
                  })
                }
              }
            } catch (err) {
              errors.push(`${file.relPath}: ${err.message}`)
            }
            processed += 1
            this.#emitBuild({ processed, errors: [...errors] })
          }
        }

        for (const mboxFile of mboxFiles) {
          try {
            const folder = path.dirname(mboxFile.relPath) === '.' ? '' : path.dirname(mboxFile.relPath)
            const res = await runPythonHelper(pythonExe, 'extract_mbox', { path: mboxFile.fullPath })
            for (const msg of res.messages || []) {
              const msgRel = `${mboxFile.relPath}#${msg.index}`
              seenPaths.add(msgRel)
              const chunks = chunkSections(msg.sections || [])
              if (!chunks.length) continue
              const mailMeta = {
                ...msg.mailMeta,
                folder: folder || path.basename(mboxFile.relPath, '.mbox'),
                threadKey: computeThreadKey(msg.mailMeta || {}),
              }
              const metrics = extractDocumentMetrics(msg.title, chunksText(chunks))
              this.store.upsertDocument(sourceId, {
                relPath: msgRel,
                title: msg.title,
                ext: '.eml',
                sizeBytes: msg.sizeBytes || 0,
                mtimeMs: mboxFile.mtimeMs,
                sha256: msg.sha256,
                chunks,
                mailMeta,
                metrics,
              })
            }
          } catch (err) {
            errors.push(`${mboxFile.relPath}: ${err.message}`)
          }
          processed += 1
          this.#emitBuild({ processed, errors: [...errors] })
        }
      }

      // Remove deleted files/messages from index
      const removedIds = []
      for (const [relPath, doc] of existingMap.entries()) {
        if (!seenPaths.has(relPath)) removedIds.push(doc.id)
      }
      if (removedIds.length) this.store.deleteDocumentsByIds(removedIds)

      const summaryError = errors.length ? `${errors.length} 个文件未能解析（${errors[0]}）` : null
      this.store.refreshSourceStats(sourceId, summaryError)
      this.synthesizer.invalidatePreviews()
      this.#emitBuild({ running: false, processed: total, total, errors })
      return this.store.getSource(sourceId)
    } catch (error) {
      this.store.setSourceStatus(sourceId, 'error', error.message)
      this.#emitBuild({ running: false, errors: [error.message] })
      throw error
    }
  }

  listDocuments(params) {
    return this.store.listDocuments(params)
  }

  getDocumentDetail(docId) {
    const detail = this.store.getDocumentDetail(docId)
    if (!detail) throw new Error('文档不存在或已被移除')
    return detail
  }

  async distillDocumentNote(docId) {
    const detail = this.getDocumentDetail(docId)
    const note = await this.synthesizer.summarizeDocument(detail)
    this.store.saveNote(docId, { docSha256: detail.sha256, ...note })
    return this.getDocumentDetail(docId)
  }

  /** Background non-blocking batch distillation for pending/stale documents with instant Stop support. */
  startDistill({ sourceId = '', docIds = null } = {}) {
    if (this.distillState.running) return this.distillState
    const docs = Array.isArray(docIds) && docIds.length
      ? docIds.map(id => this.store.getDocumentDetail(id)).filter(Boolean)
      : this.store.listDocuments({ sourceId, limit: 200 }).filter(d => !d.note || d.note.stale)
    if (!docs.length) {
      this.#emitDistill({ running: false, processed: 0, total: 0, currentTitle: '', stopped: false, errors: [] })
      return this.distillState
    }

    this.distillStopRequested = false
    this.#emitDistill({ running: true, processed: 0, total: docs.length, currentTitle: docs[0].title, stopped: false, errors: [] })
    const errors = []
    this.distillPromise = (async () => {
      let processed = 0
      for (const doc of docs) {
        if (this.distillStopRequested) break
        this.#emitDistill({ currentTitle: doc.title })
        try {
          await this.distillDocumentNote(doc.id)
        } catch (err) {
          errors.push(`${doc.title}: ${err.message}`)
        }
        processed += 1
        this.#emitDistill({ processed, errors: [...errors] })
      }
      this.#emitDistill({ running: false, currentTitle: '', stopped: this.distillStopRequested, errors })
    })().finally(() => {
      this.distillPromise = null
    })
    return this.distillState
  }

  stopDistill() {
    this.distillStopRequested = true
    return this.distillState
  }

  getDistillStatus() {
    return this.distillState
  }

  deleteDocumentNote(docId) {
    this.store.deleteNote(docId)
    return { ok: true }
  }

  listTopics() {
    return this.store.listTopics()
  }

  async createOrRefreshTopic({ id = null, name, docIds }) {
    const cleanName = String(name || '').trim().slice(0, 80)
    if (!cleanName) throw new Error('请填写主题名称')
    if (!Array.isArray(docIds) || docIds.length < 2 || docIds.length > 30) {
      throw new Error('请选择 2 至 30 篇已沉淀笔记的文档')
    }
    const docs = docIds.map(docId => this.getDocumentDetail(docId))
    const missing = docs.filter(d => !d.note)
    if (missing.length) {
      throw new Error(`请先完成文档提炼：${missing.map(d => d.title).slice(0, 3).join('、')}`)
    }
    const synthesized = await this.synthesizer.synthesizeTopic(cleanName, docs)
    const topicId = this.store.saveTopic({
      id,
      name: cleanName,
      modelId: synthesized.modelId,
      summary: synthesized.summary,
      points: synthesized.points,
      docIds,
    })
    return this.store.listTopics().find(t => t.id === topicId)
  }

  deleteTopic(topicId) {
    this.store.deleteTopic(topicId)
    return { ok: true }
  }

  // --- Mail threads, explicit decisions, and general periodic metric statistics ---

  mailThreads(params = {}) {
    return this.store.listMailThreads(params)
  }

  mailDecisions(params = {}) {
    return this.store.findMailDecisions(params)
  }

  mailEvidence(docId) {
    return this.getDocumentDetail(docId)
  }

  statistics({ query = '', sourceId = '' } = {}) {
    const rows = this.store.queryMetrics({ sourceId })
    return computeMetricStatistics(rows, query)
  }

  search({ query, sourceId = '', docId = '', limit = 8 }) {
    const text = String(query || '').trim()
    if (!text) return { query: '', hits: [] }
    return { query: text, hits: this.store.searchChunks({ query: text, sourceId, docId, limit }) }
  }

  /** Direct Q&A (used in KnowledgePage or isolated chat composer). */
  async ask({ query, sourceId = '', docId = '', limit = 8, history = [] }) {
    const text = String(query || '').trim()
    if (!text || text.length > 500) throw new Error('请输入 1 至 500 字的问题')

    if (!docId && isPeriodicStatisticsQuery(text)) {
      const stats = this.statistics({ query: text, sourceId })
      if (stats.rows.length) {
        const answer = formatStatisticsSummary(stats)
        const table = buildStatisticsTable(stats)
        const hits = stats.rows.slice(-12).map((row, idx) => ({
          ref: `stat-${idx + 1}`,
          docId: row.docId,
          sourceId: row.sourceId,
          sourceName: row.sourceName,
          title: row.title,
          ext: '.md',
          location: row.day,
          text: stats.metrics.map(m => (typeof row.values[m] === 'number' ? `${m}: ${row.values[m]}${row.units[m] || ''}` : '')).filter(Boolean).join(' · '),
        }))
        const exportToken = this.#registerExportPayload({ question: text, answer, hits, table })
        return { query: text, answer, cited: true, hits, statistics: stats, table, modelId: 'local-metrics', exportToken }
      }
    }

    const hits = this.store.searchChunks({ query: text, sourceId, docId, limit })
    if (!hits.length) {
      const useEn = preferEnglish(text, this.engine.settings?.())
      return {
        query: text,
        answer: useEn
          ? 'No matching excerpts were found in the enabled knowledge sources. Try different keywords or add more sources.'
          : '当前已启用的知识库资料中未检索到相关内容，请尝试换个关键词或补充资料来源。',
        cited: false,
        hits: [],
        modelId: null,
        exportToken: null,
      }
    }
    const model = this.engine.settings().model
    if (model.source === 'custom') {
      const preview = this.synthesizer.createCustomPreview({ query: text, hits, sourceId, history })
      return { preview }
    }
    const result = await this.synthesizer.answerFromExcerpts(text, hits, { history })
    const exportToken = this.#registerExportPayload({ question: text, answer: result.answer, hits })
    return { query: text, ...result, hits, exportToken }
  }

  async confirmCustomAsk({ token, selectedRefs, redact = false, redactFn = null }) {
    const result = await this.synthesizer.executeCustomPreview({ token, selectedRefs, redact, redactFn })
    const exportToken = this.#registerExportPayload({ question: result.query || '', answer: result.answer, hits: result.hits })
    return { ...result, exportToken }
  }

  #registerExportPayload(payload) {
    const token = randomUUID()
    while (this.exports.size >= 24) {
      this.exports.delete(this.exports.keys().next().value)
    }
    const timer = setTimeout(() => this.exports.delete(token), 20 * 60_000)
    timer.unref()
    this.exports.set(token, payload)
    return token
  }

  /** Exports a Q&A answer + citations (and optional statistics table) as a validated .docx or .xlsx file in memory. */
  async exportAnswer({ token = null, format = 'docx', title = '', question = '', answer = '', citations = [], table = null }) {
    if (!['docx', 'xlsx'].includes(format)) throw new Error('仅支持导出 docx 或 xlsx 格式')
    let payload = { title, question, answer, citations, table }
    if (token) {
      const cached = this.exports.get(token)
      if (!cached) throw new Error('导出内容已过期，请重新检索后再导出')
      const enTitle = preferEnglish(cached.question || cached.answer, this.engine.settings?.())
      payload = {
        title: title || `${enTitle ? 'Knowledge-Brief' : '知识库简报'}-${cached.question.slice(0, 18)}`,
        question: cached.question,
        answer: cached.answer,
        citations: cached.hits,
        table: cached.table || null,
      }
    }
    if (!payload.answer) throw new Error('没有可导出的回答内容')
    payload.lang = preferEnglish(`${payload.question} ${payload.answer}`, this.engine.settings?.()) ? 'en' : 'zh'
    const pythonExe = await this.#ensurePythonReady()
    const op = format === 'docx' ? 'export_docx' : 'export_xlsx'
    const res = await runPythonHelper(pythonExe, op, payload)
    const buffer = Buffer.from(res.content, 'base64')
    const fileName = `${safeFileName(payload.title || 'knowledge-brief').replace(/\.(docx|xlsx)$/i, '')}.${format}`
    const problem = deliverableProblem(fileName, buffer)
    if (problem) throw new Error(`导出文档未通过质量校验：${problem}`)
    return { name: fileName, content: res.content }
  }

  // --- Separate per-conversation library chat storage (never mixed into normal Harness history) ---

  #chatFile(conversationId) {
    return path.join(this.engine.conversations.directory(conversationId), 'library-chat.json')
  }

  async chatHistory(conversationId) {
    return readJson(this.#chatFile(conversationId), [])
  }

  async chatView(conversationId) {
    const conversation = await this.engine.snapshot(conversationId)
    const libraryTurns = await this.chatHistory(conversationId)
    return { ...conversation, libraryTurns }
  }

  async askInChat(conversationId, { text, sourceId = '', docId = '', token = null, selectedRefs = null, redact = false, redactFn = null }) {
    if (this.activeChatIds.has(conversationId)) throw new Error('请等待上一条知识库问答完成')
    this.activeChatIds.add(conversationId)
    try {
      const conversation = await this.engine.snapshot(conversationId)
      if (conversation.run) throw new Error('当前对话正在运行 Agent 任务，请稍候')
      const history = await this.chatHistory(conversationId)

      let outcome
      let effectiveQuery = String(text || '').trim()
      if (token) {
        outcome = await this.confirmCustomAsk({ token, selectedRefs, redact, redactFn })
        effectiveQuery = effectiveQuery || outcome.query || ''
      } else {
        const recent = history.slice(-2).map(item => ({ question: item.query, answer: item.answer }))
        outcome = await this.ask({ query: effectiveQuery, sourceId, docId, history: recent })
        if (outcome.preview) return { preview: outcome.preview }
      }

      const docTitle = docId ? (this.store.getDocumentDetail(docId)?.title || '') : ''
      const sourceName = docTitle || (sourceId ? (this.store.getSource(sourceId)?.name || '') : '')
      const turn = {
        id: randomUUID(),
        after: conversation.messages.length,
        query: effectiveQuery,
        sourceId,
        docId,
        sourceName,
        answer: outcome.answer,
        cited: outcome.cited,
        redacted: Boolean(outcome.redacted),
        modelId: outcome.modelId,
        exportToken: outcome.exportToken,
        statistics: outcome.statistics || null,
        table: outcome.table || null,
        hits: (outcome.hits || []).map(h => ({
          ref: h.ref,
          docId: h.docId,
          sourceName: h.sourceName,
          title: h.title,
          ext: h.ext,
          location: h.location,
          text: h.text,
        })),
        createdAt: Date.now(),
      }
      await writeJson(this.#chatFile(conversationId), [...history, turn])
      if (!history.length && !conversation.messages.length && conversation.title === '新对话') {
        conversation.title = effectiveQuery.replace(/\s+/g, ' ').slice(0, 40)
        await this.engine.conversations.save(conversation)
      }
      return { turn }
    } finally {
      this.activeChatIds.delete(conversationId)
    }
  }
}
