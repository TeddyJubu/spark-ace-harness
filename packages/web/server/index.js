import fs from 'node:fs/promises'
import path from 'node:path'
import { randomBytes, randomUUID, timingSafeEqual } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { Hono } from 'hono'
import { getCookie, setCookie } from 'hono/cookie'
import { streamSSE } from 'hono/streaming'
import { secureHeaders } from 'hono/secure-headers'
import { serve } from '@hono/node-server'
import { serveStatic } from '@hono/node-server/serve-static'
import { RESPONSE_ALREADY_SENT } from '@hono/node-server/utils/response'
import open from 'open'
import { pickNativePath } from './pick-native-path.js'
import { openPrivacyService } from './privacy.js'
import { checkPrivacyApi, resolvePrivacyApi } from './privacy-api.js'
import { SparkACEHarness } from '@sparkaceharness/core'
import { languageFrom, noticeText } from '@sparkaceharness/core/locale'

export const WEB_ROOT = fileURLToPath(new URL('..', import.meta.url))
const DIST = path.join(WEB_ROOT, 'dist')
const COOKIE = 'sparkaceharness_session'
const LOOPBACK = new Set(['127.0.0.1', 'localhost', '[::1]'])
// Streaming deltas reach the browser in one event per frame; a comment line keeps idle streams open.
const FRAME_MS = 16
const HEARTBEAT_MS = 15_000

const sameToken = (value, token) => typeof value === 'string' && value.length === token.length && timingSafeEqual(Buffer.from(value), Buffer.from(token))

/** Every connected browser tab receives the same events. */
function eventHub() {
  const clients = new Set()
  const emit = (event, data) => Promise.allSettled([...clients].map(stream => stream.writeSSE({ event, data: JSON.stringify(data) })
    .catch(error => { clients.delete(stream); throw error })))
  return { clients, emit }
}

/** The engine's calls, as the browser makes them. */
function engineApi({ engine, hub, uploadsDir, privacy }) {
  const stream = async (conversationId, text, files) => {
    let batch = [], timer = null
    const flush = () => { timer = null; if (batch.length) { void hub.emit('run-events', { conversationId, events: batch }); batch = [] } }
    try {
      for await (const event of engine.send({ conversationId, text, files })) {
        batch.push(event)
        if (!/delta$/.test(event.type)) flush()
        else timer ??= setTimeout(flush, FRAME_MS)
      }
    } finally {
      clearTimeout(timer); flush()
      await Promise.all(files.filter(file => path.dirname(path.dirname(file)) === uploadsDir).map(file => fs.rm(path.dirname(file), { recursive: true, force: true })))
    }
  }
  return {
    async bootstrap() {
      return { settings: engine.settings(), skills: await engine.skills(), templates: await engine.templates.list(), models: await engine.models.state(), conversations: await engine.conversations.list() }
    },
    conversations: () => engine.conversations.list(),
    conversation: id => engine.knowledge.chatView(id),
    // Local Knowledge Library APIs (isolated from normal Harness runs)
    kbOverview: () => engine.knowledge.overview(),
    kbPrepareFolder: (folderPath, name) => engine.knowledge.prepareFolder(folderPath, name),
    kbAddFolder: (folderPath, name) => engine.knowledge.addFolder(folderPath, name),
    kbPrepareMailFolder: (folderPath, name) => engine.knowledge.prepareMailFolder(folderPath, name),
    kbAddMailFolder: (folderPath, name) => engine.knowledge.addMailFolder(folderPath, name),
    kbPrepareWeb: (url, opts) => engine.knowledge.prepareWeb(url, opts),
    kbAddWeb: (url, name) => engine.knowledge.addWebSource(url, name),
    kbBrowserLogin: url => engine.knowledge.browserLogin(url),
    kbAddBrowserWeb: (url, name) => engine.knowledge.addBrowserSource(url, name),
    kbDiscoverConnectors: () => engine.knowledge.discoverConnectors(),
    kbConnectorChildren: (connectorId, scope) => engine.knowledge.listConnectorChildren(connectorId, scope),
    kbAddConnectorSource: params => engine.knowledge.addConnectorSource(params),
    kbBuildKnowledge: sourceIds => engine.knowledge.buildKnowledge(sourceIds),
    kbImportSamples: () => engine.knowledge.importSamples(),
    kbSyncSource: id => engine.knowledge.syncSource(id),
    kbSetSourceEnabled: (id, enabled) => engine.knowledge.setSourceEnabled(id, enabled),
    kbRemoveSource: id => engine.knowledge.removeSource(id),
    kbDocuments: params => engine.knowledge.listDocuments(params),
    kbDocumentDetail: docId => engine.knowledge.getDocumentDetail(docId),
    kbDistillNote: docId => engine.knowledge.distillDocumentNote(docId),
    kbStartDistill: params => engine.knowledge.startDistill(params),
    kbStopDistill: () => engine.knowledge.stopDistill(),
    kbDistillStatus: () => engine.knowledge.getDistillStatus(),
    kbDeleteNote: docId => engine.knowledge.deleteDocumentNote(docId),
    kbTopics: () => engine.knowledge.listTopics(),
    kbSaveTopic: params => engine.knowledge.createOrRefreshTopic(params),
    kbDeleteTopic: id => engine.knowledge.deleteTopic(id),
    kbMailThreads: params => engine.knowledge.mailThreads(params),
    kbMailDecisions: params => engine.knowledge.mailDecisions(params),
    kbMailEvidence: docId => engine.knowledge.mailEvidence(docId),
    kbStatistics: params => engine.knowledge.statistics(params),
    kbSearch: params => engine.knowledge.search(params),
    kbAsk: params => engine.knowledge.ask(params),
    kbConfirmAsk: params => engine.knowledge.confirmCustomAsk({
      ...params,
      redactFn: text => privacy.redact({ text, format: 'txt' }),
    }),
    kbExport: params => engine.knowledge.exportAnswer(params),
    kbSaveNoteDoc: params => engine.knowledge.saveNoteDocument(params),
    kbSaveRefreshPlan: patch => engine.knowledge.saveRefreshPlan(patch),
    kbChatAsk: (conversationId, params) => engine.knowledge.askInChat(conversationId, {
      ...params,
      redactFn: text => privacy.redact({ text, format: 'txt' }),
    }),
    createConversation: workspace => engine.createConversation({ workspace: workspace ?? undefined }),
    removeConversation: id => engine.conversations.remove(id),
    renameConversation: (id, title) => engine.renameConversation(id, title),
    send(conversationId, text, files) { stream(conversationId, text, files).catch(error => hub.emit('run-error', { conversationId, message: error.message })) },
    readPrivacySettings: () => privacy.readSettings(),
    privacyStatus: progressId => privacy.status(progressId),
    preparePrivacyEnvironment: () => privacy.prepareEnvironment(),
    downloadPrivacyPackage: () => privacy.downloadPackage(),
    cancelPrivacyPackageDownload: () => privacy.cancelPackageDownload(),
    removePrivacyPackage: () => privacy.removePackage(),
    savePrivacySettings: settings => privacy.saveSettings(settings),
    redactText: request => privacy.redact(request),
    respond: (id, value) => engine.respond(id, value),
    stop: conversationId => engine.stop(conversationId),
    steer: (conversationId, text) => engine.steer(conversationId, text),
    updateSettings: patch => engine.updateSettings(patch),
    models: () => engine.models.state(),
    moveModelDirectory: parent => engine.models.moveDirectory(parent),
    installModel: (id, from) => engine.installModel(id, { from }),
    // Local models one step at a time, as the models section offers them. A download runs in the
    // background and reports through the `models` event; the others answer when done.
    downloadModel(id) { void engine.models.download(id) },
    downloadDraft: id => engine.models.downloadDraft(id),
    cancelDownload: id => engine.models.cancelDownload(id),
    reuseModel: id => engine.models.reuse(id),
    importModel: (id, from) => engine.models.importFile(id, from),
    configureModel: (id, settings) => engine.models.configure(id, settings),
    disableModel: id => engine.models.disable(id),
    removeModel: id => engine.models.remove(id),
    startModel: id => engine.models.start(id),
    stopModels: () => engine.models.stop(),
    modelDevices: () => engine.models.devices().catch(() => []),
    // Skills: built-in and the user's own (Agent Skills directories under the data directory).
    skills: () => engine.skills(),
    skillRuntime: () => engine.pythonStatus,
    setSkillEnabled: (id, enabled) => engine.setSkillEnabled(id, enabled),
    installSkill: source => engine.installSkill(source),
    createSkill: skill => engine.createSkill(skill),
    removeSkill: id => engine.removeSkill(id),
    // MCP servers, connected by the agent kernel in every run.
    mcpServers: () => engine.mcp.list(),
    mcpStatus: () => engine.mcp.status(),
    saveMcpServer: (name, entry, previous) => engine.mcp.save(name, entry, previous ?? name),
    removeMcpServer: name => engine.mcp.remove(name),
    setMcpServerEnabled: (name, enabled) => engine.mcp.setEnabled(name, enabled),
    mcpLogin: name => engine.mcp.login(name),
    mcpLogout: name => engine.mcp.logout(name),
    // Standing instructions and prompt templates.
    instructions: () => engine.instructions.get(),
    saveInstructions: text => engine.instructions.save(text),
    templates: () => engine.templates.list(),
    saveTemplate: (template, previous) => engine.templates.save(template, previous ?? template.name),
    removeTemplate: name => engine.templates.remove(name),
    async openPath(target) { await open(target) },
    /** Opens one of the folders the user adds to (skills, templates, MCP config), creating it first. */
    async openFolder(kind) {
      const folders = { skills: engine.skillLibrary.directory, templates: engine.templates.directory, mcp: engine.mcp.directory }
      if (!Object.hasOwn(folders, kind)) throw new Error('未知文件夹：' + kind)
      await fs.mkdir(folders[kind], { recursive: true })
      await open(folders[kind])
    },
  }
}

function createApp({ engine, hub, token, uploadsDir, frontend, privacy }) {
  const api = engineApi({ engine, hub, uploadsDir, privacy })
  const app = new Hono()
  const unauthenticatedNotice = (c, text) => noticeText(text, languageFrom(c.req.header('accept-language')?.split(',')[0]))

  // DNS rebinding: a page on another origin that resolves to 127.0.0.1 still sends its own Host.
  app.use('*', async (c, next) => {
    const host = c.req.header('host')
    if (!host || !LOOPBACK.has(new URL(`http://${host}`).hostname)) return c.text(unauthenticatedNotice(c, '只接受本机地址访问'), 403)
    await next()
  })

  app.get('/auth', c => {
    if (!sameToken(c.req.query('token'), token)) return c.text(unauthenticatedNotice(c, '链接无效或已过期：请使用终端里本次启动打印的链接'), 401)
    setCookie(c, COOKIE, token, { httpOnly: true, sameSite: 'Strict', path: '/' })
    return c.redirect('/')
  })

  app.use('*', async (c, next) => {
    if (!sameToken(getCookie(c, COOKIE), token)) return c.text(unauthenticatedNotice(c, '请使用终端里本次启动打印的链接打开 SparkACEHarness'), 401)
    await next()
  })

  let activePicker
  app.post('/api/call/pickPath', async c => {
    const picker = new AbortController()
    const signal = AbortSignal.any([picker.signal, c.req.raw.signal])
    try {
      const { args: [options] } = await c.req.json()
      if (signal.aborted) return c.json({ result: null })
      activePicker?.abort()
      activePicker = picker
      return c.json({ result: await pickNativePath(options, signal) })
    } catch (error) {
      if (signal.aborted) return c.json({ result: null })
      return c.json({ error: error.message }, 500)
    } finally {
      if (activePicker === picker) activePicker = undefined
    }
  })

  app.post('/api/call/:method', async c => {
    const method = c.req.param('method')
    if (!Object.hasOwn(api, method)) return c.json({ error: '未知接口：' + method }, 404)
    const { args } = await c.req.json()
    try { return c.json({ result: (await api[method](...args)) ?? null }) } catch (error) { return c.json({ error: error.message }, 500) }
  })

  app.post('/api/uploads', async c => {
    const body = await c.req.parseBody({ all: true })
    const paths = []
    for (const file of [body.files].flat()) {
      const directory = path.join(uploadsDir, randomUUID())
      await fs.mkdir(directory, { recursive: true })
      const target = path.join(directory, path.basename(file.name))
      await fs.writeFile(target, Buffer.from(await file.arrayBuffer()))
      paths.push(target)
    }
    return c.json({ paths })
  })

  app.post('/api/knowledge/upload', async c => {
    try {
      const body = await c.req.parseBody({ all: true })
      const rawFiles = [body.files].flat().filter(Boolean)
      const files = await Promise.all(rawFiles.map(async file => ({
        name: file.name,
        buffer: Buffer.from(await file.arrayBuffer()),
      })))
      const result = await engine.knowledge.uploadFilesToDefault(files)
      return c.json({ result })
    } catch (error) {
      return c.json({ error: error.message }, 400)
    }
  })

  app.get('/api/conversations/:id/artifact', async c => {
    const rel = String(c.req.query('path') || '').trim()
    if (!rel) return c.text('Missing path', 400)
    try {
      const conversation = await engine.snapshot(c.req.param('id'))
      const root = await fs.realpath(conversation.workspace)
      const resolved = await fs.realpath(path.isAbsolute(rel) ? rel : path.resolve(root, rel))
      if (resolved !== root && !resolved.startsWith(root + path.sep)) {
        return c.text('Outside workspace', 403)
      }
      const stat = await fs.stat(resolved)
      if (!stat.isFile()) return c.text('Not a file', 400)
      const bytes = await fs.readFile(resolved)
      const name = path.basename(resolved)
      const asciiName = name.replace(/[^\x20-\x7E]/g, '_').replace(/["\\]/g, '_') || 'artifact'
      c.header('Content-Type', 'application/octet-stream')
      c.header('Content-Disposition', `attachment; filename="${asciiName}"; filename*=UTF-8''${encodeURIComponent(name)}`)
      return c.body(bytes)
    } catch (error) {
      return c.text(error.message || 'Not found', 404)
    }
  })

  app.get('/api/events', c => streamSSE(c, async stream => {
    hub.clients.add(stream)
    stream.onAbort(() => { hub.clients.delete(stream) })
    await stream.writeSSE({ event: 'connected', data: '{}' })
    if (engine.knowledge.buildState.running) {
      await stream.writeSSE({ event: 'kb-build', data: JSON.stringify(engine.knowledge.buildState) })
    }
    if (engine.knowledge.distillState.running) {
      await stream.writeSSE({ event: 'kb-distill', data: JSON.stringify(engine.knowledge.distillState) })
    }
    while (!stream.aborted) { await stream.sleep(HEARTBEAT_MS); if (!stream.aborted) await stream.write(': heartbeat\n\n') }
  }))

  // Development: Vite answers on the Node response directly (modules, HMR client, index.html).
  if (frontend) app.use('*', c => new Promise((resolve, reject) => {
    c.env.outgoing.once('close', () => resolve(RESPONSE_ALREADY_SENT))
    frontend.middlewares(c.env.incoming, c.env.outgoing, error => error ? reject(error) : resolve(c.text('Not found', 404)))
  }))
  else {
    app.use('*', secureHeaders({ contentSecurityPolicy: { defaultSrc: ["'self'"], styleSrc: ["'self'", "'unsafe-inline'"], imgSrc: ["'self'", 'data:', 'blob:'], fontSrc: ["'self'", 'data:'], connectSrc: ["'self'"] } }))
    app.use('*', serveStatic({ root: DIST }))
    app.get('*', serveStatic({ path: path.join(DIST, 'index.html') }))
  }
  return app
}

/**
 * Serves the web UI on 127.0.0.1 and opens it in the browser. Access needs the one-time link printed
 * at startup: it trades the token for an HttpOnly cookie. `dev` serves the source through Vite with HMR.
 */
export async function startWeb({ dataDir, resourcesDir, port, openBrowser, dev }) {
  if (!dev && !await fs.stat(path.join(DIST, 'index.html')).then(() => true, () => false)) throw new Error(`缺少网页构建产物 ${DIST}：请先运行 pnpm --filter @sparkaceharness/web build`)
  const uploadsDir = path.join(dataDir, 'uploads')
  await fs.rm(uploadsDir, { recursive: true, force: true })
  const hub = eventHub()
  let modelsTimer = null
  const engine = await SparkACEHarness.open({ dataDir, resourcesDir, onModelsChange() {
    modelsTimer ??= setTimeout(async () => { modelsTimer = null; void hub.emit('models', await engine.models.state()) }, 200)
  } })
  engine.warmUp()
  engine.knowledge.onBuildChange(state => { void hub.emit('kb-build', state) })
  engine.knowledge.onDistillChange(state => { void hub.emit('kb-distill', state) })
  const token = randomBytes(32).toString('base64url')
  const frontend = dev ? { middlewares: null } : null
  const privacy = await openPrivacyService({
    dataDir, resourcesDir,
    isChatBusy: () => engine.runs.size > 0,
    getLocalBase: () => engine.models.filename(engine.models.model('spark-x2.6-1.7b')),
    resolveApi: () => resolvePrivacyApi(engine.settings().model),
    checkApi: checkPrivacyApi,
  })
  const app = createApp({ engine, hub, token, uploadsDir, frontend, privacy })
  const server = await new Promise(resolve => { const instance = serve({ fetch: app.fetch, hostname: '127.0.0.1', port }, () => resolve(instance)) })
  if (dev) {
    const { createServer } = await import('vite')
    const vite = await createServer({ configFile: path.join(WEB_ROOT, 'vite.config.js'), server: { middlewareMode: true, hmr: { server } }, appType: 'spa' })
    frontend.middlewares = vite.middlewares
    server.once('close', () => { void vite.close() })
  }
  const url = `http://127.0.0.1:${server.address().port}/auth?token=${token}`
  privacy.prepareEnvironment()
  if (openBrowser) await open(url)
  return {
    url,
    async close() {
      clearTimeout(modelsTimer)
      await new Promise(resolve => { server.close(resolve); server.closeAllConnections() })
      await Promise.all([engine.close(), privacy.close()])
    },
  }
}
