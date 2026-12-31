import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'
import { buildFtsQuery, tokenizeForIndex } from '../src/knowledge/tokenize.js'
import { KnowledgeStore } from '../src/knowledge/store.js'
import {
  canonicalRoot,
  extractHtmlMarkdown,
  isPublicIp,
  scanLocalFolder,
  validatePublicWebUrl,
} from '../src/knowledge/ingest.js'
import { KnowledgeService } from '../src/knowledge/service.js'
import { parseJsonObject, preferEnglish, validateFacts } from '../src/knowledge/synthesizer.js'
import { safeBrowserUrl, sameDocumentUrl } from '../src/knowledge/browser.js'
import { extractMhtmlDocument } from '../src/knowledge/mail.js'
import { ConversationStore } from '../src/engine/store.js'
import { deliverableProblem } from '../src/policy/delivery-check.js'
import { LlamaRuntime } from '../src/model/llama-runtime.js'
import { noticeText } from '../src/locale.js'

test('parseJsonObject extracts the first balanced JSON object even with trailing text or braces', () => {
  const raw = '{"summary":"结论 {内部括号}","points":[{"kind":"共识","text":"ok","refs":[1]}]} 补充说明 {"extra":true}'
  const parsed = parseJsonObject(raw)
  assert.equal(parsed.summary, '结论 {内部括号}')
  assert.equal(parsed.points.length, 1)
})

test('tokenizer handles Chinese, short 2-char terms, and English identifiers cleanly', () => {
  const indexed = tokenizeForIndex('星港项目二期算力预算上限38.5万元 FIN-2026-0891')
  assert.ok(indexed.includes('星港'))
  assert.ok(indexed.includes('预算'))
  assert.ok(indexed.includes('fin'))
  assert.ok(indexed.includes('0891'))

  const { terms, ftsQuery } = buildFtsQuery('请问星港项目的预算上限是多少？')
  assert.ok(terms.includes('星港'))
  assert.ok(terms.includes('预算'))
  assert.ok(ftsQuery.includes('"预算"'))
})

test('defuddle extracts clean Markdown from noisy HTML pages', async () => {
  const html = `<!doctype html><html><head><title>Spark-ACE Architecture</title></head><body>
    <nav><a href="/">Home</a><a href="/pricing">Pricing</a></nav>
    <article><h1>Edge-Native Harness</h1><p>Spark-X2.6-1.7B achieves 90% office usability offline on a laptop.</p></article>
    <footer>Copyright 2026</footer>
  </body></html>`
  const extracted = await extractHtmlMarkdown(html, 'https://example.org/arch')
  assert.equal(extracted.title, 'Spark-ACE Architecture')
  assert.match(extracted.content, /90% office usability offline/)
})

test('URL and IP guards block private networks, localhost, credentials, and non-HTTPS', () => {
  assert.equal(isPublicIp('8.8.8.8'), true)
  assert.equal(isPublicIp('127.0.0.1'), false)
  assert.equal(isPublicIp('10.0.0.5'), false)
  assert.equal(isPublicIp('192.168.1.1'), false)
  assert.equal(isPublicIp('169.254.169.254'), false)
  assert.equal(isPublicIp('172.16.0.1'), false)
  assert.equal(isPublicIp('::1'), false)

  assert.equal(validatePublicWebUrl('https://docs.example.org/guide').href, 'https://docs.example.org/guide')
  for (const bad of [
    'http://docs.example.org/guide',
    'https://localhost/secret',
    'https://127.0.0.1/secret',
    'https://user:pass@docs.example.org/',
    'https://docs.example.org:8443/internal',
  ]) {
    assert.throws(() => validatePublicWebUrl(bad))
  }
})

test('canonicalRoot resolves macOS/OS temp aliases while scanLocalFolder blocks nested symlinks', async t => {
  const base = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-symlink-'))
  t.after(() => fs.rm(base, { recursive: true, force: true }))

  const notesDir = path.join(base, 'notes')
  const outsideDir = path.join(base, 'outside')
  await fs.mkdir(notesDir)
  await fs.mkdir(outsideDir)
  await fs.writeFile(path.join(notesDir, 'ok.md'), 'Project Orbit ships in May', 'utf8')
  const secretPath = path.join(outsideDir, 'secret.txt')
  await fs.writeFile(secretPath, 'TOP_SECRET_CANARY', 'utf8')

  try {
    await fs.symlink(secretPath, path.join(notesDir, 'escape.txt'))
    await fs.symlink(outsideDir, path.join(notesDir, 'escape-dir'))
  } catch {
    return t.skip('Symlink creation unavailable in this environment')
  }

  const root = await canonicalRoot(notesDir)
  const files = await scanLocalFolder(root)
  assert.deepEqual(files.map(f => f.relPath), ['ok.md'])
})

test('KnowledgeStore persists sources, incremental docs, BM25 FTS5 search, notes, and topics', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-store-'))
  const store = new KnowledgeStore(path.join(dir, 'library.db'))
  t.after(async () => {
    store.close()
    await fs.rm(dir, { recursive: true, force: true })
  })

  const src = store.createSource({ kind: 'folder', name: '项目文档', uri: path.join(dir, 'docs') })
  const doc1 = store.upsertDocument(src.id, {
    relPath: '周报.md',
    title: '星港项目周报.md',
    ext: '.md',
    sizeBytes: 120,
    mtimeMs: 1000,
    sha256: 'sha1',
    chunks: [{ location: '正文', text: '星港项目二期计划于2026年12月30日上线，项目负责人为陈明远。' }],
  })
  const doc2 = store.upsertDocument(src.id, {
    relPath: '预算.txt',
    title: '预算审批单.txt',
    ext: '.txt',
    sizeBytes: 90,
    mtimeMs: 1000,
    sha256: 'sha2',
    chunks: [{ location: '正文', text: '星港项目二期算力预算上限为38.5万元，审批单号FIN-2026-0891。' }],
  })
  store.refreshSourceStats(src.id, null)

  const hits = store.searchChunks({ query: '星港项目预算上限是多少', limit: 5 })
  assert.ok(hits.length >= 1)
  assert.equal(hits[0].title, '预算审批单.txt')

  // Short 2-char Chinese query must match
  const shortHits = store.searchChunks({ query: '上线', limit: 5 })
  assert.equal(shortHits.length, 1)
  assert.equal(shortHits[0].title, '星港项目周报.md')

  // Disabling source excludes it from search immediately
  store.setSourceEnabled(src.id, false)
  assert.equal(store.searchChunks({ query: '预算', limit: 5 }).length, 0)
  store.setSourceEnabled(src.id, true)

  // Save notes & synthesize topic; updating source doc marks note & topic stale
  store.saveNote(doc1, { docSha256: 'sha1', modelId: 'local-1.7b', summary: '二期12月30日上线', tags: ['星港'], facts: [] })
  store.saveNote(doc2, { docSha256: 'sha2', modelId: 'local-1.7b', summary: '预算上限38.5万', tags: ['预算'], facts: [] })
  const topicId = store.saveTopic({
    name: '星港全景',
    modelId: 'local-1.7b',
    summary: '上线与预算已明确',
    points: [{ kind: '共识', text: '12月30日上线且预算38.5万', refs: [1, 2] }],
    docIds: [doc1, doc2],
  })
  assert.equal(store.listTopics().find(x => x.id === topicId)?.stale, false)

  // Updating doc1 content invalidates topic & marks note stale
  store.upsertDocument(src.id, {
    relPath: '周报.md',
    title: '星港项目周报.md',
    ext: '.md',
    sizeBytes: 130,
    mtimeMs: 2000,
    sha256: 'sha1-updated',
    chunks: [{ location: '正文', text: '星港项目二期调整为2027年1月5日上线。' }],
  })
  assert.equal(store.getDocumentDetail(doc1).note.stale, true)
  assert.equal(store.listTopics().find(x => x.id === topicId)?.stale, true)
})

test('KnowledgeService end-to-end: upload, sample import, local Q&A, note/topic distillation, custom redaction preview, and isolated chat', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-service-'))
  let modelServer = null
  let kb = null
  t.after(async () => {
    try { kb?.close() } finally {
      try {
        if (modelServer) {
          modelServer.closeAllConnections()
          await new Promise(resolve => modelServer.close(resolve))
        }
      } finally {
        await fs.rm(dir, { recursive: true, force: true })
      }
    }
  })

  // Stand-in local & custom OpenAI-compatible model server
  const receivedBodies = []
  modelServer = createServer(async (req, res) => {
    let raw = ''
    for await (const chunk of req) raw += chunk
    const body = JSON.parse(raw)
    receivedBodies.push(body)
    const sys = body.messages[0]?.content || ''
    let content = '根据资料，星港项目二期预算上限为 38.5 万元 [1]。'
    if (sys.includes('结构化知识笔记')) {
      content = JSON.stringify({
        summary: '本文记录了星港项目二期的关键节点与负责人。',
        tags: ['星港项目', '里程碑'],
        facts: [{ kind: '决策', text: '目标上线日期为2026年12月30日', ref: 1, quote: '目标上线日期：2026年12月30日' }],
      })
    } else if (sys.includes('跨文档主题综合助手')) {
      content = JSON.stringify({
        summary: '跨文档确认了上线节点与预算边界。',
        points: [{ kind: '共识', text: '项目二期预算 38.5 万、12月30日上线', refs: [1, 2] }],
      })
    }
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ choices: [{ message: { content } }] }))
  })
  await new Promise(resolve => modelServer.listen(0, '127.0.0.1', resolve))
  const baseUrl = `http://127.0.0.1:${modelServer.address().port}/v1`

  const conversations = new ConversationStore(dir)
  let activeModel = { source: 'local', id: 'spark-x2.6-1.7b' }
  const fakeEngine = {
    dataDir: dir,
    conversations,
    python: null,
    pythonStatus: { state: 'idle' },
    settings: () => ({ model: activeModel }),
    models: {
      endpoint: () => ({ baseUrl, modelId: 'spark-x2.6-1.7b', providerKey: 'local-key', outputTokenLimit: 4096 }),
    },
    snapshot: id => conversations.get(id),
  }

  kb = new KnowledgeService(fakeEngine)
  kb.defaultDocsDir = path.join(dir, 'default-docs')
  await kb.initialize()

  // 1. Import samples + upload custom file to default knowledge folder
  await kb.importSamples()
  const uploaded = await kb.uploadFilesToDefault([
    { name: '架构说明.md', buffer: Buffer.from('# 架构说明\n端侧模型运行于离线环境，默认零云端外发。', 'utf8') },
  ])
  assert.deepEqual(uploaded.saved, ['架构说明.md'])
  const overview = kb.overview()
  assert.equal(overview.stats.docCount, 4)

  // 2. Local model Q&A with citations
  const qa = await kb.ask({ query: '星港项目预算上限是多少？' })
  assert.equal(qa.cited, true)
  assert.ok(qa.hits.length >= 1)
  assert.match(qa.answer, /38\.5/)

  // 3. Distill 2 document notes + synthesize cross-doc topic
  const docs = kb.listDocuments({})
  const note1 = await kb.distillDocumentNote(docs[0].id)
  const note2 = await kb.distillDocumentNote(docs[1].id)
  assert.ok(note1.note.summary.length > 0)
  assert.ok(note2.note.summary.length > 0)
  const topic = await kb.createOrRefreshTopic({ name: '星港二期综合', docIds: [docs[0].id, docs[1].id] })
  assert.equal(topic.docs.length, 2)
  assert.ok(topic.points.length >= 1)

  // 4. Save Q&A as Markdown note back into default knowledge folder
  const savedNote = await kb.saveNoteDocument({ title: '预算结论沉淀', content: qa.answer, tags: ['预算'] })
  assert.ok(savedNote.fileName.endsWith('.md'))
  assert.equal(kb.overview().stats.docCount, 5)

  // 5. Switch to custom model -> requires preview & runs local redaction callback before egress
  activeModel = { source: 'custom', baseUrl, modelId: 'cloud-test', apiKey: 'k', contextWindow: 32768, outputTokenLimit: 4096 }
  const previewRes = await kb.ask({ query: '审批人周建华批准了多少预算？' })
  assert.ok(previewRes.preview?.token)
  const confirmed = await kb.confirmCustomAsk({
    token: previewRes.preview.token,
    selectedRefs: previewRes.preview.hits.map(h => h.ref),
    redact: true,
    redactFn: async text => ({ output: text.replaceAll('周建华', '[姓名_1]') }),
  })
  assert.equal(confirmed.redacted, true)
  const lastSent = JSON.stringify(receivedBodies.at(-1))
  assert.ok(!lastSent.includes('周建华'), 'Sensitive name must be redacted before egress')
  assert.ok(lastSent.includes('[姓名_1]'))

  // 6. Chat-mode library turns stay isolated from normal conversation.messages
  activeModel = { source: 'local', id: 'spark-x2.6-1.7b' }
  const conv = await conversations.create({ workspace: dir })
  const chatTurn = await kb.askInChat(conv.id, { text: '星港项目负责人是谁？' })
  assert.ok(chatTurn.turn?.answer)
  const rawConv = await conversations.get(conv.id)
  assert.equal(rawConv.messages.length, 0, 'Ordinary harness transcript must stay untouched')
  const view = await kb.chatView(conv.id)
  assert.equal(view.libraryTurns.length, 1)
})

test('Python helper extracts Office docs and exports deliverable-validated docx/xlsx when managed Python exists', async t => {
  const managedPy = path.join(os.homedir(), '.sparkaceharness', 'runtime', 'python', 'bin', 'python')
  const hasPy = await fs.stat(managedPy).then(() => true, () => false)
  if (!hasPy) return t.skip('Managed Python runtime not provisioned on this runner')

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-office-'))
  const kb = new KnowledgeService({
    dataDir: dir,
    conversations: new ConversationStore(dir),
    python: { pythonExecutable: managedPy, prepare: async () => {} },
    pythonStatus: { state: 'ready' },
    settings: () => ({ model: { source: 'local', id: 'spark-x2.6-1.7b' } }),
    models: {},
    snapshot: async () => ({}),
  })
  kb.defaultDocsDir = path.join(dir, 'default-docs')
  t.after(async () => {
    kb.close()
    await fs.rm(dir, { recursive: true, force: true })
  })
  await kb.initialize()

  const docx = await kb.exportAnswer({
    format: 'docx',
    title: '星港项目简报',
    question: '预算上限是多少？',
    answer: '预算上限为 38.5 万元 [1]。',
    citations: [{ sourceName: '示例', title: '预算审批单.txt', location: '正文', text: '预算上限：38.5万元' }],
  })
  assert.equal(deliverableProblem(docx.name, Buffer.from(docx.content, 'base64')), null)

  const xlsx = await kb.exportAnswer({
    format: 'xlsx',
    title: '星港项目台账',
    question: '预算上限是多少？',
    answer: '预算上限为 38.5 万元 [1]。',
    citations: [{ sourceName: '示例', title: '预算审批单.txt', location: '正文', text: '预算上限：38.5万元' }],
  })
  assert.equal(deliverableProblem(xlsx.name, Buffer.from(xlsx.content, 'base64')), null)

  // Now feed the generated .docx & .xlsx right back into defaultDocsDir and verify full binary extraction + FTS5 search!
  await kb.uploadFilesToDefault([
    { name: '回流测试简报.docx', buffer: Buffer.from(docx.content, 'base64') },
    { name: '回流测试台账.xlsx', buffer: Buffer.from(xlsx.content, 'base64') },
  ])
  const docxHit = kb.search({ query: '38.5 万元' })
  assert.ok(docxHit.hits.some(h => h.title === '回流测试简报.docx'))
  assert.ok(docxHit.hits.some(h => h.title === '回流测试台账.xlsx'))
})

test('pure-Node EML/MHTML indexing works without Python, groups threads, finds decisions, and computes general daily metrics', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-mail-metrics-'))
  let kb = null
  t.after(async () => {
    try { kb?.close() } finally {
      await fs.rm(dir, { recursive: true, force: true })
    }
  })
  const mailDir = path.join(dir, 'mail-archive')
  await fs.mkdir(mailDir, { recursive: true })

  const eml1 = [
    'Subject: =?UTF-8?B?5pif5riv5pel5oqlIDIwMjYtMTItMDE=?=',
    'From: alice@example.com',
    'To: team@example.com',
    'Date: Tue, 01 Dec 2026 10:00:00 +0800',
    'Message-ID: <m1@example.com>',
    'Content-Type: text/plain; charset=utf-8',
    '',
    '统计日期：2026-12-01',
    '新增用户：120',
    '当日UV：980',
    '累计用户：5000',
    '回款金额：42.5万元',
  ].join('\r\n')

  const eml2 = [
    'Subject: Re: =?UTF-8?B?5pif5riv5pel5oqlIDIwMjYtMTItMDE=?=',
    'From: bob@example.com',
    'To: alice@example.com',
    'Date: Tue, 01 Dec 2026 18:00:00 +0800',
    'Message-ID: <m2@example.com>',
    'In-Reply-To: <m1@example.com>',
    'References: <m1@example.com>',
    'Content-Type: text/plain; charset=utf-8',
    '',
    '统计日期：2026-12-01',
    '新增用户：135',
    '当日UV：980',
    '经评审决定采用端侧轻量方案并于周五前发布。',
  ].join('\r\n')

  const eml3 = [
    'Subject: 星港日报 2026-12-03',
    'From: alice@example.com',
    'To: team@example.com',
    'Date: Thu, 03 Dec 2026 10:00:00 +0800',
    'Message-ID: <m3@example.com>',
    'Content-Type: text/plain; charset=utf-8',
    '',
    '统计日期：2026-12-03',
    '新增用户：200',
    '当日UV：1100',
    '累计用户：5335',
    '回款金额：60万元',
  ].join('\r\n')

  await fs.writeFile(path.join(mailDir, '01.eml'), eml1, 'utf8')
  await fs.writeFile(path.join(mailDir, '02.eml'), eml2, 'utf8')
  await fs.writeFile(path.join(mailDir, '03.eml'), eml3, 'utf8')

  let pythonPrepareCalled = false
  kb = new KnowledgeService({
    dataDir: dir,
    conversations: new ConversationStore(dir),
    python: { prepare: async () => { pythonPrepareCalled = true } },
    pythonStatus: { state: 'idle' },
    settings: () => ({ model: { source: 'local', id: 'spark-x2.6-1.7b' } }),
    models: {},
    snapshot: async () => ({ messages: [], title: '新对话' }),
  })
  kb.defaultDocsDir = path.join(dir, 'default-docs')
  await kb.initialize()

  // Two-stage prepare -> build
  const staged = await kb.prepareMailFolder(mailDir, '项目邮件')
  assert.equal(staged.fileCount, 3)
  assert.equal(staged.source.status, 'pending')

  const built = await kb.buildKnowledge()
  assert.equal(built.built.length, 1)
  assert.equal(pythonPrepareCalled, false, 'EML indexing must not trigger managed Python preparation')
  assert.equal(kb.overview().stats.mailCount, 3)

  // Thread grouping & explicit decision detection
  const threads = kb.mailThreads({ sourceId: staged.source.id })
  assert.equal(threads.length, 2)
  const mainThread = threads.find(th => th.messageCount === 2)
  assert.ok(mainThread, 'Replied EMLs must group into a single thread')
  const decisions = kb.mailDecisions({ sourceId: staged.source.id })
  assert.ok(decisions.some(d => d.decision.includes('端侧轻量方案')))

  // General metrics: supports classic ops daily reports (新增/UV/累计) AND arbitrary metrics (回款金额)
  const opsStats = kb.statistics({ query: '统计2026-12-01到2026-12-03的新增和UV', sourceId: staged.source.id })
  assert.equal(opsStats.rows.length, 2)
  assert.equal(opsStats.missingDays, 1)
  assert.equal(opsStats.conflicts, 1)
  assert.equal(opsStats.summary.find(s => s.metric === '新增用户')?.sum, 335)
  assert.equal(opsStats.summary.find(s => s.metric === 'UV')?.sum, undefined, 'UV must not be summed')

  const finStats = kb.statistics({ query: '汇总回款金额趋势', sourceId: staged.source.id })
  assert.equal(finStats.summary.find(s => s.metric === '回款金额')?.sum, 102.5)

  // Ask automatically returns structured periodic table without requiring LLM
  const askRes = await kb.ask({ query: '请给我2026-12-01至2026-12-03的日报统计', sourceId: staged.source.id })
  assert.ok(askRes.table?.columns?.includes('新增用户'))
  assert.equal(askRes.statistics.missingDays, 1)

  // Pure-Node MHTML web archive extraction
  const mhtml = [
    'Subject: =?UTF-8?B?5YaF572R5paH5qGj?=',
    'Content-Type: multipart/related; boundary="b1"',
    '',
    '--b1',
    'Content-Type: text/html; charset=utf-8',
    '',
    '<html><head><title>内网研发规范</title></head><body><article><h1>内网研发规范</h1><p>所有接口必须通过契约校验并记录审计日志。</p></article></body></html>',
    '--b1--',
  ].join('\r\n')
  const parsedMhtml = await extractMhtmlDocument(Buffer.from(mhtml, 'utf8'))
  assert.equal(parsedMhtml.title, '内网研发规范')
  assert.match(parsedMhtml.sections[0].text, /契约校验/)
})

test('validateFacts drops hallucinated numbers and browser URL guard enforces safety without relaxing public SSRF', async () => {
  const sampled = [{ ref: 1, location: '正文', text: '预算上限为 38.5 万元，最终审批人周建华。' }]
  const checked = validateFacts([
    { kind: '事实', ref: 1, text: '预算上限为 38.5 万元', quote: '预算上限为 38.5 万元' },
    { kind: '事实', ref: 1, text: '预算上限为 99.9 万元', quote: '预算上限为 38.5 万元' },
    { kind: '事实', ref: 1, text: '审批人周建华', quote: '原文里根本不存在的引文' },
  ], sampled)
  assert.equal(checked.length, 1)
  assert.match(checked[0].text, /38\.5/)

  assert.throws(() => validatePublicWebUrl('https://10.1.2.3/wiki'), /公开/)
  assert.equal(safeBrowserUrl('https://intranet.corp/doc/1#top').href, 'https://intranet.corp/doc/1')
  assert.throws(() => safeBrowserUrl('https://intranet.corp/doc?token=abc'), /令牌/)
  assert.throws(() => safeBrowserUrl('https://user:pass@intranet.corp/doc'), /凭据/)
  assert.equal(sameDocumentUrl('https://a.test/doc/', 'https://a.test/doc'), true)
  assert.equal(sameDocumentUrl('https://a.test/doc', 'https://a.test/login'), false)
})

test('pluggable mail connector protocol discovers and ingests external sources cleanly', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-connector-'))
  let kb = null
  t.after(async () => {
    try { kb?.close() } finally {
      await fs.rm(dir, { recursive: true, force: true })
    }
  })
  const connDir = path.join(dir, 'connectors', 'demo-mail')
  await fs.mkdir(connDir, { recursive: true })
  await fs.writeFile(path.join(connDir, 'connector.json'), JSON.stringify({
    id: 'demo-mail',
    name: 'Demo Mail Connector',
    kind: 'mail',
    command: process.execPath,
    args: ['$DIR/adapter.mjs'],
  }))
  await fs.writeFile(path.join(connDir, 'adapter.mjs'), `
    let raw = ''
    process.stdin.setEncoding('utf8')
    process.stdin.on('data', c => { raw += c })
    process.stdin.on('end', () => {
      const req = JSON.parse(raw || '{}')
      if (req.op === 'discover') {
        process.stdout.write(JSON.stringify({ scopes: [{ id: 'inbox', label: 'Demo / 收件箱', count: 1, scope: { folder: 'inbox' } }] }))
      } else if (req.op === 'extract') {
        process.stdout.write(JSON.stringify({
          documents: [{
            relPath: 'inbox/msg1.eml',
            title: '连接器同步测试邮件',
            ext: '.eml',
            sha256: 'abc123',
            sections: [{ location: '邮件正文', text: '决定本周五上线可插拔邮件连接器。' }],
            mailMeta: { messageId: 'c1@demo', subject: '连接器同步测试邮件', sender: 'dev@demo', sentAt: 1735000000000, folder: 'inbox' }
          }]
        }))
      }
    })
  `)

  kb = new KnowledgeService({
    dataDir: dir,
    conversations: new ConversationStore(dir),
    python: { prepare: async () => {} },
    pythonStatus: { state: 'ready' },
    settings: () => ({ model: { source: 'local', id: 'spark-x2.6-1.7b' } }),
    models: {},
    snapshot: async () => ({ messages: [] }),
  })
  kb.defaultDocsDir = path.join(dir, 'default-docs')
  await kb.initialize()

  const discovered = await kb.discoverConnectors()
  assert.equal(discovered.length, 1)
  assert.equal(discovered[0].scopes[0].id, 'inbox')

  const src = await kb.addConnectorSource({ connectorId: 'demo-mail', scope: { folder: 'inbox' }, name: 'Demo / 收件箱' })
  assert.equal(src.docCount, 1)
  const decisions = kb.mailDecisions({ sourceId: src.id })
  assert.equal(decisions.length, 1)
  assert.match(decisions[0].decision, /可插拔邮件连接器/)
})

test('LlamaRuntime reports actionable errors on unsupported targets and missing manifests with English localization', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'llama-runtime-missing-'))
  t.after(() => fs.rm(dir, { recursive: true, force: true }))

  const unsupported = new LlamaRuntime({
    directory: path.join(dir, 'linux-x64'),
    root: dir,
    pin: { commit: 'abc', repository: 'x/y', targets: { 'other-target': { backends: ['cpu'] } } },
  })
  await assert.rejects(unsupported.executable(), err => {
    assert.match(err.message, /暂无预编译本地推理运行时/)
    const en = noticeText(err.message, 'en')
    assert.match(en, /No prebuilt local inference runtime is published for/)
    assert.match(en, /docs\/RELEASING\.md/)
    return true
  })

  const currentTarget = `${process.platform}-${process.arch}`
  const missingManifest = new LlamaRuntime({
    directory: path.join(dir, currentTarget),
    root: dir,
    pin: { commit: 'abc', repository: 'x/y', targets: { [currentTarget]: { backends: ['cpu'] } } },
  })
  await assert.rejects(missingManifest.revision(), err => {
    assert.match(err.message, /缺少本地推理运行时清单/)
    const en = noticeText(err.message, 'en')
    assert.match(en, /Local inference runtime manifest is missing/)
    assert.match(en, /pnpm runtime:fetch/)
    return true
  })
})

test('failed redaction remains fail-closed while preserving preview token for retry, single-doc filtering works, and English queries stay in English', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'kb-issue17-'))
  let modelServer = null
  let kb = null
  t.after(async () => {
    try { kb?.close() } finally {
      try {
        if (modelServer) {
          modelServer.closeAllConnections()
          await new Promise(resolve => modelServer.close(resolve))
        }
      } finally {
        await fs.rm(dir, { recursive: true, force: true })
      }
    }
  })

  const seenSystemPrompts = []
  modelServer = createServer(async (req, res) => {
    let raw = ''
    for await (const chunk of req) raw += chunk
    const body = JSON.parse(raw)
    seenSystemPrompts.push(body.messages[0]?.content || '')
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ choices: [{ message: { content: 'Alpha budget cap is $500k [1].' } }] }))
  })
  await new Promise(resolve => modelServer.listen(0, '127.0.0.1', resolve))
  const baseUrl = `http://127.0.0.1:${modelServer.address().port}/v1`

  const conversations = new ConversationStore(dir)
  let activeModel = { source: 'local', id: 'spark-x2.6-1.7b' }
  kb = new KnowledgeService({
    dataDir: dir,
    conversations,
    python: null,
    pythonStatus: { state: 'idle' },
    settings: () => ({ language: 'en', model: activeModel }),
    models: { endpoint: () => ({ baseUrl, modelId: 'spark-x2.6-1.7b', providerKey: 'k', outputTokenLimit: 4096 }) },
    snapshot: id => conversations.get(id),
  })
  kb.defaultDocsDir = path.join(dir, 'default-docs')
  await kb.initialize()

  await kb.uploadFilesToDefault([
    { name: 'alpha-plan.md', buffer: Buffer.from('# Alpha Plan\nThe Alpha budget cap is $500k and approved by Alice Smith.', 'utf8') },
    { name: 'beta-plan.md', buffer: Buffer.from('# Beta Plan\nThe Beta budget cap is $900k and approved by Bob Jones.', 'utf8') },
  ])
  const docs = kb.listDocuments({})
  const alphaDoc = docs.find(d => d.title === 'alpha-plan.md')
  assert.ok(alphaDoc)

  // 1. Single-file docId scoping returns only chunks from alpha-plan.md
  const scopedHits = kb.search({ query: 'budget cap', docId: alphaDoc.id })
  assert.ok(scopedHits.hits.length >= 1)
  assert.ok(scopedHits.hits.every(h => h.docId === alphaDoc.id))

  // 2. Empty retrieval in English returns localized English fallback (no Chinese leak)
  const emptyRes = await kb.ask({ query: 'quantum teleportation roadmap', docId: alphaDoc.id })
  assert.match(emptyRes.answer, /No matching excerpts were found/)
  assert.equal(preferEnglish('What is the Alpha budget cap?', { language: 'en' }), true)

  // 3. English Q&A uses English system prompt and records docId + file title in chat turn
  const conv = await conversations.create({ workspace: dir })
  const turnRes = await kb.askInChat(conv.id, { text: 'What is the Alpha budget cap?', docId: alphaDoc.id })
  assert.equal(turnRes.turn.docId, alphaDoc.id)
  assert.equal(turnRes.turn.sourceName, 'alpha-plan.md')
  assert.match(seenSystemPrompts.at(-1), /You are a rigorous local knowledge library assistant/)

  // 4. Custom model + failed local redaction stays fail-closed, translates error to English, AND keeps token reusable on retry
  activeModel = { source: 'custom', baseUrl, modelId: 'cloud-en', apiKey: 'k', contextWindow: 32768, outputTokenLimit: 4096 }
  const callsBefore = seenSystemPrompts.length
  const previewRes = await kb.ask({ query: 'Who approved Alpha budget?', docId: alphaDoc.id })
  assert.ok(previewRes.preview?.token)
  const refs = previewRes.preview.hits.map(h => h.ref)

  await assert.rejects(
    kb.confirmCustomAsk({ token: previewRes.preview.token, selectedRefs: refs, redact: true, redactFn: async () => ({ output: '' }) }),
    err => {
      assert.equal(noticeText(err.message, 'en'), 'Local redaction did not return a valid result; external transmission was aborted.')
      return true
    },
  )
  assert.equal(seenSystemPrompts.length, callsBefore, 'External model must NOT be called when redaction fails')

  // Retry with the exact same preview token succeeds once redaction returns valid output
  const retried = await kb.confirmCustomAsk({
    token: previewRes.preview.token,
    selectedRefs: refs,
    redact: true,
    redactFn: async text => ({ output: text.replaceAll('Alice Smith', '[PERSON_1]') }),
  })
  assert.equal(retried.redacted, true)
  assert.equal(seenSystemPrompts.length, callsBefore + 1)
})
