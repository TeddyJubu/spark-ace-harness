import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { DatabaseSync } from 'node:sqlite'
import { buildFtsQuery, tokenizeForIndex } from './tokenize.js'

const DECISION_PATTERN = /决定|决议|确认|同意|批准|通过|定版|拍板|最终方案|结论|approved|decided|agreed|finalized/i
const QUESTION_PATTERN = /^(?:请问|是否|能否|能不能|要不要|有没有)|[？?]$/

const SCHEMA_SQL = `
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS sources (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('default', 'folder', 'web', 'mail', 'browser', 'connector')),
  name TEXT NOT NULL,
  uri TEXT NOT NULL UNIQUE,
  config_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'idle',
  last_error TEXT,
  doc_count INTEGER NOT NULL DEFAULT 0,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  rel_path TEXT NOT NULL,
  title TEXT NOT NULL,
  ext TEXT NOT NULL,
  size_bytes INTEGER NOT NULL DEFAULT 0,
  mtime_ms INTEGER NOT NULL DEFAULT 0,
  sha256 TEXT NOT NULL,
  char_count INTEGER NOT NULL DEFAULT 0,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  indexed_at INTEGER NOT NULL,
  UNIQUE(source_id, rel_path)
);

CREATE TABLE IF NOT EXISTS mail_messages (
  doc_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  message_id TEXT NOT NULL DEFAULT '',
  in_reply_to TEXT NOT NULL DEFAULT '',
  references_ids TEXT NOT NULL DEFAULT '',
  thread_key TEXT NOT NULL DEFAULT '',
  subject TEXT NOT NULL DEFAULT '',
  sender TEXT NOT NULL DEFAULT '',
  recipients TEXT NOT NULL DEFAULT '',
  sent_at INTEGER NOT NULL DEFAULT 0,
  folder TEXT NOT NULL DEFAULT '',
  attachments_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_mail_source ON mail_messages(source_id);
CREATE INDEX IF NOT EXISTS idx_mail_thread ON mail_messages(thread_key, sent_at);

CREATE TABLE IF NOT EXISTS doc_metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  biz_date TEXT NOT NULL,
  metric_key TEXT NOT NULL,
  metric_val REAL NOT NULL,
  unit TEXT NOT NULL DEFAULT '',
  version_ts INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_metrics_source_date ON doc_metrics(source_id, biz_date);
CREATE INDEX IF NOT EXISTS idx_metrics_doc ON doc_metrics(doc_id);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  chunk_index INTEGER NOT NULL,
  location TEXT NOT NULL,
  text TEXT NOT NULL,
  title_tokens TEXT NOT NULL,
  body_tokens TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  title_tokens,
  body_tokens,
  content='chunks',
  content_rowid='id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title_tokens, body_tokens)
  VALUES (new.id, new.title_tokens, new.body_tokens);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title_tokens, body_tokens)
  VALUES ('delete', old.id, old.title_tokens, old.body_tokens);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title_tokens, body_tokens)
  VALUES ('delete', old.id, old.title_tokens, old.body_tokens);
  INSERT INTO chunks_fts(rowid, title_tokens, body_tokens)
  VALUES (new.id, new.title_tokens, new.body_tokens);
END;

CREATE TABLE IF NOT EXISTS notes (
  doc_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
  doc_sha256 TEXT NOT NULL,
  model_id TEXT NOT NULL,
  summary TEXT NOT NULL,
  tags_json TEXT NOT NULL,
  facts_json TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS topics (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  model_id TEXT NOT NULL,
  summary TEXT NOT NULL,
  points_json TEXT NOT NULL,
  stale INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS topic_docs (
  topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  PRIMARY KEY (topic_id, doc_id)
);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
`

export class KnowledgeStore {
  constructor(dbPath) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true, mode: 0o700 })
    this.dbPath = dbPath
    this.db = new DatabaseSync(dbPath)
    this.db.exec(SCHEMA_SQL)
    this.#migrateSchema()
  }

  #migrateSchema() {
    const tableSql = this.db.prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sources'").get()?.sql || ''
    if (tableSql && !tableSql.includes("'mail'")) {
      this.db.exec('PRAGMA foreign_keys = OFF')
      try {
        this.transaction(() => {
          this.db.exec(`
            CREATE TABLE sources_v2 (
              id TEXT PRIMARY KEY,
              kind TEXT NOT NULL CHECK (kind IN ('default', 'folder', 'web', 'mail', 'browser', 'connector')),
              name TEXT NOT NULL,
              uri TEXT NOT NULL UNIQUE,
              config_json TEXT NOT NULL DEFAULT '{}',
              enabled INTEGER NOT NULL DEFAULT 1,
              status TEXT NOT NULL DEFAULT 'idle',
              last_error TEXT,
              doc_count INTEGER NOT NULL DEFAULT 0,
              chunk_count INTEGER NOT NULL DEFAULT 0,
              updated_at INTEGER NOT NULL DEFAULT 0,
              created_at INTEGER NOT NULL
            );
            INSERT INTO sources_v2 (id, kind, name, uri, config_json, enabled, status, last_error, doc_count, chunk_count, updated_at, created_at)
            SELECT id, kind, name, uri, '{}', enabled, status, last_error, doc_count, chunk_count, updated_at, created_at FROM sources;
            DROP TABLE sources;
            ALTER TABLE sources_v2 RENAME TO sources;
          `)
        })
      } finally {
        this.db.exec('PRAGMA foreign_keys = ON')
      }
    }
  }

  close() {
    this.db?.close()
    this.db = null
  }

  transaction(fn) {
    this.db.exec('BEGIN')
    try {
      const result = fn()
      this.db.exec('COMMIT')
      return result
    } catch (error) {
      this.db.exec('ROLLBACK')
      throw error
    }
  }

  getMeta(key, fallback = null) {
    const row = this.db.prepare('SELECT value FROM meta WHERE key = ?').get(key)
    return row ? JSON.parse(row.value) : fallback
  }

  setMeta(key, value) {
    this.db.prepare('INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)').run(key, JSON.stringify(value))
  }

  listSources() {
    return this.db.prepare(`
      SELECT s.*,
             (SELECT COUNT(*) FROM notes n JOIN documents d ON d.id = n.doc_id WHERE d.source_id = s.id) AS note_count,
             (SELECT COUNT(*) FROM mail_messages m WHERE m.source_id = s.id) AS mail_count
      FROM sources s
      ORDER BY CASE s.kind WHEN 'default' THEN 0 WHEN 'folder' THEN 1 WHEN 'mail' THEN 2 WHEN 'connector' THEN 3 WHEN 'browser' THEN 4 ELSE 5 END, s.created_at ASC
    `).all().map(row => ({
      id: row.id,
      kind: row.kind,
      name: row.name,
      uri: row.uri,
      config: JSON.parse(row.config_json || '{}'),
      enabled: Boolean(row.enabled),
      status: row.status,
      lastError: row.last_error || null,
      docCount: row.doc_count,
      chunkCount: row.chunk_count,
      noteCount: row.note_count,
      mailCount: row.mail_count,
      updatedAt: row.updated_at,
      createdAt: row.created_at,
    }))
  }

  getSource(id) {
    const row = this.db.prepare('SELECT * FROM sources WHERE id = ?').get(id)
    if (!row) return null
    return {
      id: row.id,
      kind: row.kind,
      name: row.name,
      uri: row.uri,
      config: JSON.parse(row.config_json || '{}'),
      enabled: Boolean(row.enabled),
      status: row.status,
      lastError: row.last_error || null,
      docCount: row.doc_count,
      chunkCount: row.chunk_count,
      updatedAt: row.updated_at,
      createdAt: row.created_at,
    }
  }

  findSourceByUri(uri) {
    const row = this.db.prepare('SELECT id FROM sources WHERE uri = ?').get(uri)
    return row ? this.getSource(row.id) : null
  }

  createSource({ kind, name, uri, config = {}, status = 'idle' }) {
    const existing = this.findSourceByUri(uri)
    if (existing) {
      if (Object.keys(config).length) {
        this.db.prepare('UPDATE sources SET config_json = ?, name = ? WHERE id = ?')
          .run(JSON.stringify({ ...existing.config, ...config }), name || existing.name, existing.id)
      }
      return this.getSource(existing.id)
    }
    const id = randomUUID().replace(/-/g, '').slice(0, 24)
    const now = Date.now()
    this.db.prepare(`
      INSERT INTO sources (id, kind, name, uri, config_json, enabled, status, created_at, updated_at)
      VALUES (?, ?, ?, ?, ?, 1, ?, ?, 0)
    `).run(id, kind, name, uri, JSON.stringify(config), status, now)
    return this.getSource(id)
  }

  setSourceEnabled(id, enabled) {
    const res = this.db.prepare('UPDATE sources SET enabled = ? WHERE id = ?').run(enabled ? 1 : 0, id)
    if (!res.changes) throw new Error('资料来源不存在')
    return this.getSource(id)
  }

  renameSource(id, name) {
    const clean = String(name || '').trim().slice(0, 80)
    if (!clean) throw new Error('名称不能为空')
    const res = this.db.prepare('UPDATE sources SET name = ? WHERE id = ?').run(clean, id)
    if (!res.changes) throw new Error('资料来源不存在')
    return this.getSource(id)
  }

  removeSource(id) {
    const src = this.getSource(id)
    if (!src) throw new Error('资料来源不存在')
    if (src.kind === 'default') throw new Error('默认知识库目录不可删除，可选择停用或清空文件')
    this.db.prepare('DELETE FROM sources WHERE id = ?').run(id)
  }

  setSourceStatus(id, status, lastError = null) {
    this.db.prepare('UPDATE sources SET status = ?, last_error = ? WHERE id = ?').run(status, lastError, id)
  }

  refreshSourceStats(sourceId, lastError = null) {
    const counts = this.db.prepare(`
      SELECT COUNT(DISTINCT d.id) AS docs, COALESCE(SUM(d.chunk_count), 0) AS chunks
      FROM documents d WHERE d.source_id = ?
    `).get(sourceId)
    this.db.prepare(`
      UPDATE sources
      SET doc_count = ?, chunk_count = ?, status = ?, last_error = ?, updated_at = ?
      WHERE id = ?
    `).run(counts.docs, counts.chunks, lastError ? 'partial' : 'ready', lastError, Date.now(), sourceId)
  }

  listSourceDocsMap(sourceId) {
    const rows = this.db.prepare('SELECT id, rel_path, mtime_ms, sha256, size_bytes FROM documents WHERE source_id = ?').all(sourceId)
    return new Map(rows.map(r => [r.rel_path, r]))
  }

  upsertDocument(sourceId, { relPath, title, ext, sizeBytes, mtimeMs, sha256, chunks, mailMeta = null, metrics = [] }) {
    return this.transaction(() => {
      const existing = this.db.prepare('SELECT id, sha256 FROM documents WHERE source_id = ? AND rel_path = ?').get(sourceId, relPath)
      const docId = existing ? existing.id : randomUUID().replace(/-/g, '').slice(0, 24)
      const charCount = chunks.reduce((sum, c) => sum + c.text.length, 0)
      const now = Date.now()

      if (existing) {
        this.db.prepare('DELETE FROM chunks WHERE doc_id = ?').run(docId)
        this.db.prepare('DELETE FROM doc_metrics WHERE doc_id = ?').run(docId)
        this.db.prepare(`
          UPDATE documents
          SET title = ?, ext = ?, size_bytes = ?, mtime_ms = ?, sha256 = ?, char_count = ?, chunk_count = ?, indexed_at = ?
          WHERE id = ?
        `).run(title, ext, sizeBytes, mtimeMs, sha256, charCount, chunks.length, now, docId)
        if (existing.sha256 !== sha256) {
          this.db.prepare('UPDATE topics SET stale = 1 WHERE id IN (SELECT topic_id FROM topic_docs WHERE doc_id = ?)').run(docId)
        }
      } else {
        this.db.prepare(`
          INSERT INTO documents (id, source_id, rel_path, title, ext, size_bytes, mtime_ms, sha256, char_count, chunk_count, indexed_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `).run(docId, sourceId, relPath, title, ext, sizeBytes, mtimeMs, sha256, charCount, chunks.length, now)
      }

      const insertChunk = this.db.prepare(`
        INSERT INTO chunks (doc_id, source_id, chunk_index, location, text, title_tokens, body_tokens)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `)
      const titleTokens = tokenizeForIndex(`${title} ${relPath}`)
      chunks.forEach((chunk, idx) => {
        insertChunk.run(docId, sourceId, idx, chunk.location, chunk.text, titleTokens, tokenizeForIndex(chunk.text))
      })

      if (mailMeta) {
        this.db.prepare(`
          INSERT OR REPLACE INTO mail_messages (
            doc_id, source_id, message_id, in_reply_to, references_ids, thread_key,
            subject, sender, recipients, sent_at, folder, attachments_json
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `).run(
          docId, sourceId,
          mailMeta.messageId || '', mailMeta.inReplyTo || '', mailMeta.references || '',
          mailMeta.threadKey || '', mailMeta.subject || title, mailMeta.sender || '',
          mailMeta.recipients || '', mailMeta.sentAt || 0, mailMeta.folder || '',
          JSON.stringify(mailMeta.attachments || []),
        )
      } else if (existing) {
        this.db.prepare('DELETE FROM mail_messages WHERE doc_id = ?').run(docId)
      }

      if (Array.isArray(metrics) && metrics.length) {
        const versionTs = mailMeta?.sentAt || mtimeMs || now
        const insertMetric = this.db.prepare(`
          INSERT INTO doc_metrics (doc_id, source_id, biz_date, metric_key, metric_val, unit, version_ts)
          VALUES (?, ?, ?, ?, ?, ?, ?)
        `)
        for (const m of metrics) {
          insertMetric.run(docId, sourceId, m.bizDate, m.metricKey, m.metricVal, m.unit || '', versionTs)
        }
      }
      return docId
    })
  }

  deleteDocumentsByIds(docIds) {
    if (!docIds.length) return
    this.transaction(() => {
      const del = this.db.prepare('DELETE FROM documents WHERE id = ?')
      for (const id of docIds) del.run(id)
    })
  }

  listDocuments({ sourceId = '', search = '', limit = 200 } = {}) {
    const clauses = ['1=1']
    const args = []
    if (sourceId) {
      clauses.push('d.source_id = ?')
      args.push(sourceId)
    }
    if (search.trim()) {
      clauses.push('(d.title LIKE ? OR d.rel_path LIKE ?)')
      const like = `%${search.trim()}%`
      args.push(like, like)
    }
    args.push(limit)
    const rows = this.db.prepare(`
      SELECT d.*, s.name AS source_name, s.kind AS source_kind, s.enabled AS source_enabled,
             n.summary AS note_summary, n.tags_json AS note_tags, n.doc_sha256 AS note_sha256,
             n.model_id AS note_model, n.updated_at AS note_updated_at
      FROM documents d
      JOIN sources s ON s.id = d.source_id
      LEFT JOIN notes n ON n.doc_id = d.id
      WHERE ${clauses.join(' AND ')}
      ORDER BY d.indexed_at DESC, d.title ASC
      LIMIT ?
    `).all(...args)

    return rows.map(row => ({
      id: row.id,
      sourceId: row.source_id,
      sourceName: row.source_name,
      sourceKind: row.source_kind,
      sourceEnabled: Boolean(row.source_enabled),
      relPath: row.rel_path,
      title: row.title,
      ext: row.ext,
      sizeBytes: row.size_bytes,
      mtimeMs: row.mtime_ms,
      sha256: row.sha256,
      charCount: row.char_count,
      chunkCount: row.chunk_count,
      indexedAt: row.indexed_at,
      note: row.note_summary ? {
        summary: row.note_summary,
        tags: JSON.parse(row.note_tags || '[]'),
        stale: row.note_sha256 !== row.sha256,
        modelId: row.note_model,
        updatedAt: row.note_updated_at,
      } : null,
    }))
  }

  getDocumentDetail(docId) {
    const row = this.db.prepare(`
      SELECT d.*, s.name AS source_name, s.uri AS source_uri, s.kind AS source_kind,
             n.summary AS note_summary, n.tags_json AS note_tags, n.facts_json AS note_facts,
             n.doc_sha256 AS note_sha256, n.model_id AS note_model, n.updated_at AS note_updated_at
      FROM documents d
      JOIN sources s ON s.id = d.source_id
      LEFT JOIN notes n ON n.doc_id = d.id
      WHERE d.id = ?
    `).get(docId)
    if (!row) return null
    const chunks = this.db.prepare(`
      SELECT id, chunk_index, location, text FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC
    `).all(docId)
    const mail = this.db.prepare('SELECT * FROM mail_messages WHERE doc_id = ?').get(docId)
    return {
      id: row.id,
      sourceId: row.source_id,
      sourceName: row.source_name,
      sourceUri: row.source_uri,
      sourceKind: row.source_kind,
      relPath: row.rel_path,
      title: row.title,
      ext: row.ext,
      sizeBytes: row.size_bytes,
      sha256: row.sha256,
      charCount: row.char_count,
      chunkCount: row.chunk_count,
      indexedAt: row.indexed_at,
      mail: mail ? {
        messageId: mail.message_id,
        inReplyTo: mail.in_reply_to,
        threadKey: mail.thread_key,
        subject: mail.subject,
        sender: mail.sender,
        recipients: mail.recipients,
        sentAt: mail.sent_at,
        folder: mail.folder,
        attachments: JSON.parse(mail.attachments_json || '[]'),
      } : null,
      chunks: chunks.map(c => ({ id: c.id, index: c.chunk_index, location: c.location, text: c.text })),
      note: row.note_summary ? {
        summary: row.note_summary,
        tags: JSON.parse(row.note_tags || '[]'),
        facts: JSON.parse(row.note_facts || '[]'),
        stale: row.note_sha256 !== row.sha256,
        modelId: row.note_model,
        updatedAt: row.note_updated_at,
      } : null,
    }
  }

  listMailThreads({ query = '', sourceId = '', limit = 30 } = {}) {
    const q = String(query || '').trim().toLowerCase()
    const rows = this.db.prepare(`
      SELECT m.*, d.title, d.rel_path, s.name AS source_name,
             (SELECT text FROM chunks c WHERE c.doc_id = m.doc_id AND c.location = '邮件正文' ORDER BY c.chunk_index ASC LIMIT 1) AS snippet
      FROM mail_messages m
      JOIN documents d ON d.id = m.doc_id
      JOIN sources s ON s.id = m.source_id
      WHERE s.enabled = 1 AND (? = '' OR m.source_id = ?)
      ORDER BY m.sent_at ASC, d.indexed_at ASC
    `).all(sourceId, sourceId)

    const grouped = new Map()
    for (const row of rows) {
      const key = row.thread_key || row.doc_id
      let group = grouped.get(key)
      if (!group) {
        group = { threadKey: key, subject: row.subject || row.title, sourceId: row.source_id, sourceName: row.source_name, messages: [], participants: new Set(), latestAt: 0 }
        grouped.set(key, group)
      }
      if (row.sender) group.participants.add(row.sender)
      group.latestAt = Math.max(group.latestAt, row.sent_at || 0)
      group.messages.push({
        docId: row.doc_id,
        subject: row.subject || row.title,
        sender: row.sender,
        recipients: row.recipients,
        sentAt: row.sent_at,
        folder: row.folder,
        snippet: String(row.snippet || '').slice(0, 180),
      })
    }

    let threads = [...grouped.values()].map(g => ({
      threadKey: g.threadKey,
      subject: g.subject,
      sourceId: g.sourceId,
      sourceName: g.sourceName,
      messageCount: g.messages.length,
      participants: [...g.participants].slice(0, 8),
      latestAt: g.latestAt,
      messages: g.messages,
    }))
    if (q) {
      threads = threads.filter(t =>
        t.subject.toLowerCase().includes(q)
        || t.participants.some(p => p.toLowerCase().includes(q))
        || t.messages.some(m => m.snippet.toLowerCase().includes(q)),
      )
    }
    threads.sort((a, b) => b.latestAt - a.latestAt || b.messageCount - a.messageCount)
    return threads.slice(0, limit)
  }

  findMailDecisions({ query = '', sourceId = '', limit = 20 } = {}) {
    const q = String(query || '').trim().toLowerCase()
    const rows = this.db.prepare(`
      SELECT m.doc_id, m.source_id, m.subject, m.sender, m.sent_at, m.thread_key, s.name AS source_name,
             c.location, c.text
      FROM mail_messages m
      JOIN chunks c ON c.doc_id = m.doc_id
      JOIN sources s ON s.id = m.source_id
      WHERE s.enabled = 1 AND (? = '' OR m.source_id = ?) AND c.location != '邮件头'
      ORDER BY m.sent_at DESC, c.chunk_index ASC
    `).all(sourceId, sourceId)

    const hits = []
    const seen = new Set()
    for (const row of rows) {
      const cleaned = String(row.text || '')
        .replace(/(^|\n)\s*>.*(?=\n|$)/g, '')
        .replace(/(^|\n)\s*(?:[-—]{2,}\s*)?(?:原始邮件|原邮件|original message|from)\s*:?[\s\S]*$/i, '$1')
      for (const sentence of cleaned.split(/(?<=[。！？；!?])|\r?\n/).map(s => s.trim()).filter(s => s.length >= 6)) {
        if (!DECISION_PATTERN.test(sentence) || QUESTION_PATTERN.test(sentence)) continue
        if (q && !sentence.toLowerCase().includes(q) && !row.subject.toLowerCase().includes(q)) continue
        const dedup = `${row.doc_id}|${sentence.slice(0, 60)}`
        if (seen.has(dedup)) continue
        seen.add(dedup)
        hits.push({
          docId: row.doc_id,
          sourceId: row.source_id,
          sourceName: row.source_name,
          threadKey: row.thread_key,
          subject: row.subject,
          sender: row.sender,
          sentAt: row.sent_at,
          location: row.location,
          decision: sentence.slice(0, 280),
        })
        if (hits.length >= limit) return hits
      }
    }
    return hits
  }

  queryMetrics({ sourceId = '' } = {}) {
    return this.db.prepare(`
      SELECT dm.doc_id, dm.source_id, dm.biz_date, dm.metric_key, dm.metric_val, dm.unit, dm.version_ts,
             d.title, s.name AS source_name
      FROM doc_metrics dm
      JOIN documents d ON d.id = dm.doc_id
      JOIN sources s ON s.id = dm.source_id
      WHERE s.enabled = 1 AND (? = '' OR dm.source_id = ?)
      ORDER BY dm.biz_date ASC, dm.version_ts ASC
    `).all(sourceId, sourceId).map(r => ({
      docId: r.doc_id,
      sourceId: r.source_id,
      sourceName: r.source_name,
      title: r.title,
      bizDate: r.biz_date,
      metricKey: r.metric_key,
      metricVal: r.metric_val,
      unit: r.unit,
      versionTs: r.version_ts,
    }))
  }

  saveNote(docId, { docSha256, modelId, summary, tags, facts }) {
    this.transaction(() => {
      this.db.prepare(`
        INSERT OR REPLACE INTO notes (doc_id, doc_sha256, model_id, summary, tags_json, facts_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `).run(docId, docSha256, modelId, summary, JSON.stringify(tags), JSON.stringify(facts), Date.now())
      this.db.prepare('UPDATE topics SET stale = 1 WHERE id IN (SELECT topic_id FROM topic_docs WHERE doc_id = ?)').run(docId)
    })
  }

  deleteNote(docId) {
    this.db.prepare('DELETE FROM notes WHERE doc_id = ?').run(docId)
  }

  listTopics() {
    const rows = this.db.prepare('SELECT * FROM topics ORDER BY updated_at DESC').all()
    const docStmt = this.db.prepare(`
      SELECT d.id, d.title, d.ext, s.name AS source_name
      FROM topic_docs td
      JOIN documents d ON d.id = td.doc_id
      JOIN sources s ON s.id = d.source_id
      WHERE td.topic_id = ?
      ORDER BY d.title ASC
    `)
    return rows.map(row => ({
      id: row.id,
      name: row.name,
      modelId: row.model_id,
      summary: row.summary,
      points: JSON.parse(row.points_json || '[]'),
      stale: Boolean(row.stale),
      updatedAt: row.updated_at,
      createdAt: row.created_at,
      docs: docStmt.all(row.id).map(d => ({ id: d.id, title: d.title, ext: d.ext, sourceName: d.source_name })),
    }))
  }

  saveTopic({ id = null, name, modelId, summary, points, docIds }) {
    return this.transaction(() => {
      const topicId = id || randomUUID().replace(/-/g, '').slice(0, 24)
      const now = Date.now()
      if (id) {
        this.db.prepare(`
          UPDATE topics SET name = ?, model_id = ?, summary = ?, points_json = ?, stale = 0, updated_at = ?
          WHERE id = ?
        `).run(name, modelId, summary, JSON.stringify(points), now, topicId)
        this.db.prepare('DELETE FROM topic_docs WHERE topic_id = ?').run(topicId)
      } else {
        this.db.prepare(`
          INSERT INTO topics (id, name, model_id, summary, points_json, stale, updated_at, created_at)
          VALUES (?, ?, ?, ?, ?, 0, ?, ?)
        `).run(topicId, name, modelId, summary, JSON.stringify(points), now, now)
      }
      const link = this.db.prepare('INSERT OR IGNORE INTO topic_docs (topic_id, doc_id) VALUES (?, ?)')
      for (const docId of docIds) link.run(topicId, docId)
      return topicId
    })
  }

  deleteTopic(topicId) {
    this.db.prepare('DELETE FROM topics WHERE id = ?').run(topicId)
  }

  searchChunks({ query, sourceId = '', docId = '', limit = 8 }) {
    const { terms, ftsQuery } = buildFtsQuery(query)
    if (!ftsQuery) return []
    const rows = this.db.prepare(`
      SELECT c.id AS chunk_id, c.doc_id, c.source_id, c.chunk_index, c.location, c.text,
             d.title, d.rel_path, d.ext, s.name AS source_name,
             bm25(chunks_fts, 3.0, 1.0) AS rank
      FROM chunks_fts
      JOIN chunks c ON c.id = chunks_fts.rowid
      JOIN documents d ON d.id = c.doc_id
      JOIN sources s ON s.id = c.source_id
      WHERE chunks_fts MATCH ?
        AND s.enabled = 1
        AND (? = '' OR c.source_id = ?)
        AND (? = '' OR c.doc_id = ?)
      ORDER BY rank ASC
      LIMIT ?
    `).all(ftsQuery, sourceId, sourceId, docId, docId, Math.max(limit * 3, 24))

    // Re-score lightly by distinct query term coverage so multi-aspect questions surface diverse hits
    const scored = rows.map(row => {
      const hay = `${row.title} ${row.text}`.normalize('NFKC').toLowerCase()
      let coverage = 0
      for (const term of terms) {
        if (hay.includes(term)) coverage += 1
      }
      return { row, coverage, score: -row.rank + coverage * 1.5 }
    })
    scored.sort((a, b) => b.score - a.score)

    // Cap per-document dominance to max 3 chunks when searching across multiple docs; allow full limit for a single chosen doc
    const perDocCap = docId ? limit : 3
    const perDoc = new Map()
    const picked = []
    for (const item of scored) {
      const count = perDoc.get(item.row.doc_id) || 0
      if (count >= perDocCap) continue
      perDoc.set(item.row.doc_id, count + 1)
      picked.push({
        ref: String(item.row.chunk_id),
        chunkId: item.row.chunk_id,
        docId: item.row.doc_id,
        sourceId: item.row.source_id,
        sourceName: item.row.source_name,
        title: item.row.title,
        relPath: item.row.rel_path,
        ext: item.row.ext,
        location: item.row.location,
        text: item.row.text,
        score: Number(item.score.toFixed(3)),
      })
      if (picked.length >= limit) break
    }
    return picked
  }

  getChunksByIds(chunkIds) {
    if (!chunkIds.length) return []
    const numeric = chunkIds.map(Number).filter(Number.isSafeInteger)
    if (!numeric.length) return []
    const placeholders = numeric.map(() => '?').join(',')
    const rows = this.db.prepare(`
      SELECT c.id AS chunk_id, c.doc_id, c.source_id, c.location, c.text,
             d.title, d.rel_path, d.ext, s.name AS source_name
      FROM chunks c
      JOIN documents d ON d.id = c.doc_id
      JOIN sources s ON s.id = c.source_id
      WHERE c.id IN (${placeholders}) AND s.enabled = 1
    `).all(...numeric)
    const byId = new Map(rows.map(r => [String(r.chunk_id), {
      ref: String(r.chunk_id),
      chunkId: r.chunk_id,
      docId: r.doc_id,
      sourceId: r.source_id,
      sourceName: r.source_name,
      title: r.title,
      relPath: r.rel_path,
      ext: r.ext,
      location: r.location,
      text: r.text,
    }]))
    return chunkIds.map(id => byId.get(String(id))).filter(Boolean)
  }
}
