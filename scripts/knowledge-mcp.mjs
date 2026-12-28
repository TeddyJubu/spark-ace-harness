#!/usr/bin/env node
/**
 * Scoped, read-only local knowledge library MCP server (stdio JSON-RPC 2.0).
 *
 * Usage:
 *   node scripts/knowledge-mcp.mjs --source <SOURCE_ID> [--source <SOURCE_ID>...]
 *   node scripts/knowledge-mcp.mjs --all-enabled
 *
 * Exposes read-only search, full document evidence, mail threads, explicit decisions,
 * and periodic metric statistics without mutating local files or leaking unauthorized sources.
 */
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { SparkACEHarness } from '../packages/core/src/index.js'

const dataDir = process.env.SPARKACEHARNESS_HOME || path.join(os.homedir(), '.sparkaceharness')
const resourcesDir = process.env.SPARKACEHARNESS_RESOURCES || fileURLToPath(new URL('../resources/', import.meta.url))
const cliArgs = process.argv.slice(2)
const authorizedSources = new Set(
  cliArgs.flatMap((arg, idx) => (arg === '--source' && cliArgs[idx + 1] ? [cliArgs[idx + 1]] : [])),
)
const allowAll = cliArgs.includes('--all-enabled')

const engine = await SparkACEHarness.open({ dataDir, resourcesDir })

const TOOLS = [
  {
    name: 'kb_sources',
    description: 'List authorized enabled local knowledge sources',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'kb_search',
    description: 'Search indexed local knowledge excerpts within an authorized source',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string' },
        sourceId: { type: 'string' },
        limit: { type: 'integer', minimum: 1, maximum: 20 },
      },
      required: ['query', 'sourceId'],
    },
  },
  {
    name: 'kb_evidence',
    description: 'Read a complete indexed document and its chunks by docId',
    inputSchema: {
      type: 'object',
      properties: { docId: { type: 'string' } },
      required: ['docId'],
    },
  },
  {
    name: 'kb_threads',
    description: 'List grouped local email threads within an authorized source',
    inputSchema: {
      type: 'object',
      properties: { query: { type: 'string' }, sourceId: { type: 'string' } },
      required: ['sourceId'],
    },
  },
  {
    name: 'kb_decision',
    description: 'Find explicit decisions in indexed local emails within an authorized source',
    inputSchema: {
      type: 'object',
      properties: { query: { type: 'string' }, sourceId: { type: 'string' } },
      required: ['sourceId'],
    },
  },
  {
    name: 'kb_statistics',
    description: 'Compute periodic daily metric statistics and conflict/missing-day checks within an authorized source',
    inputSchema: {
      type: 'object',
      properties: { query: { type: 'string' }, sourceId: { type: 'string' } },
      required: ['sourceId'],
    },
  },
]

function enabledAuthorizedSources() {
  const enabled = engine.knowledge.overview().sources.filter(s => s.enabled)
  return allowAll ? enabled : enabled.filter(s => authorizedSources.has(s.id))
}

function assertAuthorizedSource(sourceId) {
  const allowed = enabledAuthorizedSources()
  if (!sourceId || !allowed.some(s => s.id === sourceId)) {
    throw new Error('此 MCP 会话未授权该知识库来源，请在启动参数中通过 --source SOURCE_ID 显式授权')
  }
  return sourceId
}

async function handleToolCall(name, args = {}) {
  if (name === 'kb_sources') return enabledAuthorizedSources()
  if (name === 'kb_search') {
    return engine.knowledge.search({
      query: args.query,
      sourceId: assertAuthorizedSource(args.sourceId),
      limit: Number(args.limit) || 8,
    })
  }
  if (name === 'kb_evidence') {
    const detail = engine.knowledge.mailEvidence(args.docId)
    assertAuthorizedSource(detail.sourceId)
    return detail
  }
  if (name === 'kb_threads') {
    return engine.knowledge.mailThreads({
      query: args.query || '',
      sourceId: assertAuthorizedSource(args.sourceId),
    })
  }
  if (name === 'kb_decision') {
    return engine.knowledge.mailDecisions({
      query: args.query || '',
      sourceId: assertAuthorizedSource(args.sourceId),
    })
  }
  if (name === 'kb_statistics') {
    return engine.knowledge.statistics({
      query: args.query || '',
      sourceId: assertAuthorizedSource(args.sourceId),
    })
  }
  throw new Error(`Unknown tool: ${name}`)
}

function writeMessage(msg) {
  process.stdout.write(`${JSON.stringify(msg)}\n`)
}

let buffer = ''
process.stdin.setEncoding('utf8')
process.stdin.on('data', chunk => {
  buffer += chunk
  const lines = buffer.split('\n')
  buffer = lines.pop() ?? ''
  for (const line of lines) {
    const trimmed = line.trim()
    if (!trimmed) continue
    void handleLine(trimmed)
  }
})

process.stdin.on('end', () => {
  void engine.close().finally(() => process.exit(0))
})

async function handleLine(line) {
  let req
  try {
    req = JSON.parse(line)
  } catch {
    return
  }
  if (req.id === undefined || req.id === null) return
  try {
    if (req.method === 'initialize') {
      writeMessage({
        jsonrpc: '2.0',
        id: req.id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'sparkaceharness-knowledge', version: '0.1.0' },
        },
      })
      return
    }
    if (req.method === 'tools/list') {
      writeMessage({ jsonrpc: '2.0', id: req.id, result: { tools: TOOLS } })
      return
    }
    if (req.method === 'tools/call') {
      const value = await handleToolCall(req.params?.name, req.params?.arguments || {})
      writeMessage({
        jsonrpc: '2.0',
        id: req.id,
        result: { content: [{ type: 'text', text: JSON.stringify(value, null, 2) }] },
      })
      return
    }
    writeMessage({ jsonrpc: '2.0', id: req.id, error: { code: -32601, message: `Method not found: ${req.method}` } })
  } catch (err) {
    writeMessage({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: err.message } })
  }
}
