import http from 'node:http'
import fs from 'node:fs/promises'
import path from 'node:path'
import { randomBytes } from 'node:crypto'
import Ajv from 'ajv'
import { StructuredSkillExecutor } from './structured-executor.js'
import { approveTool } from '../harness/tool-approval.js'
import { builtinSkillChinese } from './display.js'
import { structuredSkillGuide } from './catalog.js'

// A failure keeps its beginning and its end: the cause of a stack trace or a tool's own
// explanation is usually the last line, which a plain head cut drops.
const ERROR_HEAD = 500, ERROR_TAIL = 1000
// Large documents and write specs travel as tool arguments; 50 KB was too small for real deliverables.
const MAX_TOOL_BYTES = 2 * 1024 * 1024
export function errorText(message) {
  const text = String(message)
  if (text.length <= ERROR_HEAD + ERROR_TAIL) return text
  // The schema hint after "Available tables and columns:" is what lets the model fix a bad query;
  // keep it whole even when the message around it is clipped.
  const hint = text.indexOf('Available tables and columns:')
  if (hint >= 0) return `${text.slice(0, ERROR_HEAD)}\n… (${hint - ERROR_HEAD} characters omitted) …\n${text.slice(hint)}`
  return `${text.slice(0, ERROR_HEAD)}\n… (${text.length - ERROR_HEAD - ERROR_TAIL} characters omitted) …\n${text.slice(-ERROR_TAIL)}`
}

/**
 * A loopback JSON-RPC endpoint (MCP tools/call shape) that the kernel extension calls for skill tools.
 * Calls are serialized; only the token holder on 127.0.0.1 is served.
 */
export async function createToolBridge({ tools, call, signal }) {
  signal.throwIfAborted()
  const token = randomBytes(32).toString('hex')
  const validators = new Map(tools.map(tool => [tool.name, new Ajv({ strict: false }).compile(tool.inputSchema)]))
  let closed = false, work = Promise.resolve(), port
  const pending = new Set()
  const server = http.createServer(async (req, res) => {
    const send = (status, value) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(value === undefined ? undefined : JSON.stringify(value)) }
    if (closed || signal.aborted || req.headers.authorization !== `Bearer ${token}` || !['127.0.0.1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress) || req.headers.host !== `127.0.0.1:${port}` || req.headers.origin || req.url !== '/mcp') return send(403)
    if (req.method !== 'POST') return send(405)
    let message
    try {
      const chunks = []
      let size = 0
      for await (const chunk of req) { size += chunk.length; if (size > MAX_TOOL_BYTES) return send(413); chunks.push(chunk) }
      message = JSON.parse(Buffer.concat(chunks).toString())
      if (message?.jsonrpc !== '2.0' || message.method !== 'tools/call') return send(400)
      const { name, arguments: args = {} } = message.params || {}
      if (!validators.get(name)?.(args)) throw new Error(`${name} arguments do not match the tool schema: ${new Ajv({ strict: false }).errorsText(validators.get(name)?.errors)}`)
      const invocation = work.then(() => {
        if (closed || signal.aborted || res.destroyed) throw new Error('The tool call was cancelled.')
        return call(name, args)
      })
      work = invocation.catch(() => {})
      pending.add(invocation)
      try {
        const value = await invocation
        send(200, { jsonrpc: '2.0', id: message.id, result: { content: [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }] } })
      } finally { pending.delete(invocation) }
    } catch (error) {
      send(200, { jsonrpc: '2.0', id: message?.id ?? null, result: { isError: true, content: [{ type: 'text', text: errorText(error.message) }] } })
    }
  })
  server.requestTimeout = 0; server.headersTimeout = 10000
  server.on('clientError', (_, socket) => socket.destroy())
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen({ host: '127.0.0.1', port: 0 }, resolve) })
  port = server.address().port
  const close = async () => {
    if (closed) return
    closed = true
    signal.removeEventListener('abort', close)
    server.closeAllConnections()
    await Promise.allSettled([...pending])
    await new Promise(resolve => server.close(resolve))
  }
  signal.addEventListener('abort', close, { once: true })
  return { url: `http://127.0.0.1:${port}/mcp`, token, close }
}

/**
 * The skill tools of one run: list, load, read_resource and every operation tool, executed by the
 * structured skill runtime in the run's workspace. `authorize(details)` asks the user before a skill
 * reads outside the inputs it declared or writes files (details: { tool, targets, skill, operation, confirmation }).
 */
export async function openSkillBridge({ catalog, runtimeDirectory, python, environment, workspace, authorize, toolMode, signal, startedAt = Date.now() }) {
  const executor = new StructuredSkillExecutor({ directory: runtimeDirectory })
  // The tool permission setting applies to skills as to native tools: a previewed change always asks;
  // otherwise "full" never asks, and "auto" asks only for targets outside the ordinary workspace files.
  const askFor = async details => {
    // The permission setting applies to previewed file operations too: "full" never asks, "auto" asks for them.
    if (toolMode === 'full' || !details.targets.length) return false
    if (details.confirmation) return true
    if (toolMode !== 'auto') return true
    // A directory read takes in everything below it: it is ordinary when a content search of it would be.
    const kind = async target => details.tool !== 'read' ? 'write' : (await fs.stat(target).catch(() => null))?.isDirectory() ? 'grep' : 'read'
    const ordinary = await Promise.all(details.targets.map(async target => approveTool({ mode: 'auto', name: await kind(target), input: { path: target }, workspace })))
    return !ordinary.every(Boolean)
  }
  const skill = id => {
    const found = catalog.skills.find(item => item.id === id)
    if (!found) throw new Error(`Unknown skill. Available skill IDs: ${catalog.skills.map(item => item.id).join(', ')}`)
    return found
  }
  const call = async (name, args) => {
    const binding = catalog.tools.find(tool => tool.name === name)?._meta?.['sparkaceharness/skill']
    if (binding) {
      const target = skill(binding.id)
      const execution = await executor.execute({ skill: target, baseDirectory: target.directory, operation: binding.operation, parameters: args, directory: workspace, startedAt, python, environment, signal,
        authorize: async details => { if (await askFor(details)) await authorize(details) } })
      return execution.result
    }
    if (name === 'list') {
      const query = args.query?.toLowerCase()
      return catalog.skills.filter(item => {
        const legacy = item.source === 'builtin' && builtinSkillChinese[item.id]
        const terms = [item.id, item.displayName, item.description, legacy?.name, legacy?.description]
        return !query || terms.join(' ').toLowerCase().includes(query)
      }).map(({ id, displayName, description }) => ({ id, name: displayName, description }))
    }
    if (name === 'load') {
      const target = skill(args.id)
      if (!target.contract) return { id: target.id, markdown: target.markdown, directory: target.directory, guidance: 'This skill supplies a guide. Use skills_read_resource({id,path}) for references. Run scripts from directory with bash using absolute paths.' }
      return structuredSkillGuide(target)
    }
    if (name === 'read_resource') {
      const target = skill(args.id), file = path.resolve(target.directory, args.path)
      if (path.relative(target.directory, file).startsWith('..')) throw new Error('The resource is outside the skill directory')
      const text = await fs.readFile(file, 'utf8')
      const offset = args.offset ?? 0, limit = args.limit ?? 6000
      if (offset > text.length) throw new Error('Invalid resource pagination offset')
      const end = Math.min(text.length, offset + limit)
      return { id: target.id, path: args.path, text: text.slice(offset, end), total: text.length, next_offset: end < text.length ? end : null }
    }
    throw new Error('Unknown skill tool: ' + name)
  }
  return createToolBridge({ tools: catalog.tools, call, signal })
}
