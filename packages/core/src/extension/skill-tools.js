import http from 'node:http'
import { readFileSync } from 'node:fs'
import { prepareArguments } from '../policy/argument-repair.js'
import { ACTIVE_SKILLS_HEADER, routedSkillGuide, routedSkillsContext } from '../policy/skill-routing.js'

// A skill call can wait on the user for hours (a recorded browser demonstration answers
// only when they finish). fetch abandons a response without headers after five minutes,
// so the local bridge is called over plain HTTP, bounded by the run's signal and the
// host's own limits.
function post(url, token, body, signal) {
  return new Promise((resolve, reject) => {
    const request = http.request(url, { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${token}` }, signal }, response => {
      const chunks = []
      response.on('data', chunk => chunks.push(chunk))
      response.on('end', () => resolve({ status: response.statusCode, text: Buffer.concat(chunks).toString('utf8') }))
      response.on('error', reject)
    })
    request.on('error', reject)
    request.end(body)
  })
}

export function registerSkillTools(kernel) {
  const url = process.env.SPARKACEHARNESS_SKILL_BRIDGE_URL, token = process.env.SPARKACEHARNESS_SKILL_BRIDGE_TOKEN
  if (!url || !token) return
  const tools = JSON.parse(readFileSync(process.env.SPARKACEHARNESS_SKILL_TOOLS_FILE, 'utf8'))
  const operationTools = tools.filter(tool => tool._meta?.['sparkaceharness/skill'])
  const loaded = new Set()
  // Skills routed from this user message are active from the run's first request (no mid-run tool
  // changes) and recorded like a load, so a resumed session restores them. Only skills this session
  // has not loaded before bring their guide along, beside the user's message; loaded ones already
  // have theirs in the history.
  const preloaded = (process.env.SPARKACEHARNESS_SKILL_PRELOADED || '').split(',').filter(Boolean)
  const guides = process.env.SPARKACEHARNESS_SKILL_GUIDES_FILE ? JSON.parse(readFileSync(process.env.SPARKACEHARNESS_SKILL_GUIDES_FILE, 'utf8')) : []
  const builtinGuides = new Map(guides.filter(guide => guide.source === 'builtin').map(guide => [guide.id, guide]))
  let added = []
  if (operationTools.length) kernel.on('session_start', (_event, ctx) => {
    loaded.clear()
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type === 'custom' && entry.customType === 'sparkaceharness.skill-loaded') loaded.add(entry.data.id)
    }
    added = preloaded.filter(id => !loaded.has(id))
    for (const id of added) { loaded.add(id); kernel.appendEntry('sparkaceharness.skill-loaded', { id }) }
    const deferred = new Set(operationTools.filter(tool => !loaded.has(tool._meta['sparkaceharness/skill'].id)).map(tool => `skills_${tool.name}`))
    kernel.setActiveTools(kernel.getActiveTools().filter(name => !deferred.has(name)))
  })
  if (operationTools.length) kernel.on('before_agent_start', event => {
    if (event.messageType !== 'user' || !added.length) return
    const content = routedSkillsContext(added.map(id => guides.find(guide => guide.id === id)).filter(Boolean))
    added = []
    if (content) return { message: { customType: 'sparkaceharness-active-skills', content, display: false } }
  })
  // Project upgraded guides into model context without rewriting the session on disk.
  if (builtinGuides.size) kernel.on('context', event => {
    let changed = false
    const messages = event.messages.map(message => {
      if (message.role === 'custom' && message.customType === 'sparkaceharness-active-skills'
        && typeof message.content === 'string' && message.content.startsWith('<ActiveSkills>\n本轮已为你启用以下技能')) {
        changed = true
        const content = message.content
          .replace(/^<ActiveSkills>\n[^\n]+/, ACTIVE_SKILLS_HEADER)
          .replace(/<skill id="([^"]+)">\n[\s\S]*?\n<\/skill>/g, (block, id) => {
            const guide = builtinGuides.get(id)
            return guide ? routedSkillGuide(guide) : block
          })
        return { ...message, content }
      }
      if (message.role !== 'toolResult' || message.toolName !== 'skills_load' || message.isError) return message
      let replaced = false
      const content = message.content.map(block => {
        if (block.type !== 'text' || !block.text.includes('直接调用 operations 中的工具')) return block
        let loaded
        try { loaded = JSON.parse(block.text) } catch { return block }
        const current = builtinGuides.get(loaded?.id)
        if (!current?.operations || !loaded.operations || typeof loaded.markdown !== 'string') return block
        const { id, markdown, operations, guidance } = current
        replaced = true
        return { ...block, text: JSON.stringify({ id, markdown, operations, guidance }) }
      })
      if (!replaced) return message
      changed = true
      return { ...message, content }
    })
    if (changed) return { messages }
  })
  // The arguments of each operation's last failed call. A small model fixing one field of a retry
  // drops another it had right (ET-02: missing output, then missing data, then output gone again,
  // and the correct query was abandoned), so a required field the retry left out is taken from it.
  const failed = new Map()
  const retried = (name, schema, args) => {
    const previous = failed.get(name)
    if (!previous || !args || typeof args !== 'object' || Array.isArray(args)) return args
    // Only fill fields left out of a retry that explicitly names the same output target; a call
    // without an output (or aimed at a different file) must not inherit the old call's path.
    if (!('output' in previous) || previous.output !== args.output) return args
    const missing = (schema?.required || []).filter(key => !(key in args) && key in previous)
    return missing.length ? { ...args, ...Object.fromEntries(missing.map(key => [key, previous[key]])) } : args
  }
  async function call(tool, input, signal, toolCallId) {
    // Avoid re-injecting a multi-KB skill guide when the skill is already active in this session.
    if (tool.name === 'load' && operationTools.length && loaded.has(input.id)) {
      const activated = operationTools.filter(item => item._meta['sparkaceharness/skill'].id === input.id).map(item => `skills_${item.name}`)
      const active = new Set(kernel.getActiveTools())
      if (activated.length && activated.every(name => active.has(name))) {
        return { content: [{ type: 'text', text: JSON.stringify({ id: input.id, already_active: true, operations: activated, guidance: 'Skill is already active; call its operation tools directly.' }) }] }
      }
    }
    const response = await post(url, token, JSON.stringify({ jsonrpc: '2.0', id: toolCallId, method: 'tools/call', params: { name: tool.name, arguments: input } }), signal)
    if (response.status === 413) throw new Error('Tool arguments exceed the 2 MB bridge limit (HTTP 413 Payload Too Large). Split the input or pass files by path.')
    if (response.status !== 200) throw new Error(`The skill tool connection failed (HTTP ${response.status}). Send the message again.`)
    const payload = JSON.parse(response.text)
    if (payload.error || !Array.isArray(payload.result?.content)) throw new Error('The skill tool returned an invalid response')
    if (payload.result.isError) throw new Error(payload.result.content.map(c => c.text || '').join('\n'))
    if (tool.name === 'load' && operationTools.length) {
      if (!loaded.has(input.id)) {
        loaded.add(input.id)
        kernel.appendEntry('sparkaceharness.skill-loaded', { id: input.id })
      }
      const activated = operationTools.filter(item => item._meta['sparkaceharness/skill'].id === input.id).map(item => `skills_${item.name}`)
      kernel.setActiveTools([...new Set([...kernel.getActiveTools(), ...activated])])
    }
    return payload.result
  }
  for (const tool of tools) {
    const operation = Boolean(tool._meta?.['sparkaceharness/skill'])
    kernel.registerTool({
      name: `skills_${tool.name}`, label: `Skill ${tool.name}`, description: tool.description, parameters: tool.inputSchema,
      // Operation schemas: repair known weak-model shape mistakes before the kernel validates.
      ...(operation ? { prepareArguments: args => {
        const merged = retried(tool.name, tool.inputSchema, args)
        try { return prepareArguments(`skills_${tool.name}`, tool.inputSchema, merged) } catch (error) {
          if (merged && typeof merged === 'object') failed.set(tool.name, merged)
          throw error
        }
      } } : {}),
      async execute(toolCallId, input, signal) {
        try {
          const result = await call(tool, input, signal, toolCallId)
          failed.delete(tool.name)
          return result
        } catch (error) {
          if (operation && input && typeof input === 'object') failed.set(tool.name, input)
          throw error
        }
      },
    })
  }
}
