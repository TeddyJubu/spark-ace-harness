import { createHmac, randomBytes, randomUUID } from 'node:crypto'

const revisionSecret = randomBytes(32)
const probeText = 'SparkACEHarness entity protocol check.'
const probeTimeoutMs = 8000
const labels = new Set(['person', 'organization', 'contact', 'address', 'identifier',
  'account', 'secret', 'amount', 'ratio', 'date'])

export function resolvePrivacyApi(profile) {
  if (profile?.source !== 'custom') return { status: 'missing_config' }
  const model = typeof profile.modelId === 'string' ? profile.modelId.trim() : ''
  const inputUrl = typeof profile.baseUrl === 'string' ? profile.baseUrl.trim() : ''
  if (!model || !inputUrl) return { status: 'missing_config' }

  const url = URL.parse(inputUrl)
  if (!url || !['http:', 'https:'].includes(url.protocol) || url.username || url.password
      || /[\u0000-\u0020\u007f?#\\]/.test(inputUrl)
      || (profile.apiKey != null && typeof profile.apiKey !== 'string')) return { status: 'api_unsupported' }

  let pathname = url.pathname.replace(/\/+$/, '')
  let protocol = 'chat_completions'
  if (pathname.endsWith('/responses')) return { status: 'api_unsupported' }
  if (pathname.endsWith('/entities')) {
    if (!pathname.endsWith('/v1/entities')) return { status: 'api_unsupported' }
    protocol = 'entities'
    pathname = pathname.slice(0, -'/entities'.length)
  } else if (pathname.endsWith('/chat/completions')) {
    pathname = pathname.slice(0, -'/chat/completions'.length)
  }
  const baseUrl = url.origin + pathname
  const apiKey = profile.apiKey?.trim() ?? ''
  const revisionKey = createHmac('sha256', revisionSecret)
    .update(JSON.stringify([protocol, baseUrl, model, apiKey])).digest('hex')
  return { status: 'ok', baseUrl, model, apiKey, protocol, revisionKey }
}

function validEntities(entities) {
  if (!Array.isArray(entities) || entities.length > probeText.length) return false
  if (!entities.every(item => item && Number.isInteger(item.start) && Number.isInteger(item.end)
      && item.start >= 0 && item.start < item.end && item.end <= probeText.length
      && labels.has(item.label) && probeText.slice(item.start, item.end) === item.text)) return false
  const ordered = entities.toSorted((a, b) => a.start - b.start)
  return ordered.every((item, index) => index === 0 || ordered[index - 1].end <= item.start)
}

export async function checkPrivacyApi(config, { fetchImpl = fetch, signal } = {}) {
  if (config.status !== 'ok') return { status: config.status }
  if (config.protocol === 'chat_completions') return { status: 'ok' }
  const requestId = randomUUID()
  const headers = { 'Content-Type': 'application/json' }
  if (config.apiKey) headers.Authorization = 'Bearer ' + config.apiKey
  const timeout = AbortSignal.timeout(probeTimeoutMs)
  try {
    const response = await fetchImpl(config.baseUrl + '/entities', {
      method: 'POST', headers, redirect: 'manual',
      body: JSON.stringify({ text: probeText, request_id: requestId }),
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (!response.ok || response.redirected) {
      void response.body?.cancel().catch(() => {})
      if (response.status === 401 || response.status === 403) return { status: 'api_auth_failed' }
      if (response.status === 429 || (response.status >= 500 && response.status !== 501)) {
        return { status: 'api_unavailable' }
      }
      return { status: 'api_unsupported' }
    }
    const body = await response.json()
    if (body?.model !== config.model || body.request_id !== requestId || !validEntities(body.entities)) {
      return { status: 'api_unsupported' }
    }
    return { status: 'ok' }
  } catch (error) {
    return { status: error instanceof SyntaxError ? 'api_unsupported' : 'api_unavailable' }
  }
}
