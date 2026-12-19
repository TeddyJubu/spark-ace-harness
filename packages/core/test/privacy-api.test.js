import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import test from 'node:test'
import { checkPrivacyApi, resolvePrivacyApi } from '../../web/server/privacy-api.js'

function profile(baseUrl, modelId = 'entity-model', apiKey = 'synthetic-test-key') {
  return { source: 'custom', baseUrl, modelId, apiKey }
}

async function listen(t, handler) {
  const server = createServer(handler)
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise(resolve => server.close(resolve)))
  return 'http://127.0.0.1:' + server.address().port
}

function mirrorEntityResponse(req, res, model, requests) {
  let body = ''
  req.setEncoding('utf8').on('data', chunk => { body += chunk }).on('end', () => {
    const payload = JSON.parse(body)
    requests.push({ path: req.url, method: req.method, auth: req.headers.authorization, payload })
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ model, request_id: payload.request_id, entities: [] }))
  })
}

test('resolves the configured chat endpoint and binds protocol, endpoint, model and key', () => {
  const origin = 'http://127.0.0.1:3000'
  const selected = profile(origin + '/tenant/v1/')
  const { revisionKey, ...resolved } = resolvePrivacyApi(selected)
  assert.deepEqual(resolved, {
    status: 'ok', baseUrl: origin + '/tenant/v1', model: 'entity-model', apiKey: 'synthetic-test-key',
    protocol: 'chat_completions',
  })
  assert.equal(resolvePrivacyApi({ ...selected }).revisionKey, revisionKey)
  assert.equal(resolvePrivacyApi(profile(origin + '/tenant/v1/chat/completions/')).revisionKey, revisionKey)
  const entities = resolvePrivacyApi(profile(origin + '/tenant/v1/entities'))
  assert.notEqual(entities.revisionKey, revisionKey)
  assert.equal(entities.baseUrl, resolved.baseUrl)
  assert.equal(entities.protocol, 'entities')
  assert.equal(resolvePrivacyApi(profile(origin)).baseUrl, origin)
  assert.equal(resolvePrivacyApi(profile(origin + '/api/openai/v1beta/')).baseUrl, origin + '/api/openai/v1beta')
  assert.notEqual(resolvePrivacyApi(profile(origin + '/other/v1')).revisionKey, revisionKey)
  assert.notEqual(resolvePrivacyApi(profile(selected.baseUrl, 'another')).revisionKey, revisionKey)
  assert.notEqual(resolvePrivacyApi(profile(selected.baseUrl, selected.modelId, 'changed-key')).revisionKey, revisionKey)
  assert.equal(resolvePrivacyApi(profile(selected.baseUrl, selected.modelId, '')).apiKey, '')
  assert.deepEqual(resolvePrivacyApi({ source: 'local' }), { status: 'missing_config' })
  for (const baseUrl of [origin + '/v1/responses/', origin + '/responses', origin + '/entities', origin + '/v1?api_key=no',
    origin + '/v1#path', 'https://user:secret@example.invalid/v1', 'file:///v1']) {
    assert.deepEqual(resolvePrivacyApi(profile(baseUrl)), { status: 'api_unsupported' })
  }
})

test('a normal chat profile does not send an entities or chat probe', async () => {
  const config = resolvePrivacyApi(profile('http://127.0.0.1:3000/v1'))
  let requests = 0
  const fetchImpl = () => { requests++; throw new Error('unexpected probe') }
  assert.deepEqual(await checkPrivacyApi(config, { fetchImpl }), { status: 'ok' })
  assert.equal(requests, 0)
})

test('checks the configured endpoint by sending one synthetic request with server-side auth', async t => {
  const requests = []
  const origin = await listen(t, (req, res) => mirrorEntityResponse(req, res, 'entity-model', requests))
  assert.deepEqual(await checkPrivacyApi(resolvePrivacyApi(profile(origin + '/tenant/v1/entities'))), { status: 'ok' })
  assert.equal(requests.length, 1)
  const [{ path, method, auth, payload }] = requests
  assert.equal(path, '/tenant/v1/entities')
  assert.equal(method, 'POST')
  assert.equal(auth, 'Bearer synthetic-test-key')
  assert.deepEqual(Object.keys(payload).sort(), ['request_id', 'text'])
  assert.equal(payload.text, 'SparkACEHarness entity protocol check.')
  assert.match(payload.request_id, /^[a-f0-9-]+$/)
})

test('does not follow redirects to another service or fall back to chat completions', async t => {
  const received = []
  const other = await listen(t, (req, res) => { received.push(req.url); res.end() })
  const origin = await listen(t, (req, res) => {
    received.push(req.url)
    req.resume()
    res.writeHead(307, { Location: other + '/v1/chat/completions' })
    res.end()
  })
  assert.deepEqual(await checkPrivacyApi(resolvePrivacyApi(profile(origin + '/v1/entities'))), { status: 'api_unsupported' })
  assert.deepEqual(received, ['/v1/entities'])
})

test('classifies protocol, credentials, model identity and transport failures', async () => {
  const config = resolvePrivacyApi(profile('http://127.0.0.1:3000/v1/entities'))
  const probe = fetchImpl => checkPrivacyApi(config, { fetchImpl })
  for (const [code, status] of [
    [404, 'api_unsupported'], [405, 'api_unsupported'], [422, 'api_unsupported'],
    [401, 'api_auth_failed'], [403, 'api_auth_failed'],
    [429, 'api_unavailable'], [503, 'api_unavailable'],
  ]) {
    assert.deepEqual(await probe(() => new Response(null, { status: code })), { status })
  }
  assert.deepEqual(await probe(() => new Response('{')), { status: 'api_unsupported' })
  assert.deepEqual(await probe(() => Response.json({ choices: [{ message: { content: '[]' } }] })),
    { status: 'api_unsupported' })
  assert.deepEqual(await probe((_, init) => Response.json({
    model: 'another-model', request_id: JSON.parse(init.body).request_id, entities: [],
  })), { status: 'api_unsupported' })
  assert.deepEqual(await probe((_, init) => Response.json({
    model: 'entity-model', request_id: JSON.parse(init.body).request_id,
    entities: [{ start: 0, end: 1, text: 'not-the-source-slice', label: 'person' }],
  })), { status: 'api_unsupported' })
  assert.deepEqual(await probe(() => { throw new Error('synthetic diagnostic string') }), { status: 'api_unavailable' })
})
