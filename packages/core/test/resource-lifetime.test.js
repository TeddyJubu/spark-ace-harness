import test from 'node:test'
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'
import { registerHooks } from 'node:module'
import { createPrivacyService } from '../../web/server/privacy.js'

// bash-tool.js only needs the two tool-definition factories from the kernel package; stub the
// package so this focused test does not depend on the installed kernel bundle's cross-spawn wiring.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === '@earendil-works/pi-coding-agent') {
      return {
        url: 'data:text/javascript,export const createBashToolDefinition=()=>({});export const createPowerShellToolDefinition=()=>({});',
        shortCircuit: true,
      }
    }
    return next(specifier, context)
  },
})
const { watchMemory } = await import('../src/extension/bash-tool.js')

const delay = ms => new Promise(resolve => setTimeout(resolve, ms))
async function waitFor(check, timeout = 1500) {
  const deadline = Date.now() + timeout
  while (Date.now() < deadline) { if (check()) return true; await delay(10) }
  return false
}

test('watchMemory ignores a late process listing callback after stop()', async t => {
  const callbacks = [], kills = []
  const originalKill = process.kill
  process.kill = (pid, signal) => { kills.push([pid, signal]); return true }
  t.after(() => { process.kill = originalKill })
  const watcher = watchMemory({ limitMb: 1, root: 1, every: 10, list: callback => callbacks.push(callback) })
  assert.equal(await waitFor(() => callbacks.length > 0), true, 'watchMemory should ask for one process listing')
  watcher.stop()
  // The ps child finishes after stop(): its callback must not signal a PID that may now be recycled.
  callbacks[0](null, '4242 1 9000000\n')
  assert.deepEqual(kills, [], 'a late listing callback after stop() must not kill any process')
})

test('a privacy worker spawn failure settles the worker and close() resolves', async t => {
  const children = []
  const spawnWorker = () => {
    const child = new EventEmitter()
    child.stdin = new PassThrough()
    child.stdout = new PassThrough()
    child.kill = () => true
    children.push(child)
    setImmediate(() => child.emit('error', Object.assign(new Error('spawn ENOENT'), { code: 'ENOENT' })))
    return child
  }
  const service = createPrivacyService({
    spawnWorker,
    savedSettings: { backend: 'api', pipeline: 'harness', python: process.execPath, baseModel: '', modelPackage: '', tokenizerPath: '', runtime: '', device: 'auto' },
    resolveApi: () => ({ status: 'ok', baseUrl: 'http://127.0.0.1:1/v1', model: 'synthetic', apiKey: '', protocol: 'chat_completions', revisionKey: 'rev-1' }),
  })
  const revision = service.readSettings().revision
  const first = await service.redact({ text: 'synthetic text', format: 'txt', revision })
  assert.equal(first.status, 'assets_missing')
  // The failed worker must be forgotten, not left stopping/busy forever.
  const second = await service.redact({ text: 'synthetic text', format: 'txt', revision })
  assert.equal(second.status, 'assets_missing')
  assert.equal(children.length, 2, 'a second request starts a fresh worker after spawn failure')
  const closed = await Promise.race([service.close().then(() => 'closed'), delay(500).then(() => 'hung')])
  assert.equal(closed, 'closed', 'close() must resolve after a worker spawn failure')
})
