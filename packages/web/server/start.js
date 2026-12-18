import os from 'node:os'
import path from 'node:path'
import { readFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { fileURLToPath } from 'node:url'
import { languageFrom, translator } from '@sparkaceharness/core/locale'
import { startWeb } from './index.js'

const dataDir = process.env.SPARKACEHARNESS_HOME || path.join(os.homedir(), '.sparkaceharness')
const resourcesDir = () => process.env.SPARKACEHARNESS_RESOURCES || fileURLToPath(new URL('../../../resources/', import.meta.url))

const { values } = parseArgs({
  options: {
    port: { type: 'string', short: 'p', default: '0' },
    'no-open': { type: 'boolean', default: false },
    dev: { type: 'boolean', default: false },
    help: { type: 'boolean', short: 'h', default: false },
  },
  strict: true,
  allowPositionals: false,
})

const settings = await readFile(path.join(dataDir, 'settings.json'), 'utf8').then(JSON.parse).catch(() => ({}))
const language = settings?.language ?? languageFrom(Intl.DateTimeFormat().resolvedOptions().locale)
const t = translator({
  'SparkACEHarness 网页界面': 'SparkACEHarness Web UI',
  '用法': 'Usage',
  '选项': 'Options',
  '监听端口，默认取一个空闲端口': 'Port to listen on. Defaults to an available port.',
  '不自动打开浏览器': 'Skip opening the browser.',
  '从源码运行网页并热更新（开发用）': 'Serve from source with hot reload.',
  '显示帮助': 'Show help.',
  '端口无效：§0': 'Invalid port: §0',
  'SparkACEHarness 网页界面已启动': 'The SparkACEHarness web interface is running',
  '这个链接只在本次启动有效，请勿分享。Ctrl+C 退出。': 'Keep this link private. It works only for this launch. Press Ctrl+C to exit.',
}, language)

if (values.help) {
  console.log(`${t('SparkACEHarness 网页界面')} (127.0.0.1)

${t('用法')}: node packages/web/server/start.js [options]

${t('选项')}:
  -p, --port <port>  ${t('监听端口，默认取一个空闲端口')}
      --no-open      ${t('不自动打开浏览器')}
      --dev          ${t('从源码运行网页并热更新（开发用）')}
  -h, --help         ${t('显示帮助')}`)
  process.exit(0)
}

const port = Number(values.port)
if (!Number.isInteger(port) || port < 0 || port > 65535) {
  throw new Error(t('端口无效：§0', values.port))
}

const web = await startWeb({
  dataDir,
  resourcesDir: resourcesDir(),
  port,
  openBrowser: !values['no-open'],
  dev: values.dev,
})

const shutdown = new Promise(resolve => {
  process.once('SIGINT', resolve)
  process.once('SIGTERM', resolve)
})

console.log(`${t('SparkACEHarness 网页界面已启动')}\n\n  ${web.url}\n\n${t('这个链接只在本次启动有效，请勿分享。Ctrl+C 退出。')}`)
await shutdown
await web.close()
process.exit(0)
