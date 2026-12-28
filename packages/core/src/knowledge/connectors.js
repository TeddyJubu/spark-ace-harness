import { spawn } from 'node:child_process'
import fs from 'node:fs/promises'
import path from 'node:path'

/**
 * Lightweight pluggable connector loader for optional third-party mail/data adapters
 * (for example, enterprise Coremail local cache adapters installed under <dataDir>/connectors/<id>/connector.json).
 * Keeps proprietary client formats and extra dependencies strictly out of the core repository.
 */
export async function listConnectors(dataDir) {
  const roots = [path.join(dataDir, 'connectors')]
  if (process.env.SPARKACEHARNESS_CONNECTORS_DIR) {
    roots.unshift(path.resolve(process.env.SPARKACEHARNESS_CONNECTORS_DIR))
  }
  const found = []
  const seen = new Set()
  for (const root of roots) {
    let entries
    try {
      entries = await fs.readdir(root, { withFileTypes: true })
    } catch {
      continue
    }
    for (const entry of entries) {
      if (!entry.isDirectory() || entry.name.startsWith('.')) continue
      const dir = path.join(root, entry.name)
      const manifestPath = path.join(dir, 'connector.json')
      try {
        const raw = JSON.parse(await fs.readFile(manifestPath, 'utf8'))
        const id = String(raw.id || entry.name).trim()
        if (!id || seen.has(id) || typeof raw.command !== 'string') continue
        seen.add(id)
        found.push({
          id,
          name: String(raw.name || id),
          kind: String(raw.kind || 'mail'),
          description: String(raw.description || ''),
          directory: dir,
          command: raw.command,
          args: Array.isArray(raw.args) ? raw.args.map(String) : [],
        })
      } catch {
        continue
      }
    }
  }
  return found
}

export function runConnector(connector, op, params = {}, { timeoutMs = 120_000, pythonExecutable = null } = {}) {
  return new Promise((resolve, reject) => {
    const cmd = connector.command === '$PYTHON' ? (pythonExecutable || 'python3') : connector.command
    const args = connector.args.map(arg => (
      arg === '$DIR'
        ? connector.directory
        : (arg.startsWith('$DIR/') || arg.startsWith('$DIR\\'))
          ? path.join(connector.directory, arg.slice(5))
          : arg
    ))
    const child = spawn(cmd, args, {
      cwd: connector.directory,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    let stdout = ''
    let stderr = ''
    const timer = setTimeout(() => {
      child.kill()
      reject(new Error(`连接器 ${connector.name} 执行超时`))
    }, timeoutMs)
    timer.unref?.()

    child.stdout.setEncoding('utf8')
    child.stderr.setEncoding('utf8')
    child.stdout.on('data', chunk => { stdout += chunk })
    child.stderr.on('data', chunk => { if (stderr.length < 4000) stderr += chunk })
    child.on('error', err => { clearTimeout(timer); reject(new Error(`无法启动连接器 ${connector.name}：${err.message}`)) })
    child.on('close', code => {
      clearTimeout(timer)
      if (code !== 0) {
        const detail = stderr.trim().split('\n').slice(-3).join(' | ')
        reject(new Error(`连接器 ${connector.name} 失败 (exit ${code})${detail ? `: ${detail}` : ''}`))
        return
      }
      try {
        resolve(JSON.parse(stdout))
      } catch {
        reject(new Error(`连接器 ${connector.name} 返回了无效 JSON`))
      }
    })
    child.stdin.on('error', () => {})
    child.stdin.end(JSON.stringify({ op, params }))
  })
}
