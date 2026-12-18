import { execFile } from 'node:child_process'
import { readFile, stat } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
const script = name => fileURLToPath(new URL(name, import.meta.url))

export async function pickNativePath({ mode, title, start, extensions = [] }, signal) {
  if (!['directory', 'file'].includes(mode) || typeof title !== 'string') throw new Error('选择器参数无效')
  if (!Array.isArray(extensions) || extensions.some(ext => typeof ext !== 'string' || !/^[a-z0-9]+$/i.test(ext))) throw new Error('文件扩展名无效')
  // A new workspace may not exist until the first message creates it.
  if (start) {
    if (!path.isAbsolute(start)) throw new Error('起始目录必须是绝对路径')
    try { if (!(await stat(start)).isDirectory()) throw new Error('起始路径不是文件夹') }
    catch (error) { if (error.code !== 'ENOENT') throw error; start = null }
  }
  const options = JSON.stringify({ mode, title, start, extensions })
  if (process.platform === 'darwin') {
    const { stdout } = await run('/usr/bin/osascript', ['-l', 'JavaScript', script('pick-path-macos.jxa'), options], { signal })
    return JSON.parse(stdout)
  }
  if (process.platform === 'win32') {
    const { stdout } = await run('powershell.exe', ['-NoProfile', '-NoLogo', '-STA', '-Command',
      await readFile(script('pick-path-windows.ps1'), 'utf8')], { signal, windowsHide: true, env: { ...process.env, SPARKACEHARNESS_PICK: options } })
    return JSON.parse(stdout)
  }
  if (process.platform === 'linux') {
    const args = ['--file-selection', '--title', title]
    if (mode === 'directory') args.push('--directory')
    if (start) args.push('--filename', path.join(start, '/'))
    if (extensions.length) args.push('--file-filter', extensions.map(ext => '*.' + ext).join(' '))
    try { return (await run('zenity', args, { signal })).stdout.replace(/\n$/, '') }
    catch (error) { if (error.code === 1) return null; throw error }
  }
  throw new Error('当前系统不支持本地文件选择器')
}
