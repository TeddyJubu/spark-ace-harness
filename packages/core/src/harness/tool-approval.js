import fs from 'node:fs/promises'
import path from 'node:path'

const ordinaryDotfiles = new Set(['.gitignore', '.gitattributes', '.editorconfig'])
// Harness records live in .sparkaceharness/ and are the tool's own files; macOS writes .DS_Store.
const HARNESS_DIR = '.sparkaceharness'
const IGNORED_DOTFILES = new Set(['.DS_Store'])
export function sensitiveToolCall(name, input) {
  if (!['bash', 'shell'].includes(name) || typeof input?.command !== 'string') return false
  const command = input.command
  return /\b(?:rm|rmdir|unlink|del|trash|sudo|su|chmod|chown|curl|wget|ssh|scp|rsync|brew|pip|pip3|uvx|npx|pnpx)\b|https?:\/\/|\b(?:npm|pnpm|yarn|pip|uv)\s+(?:install|add|remove|uninstall|publish|dlx|exec)\b|\b(?:npm|pnpm|yarn)\s+run\s+(?!test\b|build\b)[\w:-]+|\bgit\s+(?:push|reset|clean|commit)\b/i.test(command)
}
const sensitiveName = /(?:secret|credential|password|token|private.?key|id_rsa|id_ed25519)|\.(?:pem|key|p12|pfx|keystore)$/i
const sensitive = (value, allowProjectDotfile = false) => {
  const parts = value.split(/[\\/]/)
  return parts.some((segment, index) => {
    if (IGNORED_DOTFILES.has(segment)) return false
    if (segment === HARNESS_DIR) return false
    return sensitiveName.test(segment) || segment.startsWith('.') &&
      !(allowProjectDotfile && index === parts.length - 1 && ordinaryDotfiles.has(segment))
  })
}
const within = (root, target, allowProjectDotfile) => {
  const relative = path.relative(root, target)
  return relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative) && !sensitive(relative, allowProjectDotfile)
}

// Check both the requested path and symlink-resolved ancestors (also for new files).
async function ordinaryPath(workspace, filename, { directory = false, create = false, either = false, allowProjectDotfile = false, missing = false } = {}) {
  if (typeof filename !== 'string' || !filename || /[\0\r\n\u00a0\u2000-\u200b\u202f\u205f\u3000]/.test(filename) || /^[@~]/.test(filename)) return false
  const lexicalRoot = path.resolve(workspace), root = await fs.realpath(workspace)
  const target = path.resolve(lexicalRoot, filename)
  if (!within(lexicalRoot, target, allowProjectDotfile)) return false
  let ancestor = target
  while (true) {
    try {
      await fs.lstat(ancestor)
      const real = await fs.realpath(ancestor)
      if (!within(root, real, allowProjectDotfile)) return false
      const stat = await fs.stat(real)
      if (ancestor !== target) return create && stat.isDirectory()
      if (create && stat.nlink > 1) return false
      const projectDotfile = allowProjectDotfile && (sensitive(path.relative(lexicalRoot, target)) || sensitive(path.relative(root, real)))
      if (projectDotfile && (!stat.isFile() || stat.nlink > 1)) return false
      return either ? stat.isFile() || stat.isDirectory() : directory ? stat.isDirectory() : stat.isFile()
    } catch (error) {
      // Reading a missing ordinary workspace path needs no confirmation: the tool reports ENOENT itself.
      if (missing && !create && error.code === 'ENOENT') {
        if (await fs.lstat(target).catch(() => null)) return false
        return within(lexicalRoot, target, allowProjectDotfile) && !sensitive(path.relative(lexicalRoot, target))
      }
      // A dangling symlink is not a missing path that we may create through.
      if (error.code !== 'ENOENT' || !create) return false
      try { await fs.lstat(ancestor); return false } catch (missing) { if (missing.code !== 'ENOENT') return false }
      const parent = path.dirname(ancestor)
      if (parent === ancestor || !within(lexicalRoot, parent)) return false
      ancestor = parent
    }
  }
}

// Content searches must not silently read sensitive descendants or external links.
async function ordinarySearch(workspace, filename, { namesOnly = false, excludesGit = false } = {}) {
  if (!await ordinaryPath(workspace, filename, { either:true, allowProjectDotfile:!namesOnly, missing:true })) return false
  const root = path.resolve(workspace), pending = [path.resolve(root, filename)]
  if (!await fs.lstat(pending[0]).catch(() => null)) return true
  let count = 0
  while (pending.length) {
    if (++count > 5000) return false
    const target = pending.pop(), stat = await fs.lstat(target)
    const relative = path.relative(root, target)
    if (stat.isSymbolicLink() || (!namesOnly && sensitive(relative, stat.isFile() && stat.nlink === 1))) return false
    if (stat.isDirectory()) {
      for (const entry of await fs.readdir(target, { withFileTypes:true })) {
        // Only skip Git directories when the execution backend excludes them too.
        if (entry.name === '.git' && entry.isDirectory() && (namesOnly || excludesGit)) continue
        pending.push(path.join(target, entry.name))
      }
    } else if (!stat.isFile()) return false
  }
  return true
}

// Deliberately parse only simple read-only commands, never infer safety from a prefix.
async function ordinaryCommand(input, workspace) {
  const command = input.command
  if (typeof command !== 'string' || !command.trim() || /[\0\r\n;&|<>`$\\*?{}()!~]/.test(command)) return false
  if (!/^\s*(?:"[^"]*"|'[^']*'|[^\s"']+)(?:\s+(?:"[^"]*"|'[^']*'|[^\s"']+))*\s*$/.test(command)) return false
  const words = command.match(/"[^"\n]*"|'[^'\n]*'|[^\s"']+/g)
  if (!words) return false
  const [name, ...args] = words.map(word => word.replace(/^(['"])(.*)\1$/, '$2'))
  const cwd = input.cwd ?? input.workdir ?? workspace
  if (!await ordinaryPath(workspace, cwd, { directory:true })) return false
  if (name === 'pwd') return args.length === 0
  // Only existing conventional scripts with no obvious sensitive shell step.
  // Arbitrary package scripts, installation, extra flags and composition ask.
  if (['pnpm', 'npm'].includes(name)) {
    const script = args.length === 1 ? args[0] : args.length === 2 && args[0] === 'run' ? args[1] : null
    if (!['test', 'build'].includes(script)) return false
    try {
      const packageFile = JSON.parse(await fs.readFile(path.join(path.resolve(workspace, cwd), 'package.json'), 'utf8'))
      const command = packageFile.scripts?.[script]
      return typeof command === 'string' && command.trim() !== '' && !sensitiveToolCall('bash', { command })
    } catch { return false }
  }
  if (name === 'node' && args.length === 1 && args[0] === '--test') return true
  const flags = { ls:/^-[1ladFhtrS]+$/, cat:/^-[nbEsTv]+$/, head:/^-[0-9]+$/, tail:/^-[0-9]+$/, wc:/^-[clmwL]+$/ }
  if (!Object.hasOwn(flags, name)) return false
  const filenames = []
  let positional = false
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]
    if (!positional && arg === '--') { positional = true; continue }
    if (!positional && (name === 'head' || name === 'tail') && arg === '-n') {
      if (!/^[0-9]+$/.test(args[++index] ?? '')) return false
      continue
    }
    if (!positional && arg.startsWith('-')) { if (!flags[name].test(arg)) return false }
    else filenames.push(arg)
  }
  if (!filenames.length) { if (name !== 'ls') return false; filenames.push('.') }
  return (await Promise.all(filenames.map(filename => ordinaryPath(workspace, path.resolve(workspace, cwd, filename), { either:name === 'ls' })))).every(Boolean)
}

// Attachment copies and their extracted text live outside the workspace, but the host
// itself handed these exact files to the run, so reading them needs no confirmation.
async function attachmentRead(attachmentPaths, workspace, input, permission) {
  if (!attachmentPaths.length || (permission && !['read', 'external_directory'].includes(permission))) return false
  const paths = [input.path, input.filePath, input.file_path].filter(value => value !== undefined)
  if (paths.length !== 1 || typeof paths[0] !== 'string') return false
  const target = path.resolve(workspace, paths[0])
  if (!attachmentPaths.some(filename => path.relative(filename, target) === '')) return false
  const stat = await fs.lstat(target).catch(() => null)
  return Boolean(stat?.isFile() && stat.nlink === 1)
}

// Shared host policy, not a filesystem sandbox. Unrecognized operations still ask.
export async function approveTool({ mode, name, input, workspace, permission, excludesGit = false, attachmentPaths = [] }) {
  if (mode === 'full') return true
  if (mode !== 'auto' || !input || typeof input !== 'object' || Array.isArray(input)) return false
  const tool = name?.toLowerCase()
  if (tool === 'read' && await attachmentRead(attachmentPaths, workspace, input, permission)) return true
  const permissions = { read:['read'], write:['edit','write'], edit:['edit'], ls:['list','ls'], list:['list'], glob:['glob'], find:['glob','find'], grep:['grep'], bash:['bash'], shell:['shell','bash'] }
  if (!Object.hasOwn(permissions, tool) || (permission && !permissions[tool].includes(permission))) return false
  try {
    if (tool === 'bash' || tool === 'shell') return await ordinaryCommand(input, workspace)
    const paths = [input.path, input.filePath, input.file_path].filter(value => value !== undefined)
    if (paths.length > 1) return false
    const browsing = ['ls','list','glob','find','grep'].includes(tool)
    const filename = paths[0] ?? (browsing ? '.' : null)
    if (tool === 'grep') return await ordinarySearch(workspace, filename, { excludesGit })
    if (['glob','find'].includes(tool)) {
      // These tools return file names only; reject explicit escapes in glob patterns.
      if (typeof input.pattern !== 'string' || input.pattern.split(/[\\/]/).some(segment => segment === '..') || path.isAbsolute(input.pattern)) return false
      return await ordinarySearch(workspace, filename, { namesOnly:true })
    }
    return await ordinaryPath(workspace, filename, { directory:browsing, create:tool === 'write' || tool === 'edit', allowProjectDotfile:tool === 'read', missing: tool === 'read' || browsing })
  } catch { return false }
}
