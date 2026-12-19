import path from 'node:path'
import fs from 'node:fs/promises'

export async function windowsBashPath({ platform = process.platform, env = process.env } = {}) {
  if (platform !== 'win32') return undefined
  const directories = (env.PATH || env.Path || '').split(';').filter(directory => path.isAbsolute(directory))
  const candidates = [
    // System32 and WindowsApps hold the WSL launcher, which would run commands inside Linux.
    ...directories.filter(directory => !/^(?:system32|syswow64|windowsapps)$/i.test(path.basename(directory))).map(directory => path.join(directory, 'bash.exe')),
    // Git normally adds only its cmd directory to PATH, including custom installs.
    ...directories.flatMap(directory => [path.resolve(directory, '../bin/bash.exe'), path.resolve(directory, '../usr/bin/bash.exe')]),
    ...[env.ProgramFiles, env['ProgramFiles(x86)']].filter(Boolean).map(directory => path.join(directory, 'Git/bin/bash.exe')),
    ...(env.LOCALAPPDATA ? [path.join(env.LOCALAPPDATA, 'Programs/Git/bin/bash.exe')] : []),
  ]
  for (const candidate of new Set(candidates)) {
    if (await fs.stat(candidate).then(stat => stat.isFile(), error => {
      if (['ENOENT', 'ENOTDIR', 'EACCES', 'EPERM'].includes(error.code)) return false
      throw error
    })) return candidate
  }
  return undefined
}

// The user's Git Bash when installed. Without it the bash tool runs the kernel's PowerShell implementation
// under the same name (see extension/bash-tool.js).
export const windowsShell = windowsBashPath
