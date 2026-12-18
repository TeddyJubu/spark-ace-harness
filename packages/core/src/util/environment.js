// The variables Windows itself defines for every process. Programs, system libraries and shell
// components expand them without checking, so a process that lacks one misbehaves in ways that
// look unrelated (a literal %SystemDrive% folder, silent exits, missing program directories).
const MACHINE = ['SystemDrive', 'SystemRoot', 'WINDIR', 'ComSpec', 'OS', 'COMPUTERNAME', 'DriverData',
  'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE', 'PROCESSOR_ARCHITEW6432', 'PROCESSOR_IDENTIFIER', 'PROCESSOR_LEVEL', 'PROCESSOR_REVISION',
  'ALLUSERSPROFILE', 'ProgramData', 'PUBLIC', 'ProgramFiles', 'ProgramFiles(x86)', 'ProgramW6432',
  'CommonProgramFiles', 'CommonProgramFiles(x86)', 'CommonProgramW6432', 'TEMP', 'TMP']
const USER = ['USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'HOMEDRIVE', 'HOMEPATH', 'USERNAME', 'USERDOMAIN', 'USERDOMAIN_ROAMINGPROFILE', 'LOGONSERVER', 'SESSIONNAME']

export function windowsEnvironment(environment, { user = false } = {}) {
  // Windows names are case-insensitive, but a copied environment object is not.
  const values = new Map(Object.entries(environment).map(([key, value]) => [key.toUpperCase(), value]))
  return Object.fromEntries([...MACHINE, ...(user ? USER : [])].flatMap(key => values.get(key.toUpperCase()) ? [[key, values.get(key.toUpperCase())]] : []))
}

const DETAIL_BYTES = 4096
// A diagnostic line with credentials removed, bounded in size.
export function diagnosticDetail(value) {
  if (typeof value !== 'string') return undefined
  let text = value.replace(/\r/g, '')
    .replace(/(bearer\s+)[^\s"']+/gi, '$1[redacted]')
    .replace(/\b(sk-|ak-|sess-)[\w-]{8,}/gi, '$1[redacted]')
    .replace(/((?:api[_-]?key|token|secret|password|authorization)["']?\s*[:=]\s*["']?)[^\s"',;]+/gi, '$1[redacted]')
    .trim()
  if (!text) return undefined
  if (text.length > DETAIL_BYTES) text = text.slice(-DETAIL_BYTES)
  return text || undefined
}
