export const MAX_ATTACHMENTS = 30
export const MAX_FILE_BYTES = 200 * 1024 * 1024
export const MAX_MODEL_IMAGE_BYTES = 2 * 1024 * 1024
// One chat request body as the kernels send it to the local model proxy, which refuses anything
// larger with HTTP 413. Context that resends images every step must stay under it.
export const MAX_MODEL_REQUEST_BYTES = 8 * 1024 * 1024
export const MAX_GENERATED_IMAGE_BYTES = 20 * 1024 * 1024
export const MAX_GENERATED_VIDEO_BYTES = 200 * 1024 * 1024
export const MAX_PREVIEW_VIDEO_BYTES = 50 * 1024 * 1024
export const MAX_TEXT_BYTES = MAX_FILE_BYTES
export const IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff', 'avif']
export const OFFICE_MIMES = {
  doc: 'application/msword',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  docm: 'application/vnd.ms-word.document.macroEnabled.12',
  dotx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.template',
  xls: 'application/vnd.ms-excel',
  xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  xlsm: 'application/vnd.ms-excel.sheet.macroEnabled.12',
  xltx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.template',
  ppt: 'application/vnd.ms-powerpoint',
  pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  pptm: 'application/vnd.ms-powerpoint.presentation.macroEnabled.12',
  potx: 'application/vnd.openxmlformats-officedocument.presentationml.template',
  odt: 'application/vnd.oasis.opendocument.text',
  ods: 'application/vnd.oasis.opendocument.spreadsheet',
  odp: 'application/vnd.oasis.opendocument.presentation',
  rtf: 'application/rtf',
}
export const OFFICE_EXTENSION_ALIASES = { wps: 'doc', et: 'xls', dps: 'ppt' }
export const TEXT_EXTENSIONS = [
  'txt', 'md', 'markdown', 'json', 'jsonl', 'ndjson', 'csv', 'tsv', 'log',
  'js', 'jsx', 'mjs', 'cjs', 'ts', 'tsx', 'mts', 'cts', 'py', 'css', 'scss', 'sass', 'less',
  'html', 'htm', 'xml', 'yaml', 'yml', 'toml', 'ini', 'env', 'conf', 'cfg', 'properties',
  'sh', 'bat', 'ps1', 'sql', 'rs', 'go', 'java', 'kt', 'swift', 'dart', 'php', 'rb', 'lua', 'r',
  'c', 'h', 'cpp', 'svg', 'vue', 'svelte', 'diff', 'patch', 'graphql', 'proto', 'prisma',
]
export const TEXT_FILENAMES = [
  'dockerfile', 'makefile', 'readme', 'license', 'changelog', 'contributing',
  'authors', 'notice', 'procfile', 'gemfile', 'rakefile',
  '.gitignore', '.gitattributes', '.editorconfig', '.prettierrc', '.eslintrc',
  '.npmrc', '.nvmrc', '.env', '.env.example',
]
const TEXT_EXTENSION_SET = new Set(TEXT_EXTENSIONS)
const TEXT_FILENAME_SET = new Set(TEXT_FILENAMES)
const IMAGE_EXTENSION_SET = new Set(IMAGE_EXTENSIONS)
function attachmentExt(name) {
  const base = String(name || '').split(/[\\/]/).at(-1) || ''
  const dot = base.lastIndexOf('.')
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : ''
}
export function isTextAttachmentName(name) {
  const base = (String(name || '').split(/[\\/]/).at(-1) || '').toLowerCase()
  return TEXT_FILENAME_SET.has(base) || TEXT_EXTENSION_SET.has(attachmentExt(base))
}
export function isSupportedAttachmentName(name) {
  const ext = attachmentExt(name)
  return isTextAttachmentName(name) || Boolean(OFFICE_MIMES[ext] || OFFICE_EXTENSION_ALIASES[ext]) || ext === 'pdf' || IMAGE_EXTENSION_SET.has(ext)
}
export function artifactIds(value = []) {
  if (!Array.isArray(value) || value.length > MAX_ATTACHMENTS || new Set(value).size !== value.length || value.some(id => typeof id !== 'string' || !/^[a-f0-9-]{36}$/.test(id))) throw new Error(`附件列表无效或超过 ${MAX_ATTACHMENTS} 个`)
  return value
}
