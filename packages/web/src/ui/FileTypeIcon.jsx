// Minimal file-type badge: the extension is the label, colored by broad family.
import clsx from 'clsx'
import css from './slim.module.css'

export function fileExtension(path) { return (String(path).match(/\.([a-z0-9]+)$/i)?.[1] || 'file').toLowerCase() }
export function classifyFileType(path) { return fileExtension(path) }
export function FileTypeIcon({ path, size = 28, className }) {
  const ext = fileExtension(path)
  return <span className={clsx(css.fileTypeIcon, className)} style={{ width: size, height: size, fontSize: Math.max(8, Math.round(size / 3)) }}>{ext.slice(0, 4).toUpperCase()}</span>
}
