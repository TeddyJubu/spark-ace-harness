// Deterministic hand-in checks for edge runs, read from the files on disk rather than from what
// the model says. Bees (3-4B local models) refuses empty deliverables at hand-in and found that
// prompts alone do not bind small models; Mingbird's completion gate added +0.10. In the ten-case
// run HR-01 delivered a workbook with an empty sheet and several runs generated files without
// publishing them. Each check names the file and the next action.
import fs from 'node:fs'
import path from 'node:path'
import { unzipSync, strFromU8 } from 'fflate'

export const DELIVERABLE_EXTENSIONS = new Set(['.docx', '.xlsx', '.xlsm', '.pptx', '.pdf', '.md', '.csv', '.json'])
const MAIN_PART = { '.docx': 'word/document.xml', '.xlsx': 'xl/workbook.xml', '.xlsm': 'xl/workbook.xml', '.pptx': 'ppt/presentation.xml' }
const SKIP_DIRECTORIES = new Set(['node_modules', '__pycache__'])
const OUTPUT_PATH = /(?:^|[/\\])output[/\\]/i
const SCAN_LIMIT = 3000

// Parsed OOXML parts are shared by the deliverable, arithmetic and date checks in one settle pass
// instead of unzipping the same workbook four times (leak #8).
const partsCache = new Map()
function officeParts(file, wanted) {
  let stat
  try { stat = fs.statSync(file) } catch { return {} }
  const key = `${path.resolve(file)}:${stat.mtimeMs}:${stat.size}`
  let all = partsCache.get(key)
  if (!all) {
    all = unzipSync(fs.readFileSync(file))
    if (partsCache.size >= 16) partsCache.delete(partsCache.keys().next().value)
    partsCache.set(key, all)
  }
  return Object.fromEntries(Object.entries(all).filter(([name]) => wanted(name)))
}

function sheetRows(file) {
  const parts = officeParts(file, name => name === 'xl/workbook.xml' || name === 'xl/_rels/workbook.xml.rels' || /^xl\/worksheets\/[^/]+\.xml$/.test(name))
  const workbook = strFromU8(parts['xl/workbook.xml'])
  const rels = strFromU8(parts['xl/_rels/workbook.xml.rels'] || new Uint8Array())
  // Attribute order differs between writers (openpyxl puts Target before Id), so read each one.
  const attribute = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1]
  const targets = Object.fromEntries((rels.match(/<Relationship\b[^>]*>/g) || []).map(tag => [attribute(tag, 'Id'), (attribute(tag, 'Target') || '').replace(/^\/?(xl\/)?/, 'xl/')]))
  return (workbook.match(/<sheet\b[^>]*>/g) || []).map(tag => [attribute(tag, 'name'), attribute(tag, 'r:id')]).flatMap(([name, id]) => {
    const sheet = parts[targets[id]]
    if (!sheet) return []
    return [{ name, rows: (strFromU8(sheet).match(/<row\b/g) || []).length }]
  })
}

// Unfilled script templates in a delivered text (QA-02 handed in {total_comp} and
// {overall_rate:.4f}): a snake_case name, a name with a format spec, or a call in braces. Braces
// in formulas such as {x} or {aₙ} do not match.
const TEMPLATE = /\{(?:[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[a-z_]\w*:[^{}\n]+|[a-z_]\w*\([^{}\n]*\))\}/g
// Bracketed placeholders and the literal （空） that evidence.read used to print for blank cells.
// These are benchmark/evaluator policy: the default gate only checks them when the user explicitly
// asks for placeholders to be filled. Literal TODO/TBD values (e.g. an issue-status CSV) are data.
const PENDING = /\[待补充\]|【待补充】|\[TBD\]|（空）|\(空\)/g
const MONTHS = { jan: 1, january: 1, feb: 2, february: 2, mar: 3, march: 3, apr: 4, april: 4, may: 5, jun: 6, june: 6, jul: 7, july: 7, aug: 8, august: 8, sep: 9, sept: 9, september: 9, oct: 10, october: 10, nov: 11, november: 11, dec: 12, december: 12 }
const pad2 = n => String(n).padStart(2, '0')
const validDate = (y, m, d) => y >= 1990 && y <= 2100 && m >= 1 && m <= 12 && d >= 1 && d <= 31

/**
 * Extract normalized date evidence from text: full YYYY-MM-DD dates, years, and yearless MM-DD mentions
 * (e.g. "12 November", "Nov 12", "11月12日") so combining a document header year with a month-day is never false-flagged.
 */
export function extractDates(text) {
  const full = new Set(), years = new Set(), monthDays = new Set()
  if (typeof text !== 'string' || !text) return { full, years, monthDays }
  const recordFull = (y, mo, d) => {
    if (!validDate(y, mo, d)) return
    const md = `${pad2(mo)}-${pad2(d)}`
    full.add(`${y}-${md}`); years.add(y); monthDays.add(md)
  }
  const recordMD = (mo, d) => { if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) monthDays.add(`${pad2(mo)}-${pad2(d)}`) }
  for (const m of text.matchAll(/\b(20\d{2}|199\d)\b/g)) years.add(+m[1])
  for (const m of text.matchAll(/\b(20\d{2}|199\d)[-/.](\d{1,2})[-/.](\d{1,2})\b/g)) recordFull(+m[1], +m[2], +m[3])
  for (const m of text.matchAll(/(20\d{2}|199\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日/g)) recordFull(+m[1], +m[2], +m[3])
  for (const m of text.matchAll(/(\d{1,2})\s*月\s*(\d{1,2})\s*日/g)) recordMD(+m[1], +m[2])
  for (const m of text.matchAll(/\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(20\d{2}|199\d))?\b/gi)) {
    const mo = MONTHS[m[1].toLowerCase()], d = +m[2]
    if (m[3]) recordFull(+m[3], mo, d); else recordMD(mo, d)
  }
  for (const m of text.matchAll(/\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?(?:,?\s+(20\d{2}|199\d))?\b/gi)) {
    const mo = MONTHS[m[2].toLowerCase()], d = +m[1]
    if (m[3]) recordFull(+m[3], mo, d); else recordMD(mo, d)
  }
  return { full, years, monthDays }
}

export function deliverableText(file) {
  const extension = path.extname(file).toLowerCase()
  try {
    if (extension === '.docx') {
      const parts = officeParts(file, name => name === 'word/document.xml')
      const xml = strFromU8(parts['word/document.xml'] || new Uint8Array())
      return (xml.match(/<w:t[^>]*>[^<]*<\/w:t>/g) || []).map(tag => tag.replace(/<[^>]+>/g, '')).join(' ')
    }
    if (extension === '.xlsx' || extension === '.xlsm') {
      const parts = officeParts(file, name => name === 'xl/sharedStrings.xml' || /^xl\/worksheets\/[^/]+\.xml$/.test(name))
      return Object.values(parts).map(buf => xmlText(strFromU8(buf).replace(/<[^>]+>/g, ' '))).join(' ')
    }
    if (['.md', '.csv'].includes(extension)) return new TextDecoder('utf-8', { fatal: true }).decode(fs.readFileSync(file))
  } catch { return '' }
  return ''
}

/**
 * Flags explicit YYYY-MM-DD dates in a deliverable that never appeared in read sources (neither directly
 * nor via matching source year + month-day) or today's date, catching silent month/day transcription slips
 * at zero model cost.
 */
export function ungroundedDateProblem(file, sourceEvidence, now = new Date()) {
  if (!sourceEvidence || (!sourceEvidence.full?.size && !sourceEvidence.monthDays?.size)) return null
  const found = extractDates(deliverableText(file)).full
  if (!found.size) return null
  const todayUtc = now.toISOString().slice(0, 10)
  const todayLocal = `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}`
  const grounded = date => {
    if (date === todayUtc || date === todayLocal || sourceEvidence.full.has(date)) return true
    const [y, mo, d] = date.split('-')
    return sourceEvidence.years.has(+y) && sourceEvidence.monthDays.has(`${mo}-${d}`)
  }
  const unmatched = [...found].filter(date => !grounded(date))
  if (!unmatched.length) return null
  return `${path.basename(file)} contains date(s) not found in the read sources (${unmatched.slice(0, 3).join(', ')}). Verify each date against the original source and fix any transcription error.`
}

// Body paragraphs (not table cells) that occur more than once: a section written twice.
function repeatProblem(name, xml) {
  const body = xml.replace(/<w:tbl>[\s\S]*?<\/w:tbl>/g, '')
  const seen = new Set(), repeated = new Set()
  for (const paragraph of body.match(/<w:p[ >][\s\S]*?<\/w:p>/g) || []) {
    const text = (paragraph.match(/<w:t[^>]*>[^<]*<\/w:t>/g) || []).map(tag => tag.replace(/<[^>]+>/g, '')).join('').trim()
    if (text.length < 40) continue
    if (seen.has(text)) repeated.add(text)
    seen.add(text)
  }
  return repeated.size >= 1 ? `${name} contains ${repeated.size} repeated passages (e.g. “${[...repeated][0].slice(0, 20)}…”). Remove the duplicates and regenerate it.` : null
}

function templateProblem(name, text, { placeholders = false } = {}) {
  const found = [...new Set([...(text.match(TEMPLATE) || []), ...(placeholders ? (text.match(PENDING) || []) : [])])]
  return found.length >= 1 ? `${name} still has ${found.length} unfilled placeholder(s) (${found.slice(0, 3).join(', ')}). Compute and insert the actual values.` : null
}

const NOTES_SHEET = /^(?:说明|备注|notes?|readme)(?:\s*\d+)?$/i

const TOTAL_ROW = /^(?:总计|合计|总体|汇总|小计|total|grand\s+total|overall|sum)$/i
const NON_ADDITIVE_HEADER = /(?:率|比|比例|百分比|占比|rate|pct|%|编号|序号|\bid\b|年|月|日|期|平均|均值|avg|单价|系数|档位|标准|阈值|上限|下限|状态|说明|年龄|得分|排名|权重)/i
const SUBTOTAL_ROW = /^(?:小计|subtotal|sub-total)$/i

const xmlText = value => value
  .replace(/<[^>]+>/g, '')
  .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
  .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(Number(dec)))
  .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .trim()

function colIndex(ref) {
  const letters = (ref.match(/^[A-Z]+/) || [''])[0]
  let idx = 0
  for (const ch of letters) idx = idx * 26 + (ch.charCodeAt(0) - 64)
  return idx - 1
}

function parseSharedStrings(xml) {
  if (!xml) return []
  return (xml.match(/<si\b[\s\S]*?<\/si>/g) || []).map(si => (si.match(/<t\b[^>]*>[\s\S]*?<\/t>/g) || []).map(xmlText).join(''))
}

function parseSheetCells(xml, shared) {
  const rows = []
  for (const rowTag of xml.match(/<row\b[\s\S]*?<\/row>/g) || []) {
    const row = []
    for (const cTag of rowTag.match(/<c\b[^>]*>(?:[\s\S]*?<\/c>)?/g) || []) {
      const ref = cTag.match(/\sr="([A-Z]+\d+)"/)?.[1]
      if (!ref) continue
      const col = colIndex(ref)
      const type = cTag.match(/\st="([^"]*)"/)?.[1] || ''
      const hasFormula = /<f[\s>]/.test(cTag)
      let raw = null
      if (type === 's') {
        const idx = Number(cTag.match(/<v>([^<]*)<\/v>/)?.[1])
        raw = Number.isInteger(idx) ? (shared[idx] ?? '') : ''
      } else if (type === 'inlineStr') {
        raw = (cTag.match(/<t\b[^>]*>[\s\S]*?<\/t>/g) || []).map(xmlText).join('')
      } else {
        const v = cTag.match(/<v>([^<]*)<\/v>/)?.[1]
        raw = v !== undefined ? (type === 'str' || type === 'b' ? v : Number(v)) : null
      }
      row[col] = { value: raw, formula: hasFormula }
    }
    if (row.some(cell => cell && cell.value !== null && String(cell.value).trim() !== '')) rows.push(row)
  }
  return rows
}

/**
 * Deterministic spreadsheet self-consistency check: catches hand-typed total/summary rows whose
 * hardcoded numeric value contradicts the sum of the additive detail rows directly above them
 * (e.g. 100 + 100 + 65 = 265 typed as 225). Formula cells (=SUM(...)) are trusted without warning.
 */
export function spreadsheetArithmeticProblem(file) {
  if (path.extname(file).toLowerCase() !== '.xlsx') return null
  try {
    const parts = officeParts(file, name => name === 'xl/workbook.xml' || name === 'xl/_rels/workbook.xml.rels' || name === 'xl/sharedStrings.xml' || /^xl\/worksheets\/[^/]+\.xml$/.test(name))
    const workbook = strFromU8(parts['xl/workbook.xml'] || new Uint8Array())
    const rels = strFromU8(parts['xl/_rels/workbook.xml.rels'] || new Uint8Array())
    const shared = parseSharedStrings(parts['xl/sharedStrings.xml'] ? strFromU8(parts['xl/sharedStrings.xml']) : '')
    const attribute = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1]
    const targets = Object.fromEntries((rels.match(/<Relationship\b[^>]*>/g) || []).map(tag => [attribute(tag, 'Id'), (attribute(tag, 'Target') || '').replace(/^\/?(xl\/)?/, 'xl/')]))
    const mismatches = []
    for (const tag of workbook.match(/<sheet\b[^>]*>/g) || []) {
      const sheetName = attribute(tag, 'name'), id = attribute(tag, 'r:id')
      const sheetBuf = parts[targets[id]]
      if (!sheetBuf) continue
      const rows = parseSheetCells(strFromU8(sheetBuf), shared)
      if (rows.length < 4) continue
      const headers = rows[0].map(c => (c ? String(c.value ?? '').trim() : ''))
      // 小计 sums only its own group since the previous subtotal; 总计/合计 sums every detail row.
      let groupStart = 1
      for (let r = 1; r < rows.length; r++) {
        const label = String(rows[r][0]?.value ?? '').trim()
        if (!TOTAL_ROW.test(label)) continue
        const subtotal = SUBTOTAL_ROW.test(label)
        const detailRows = rows.slice(subtotal ? groupStart : 1, r).filter(row => !TOTAL_ROW.test(String(row[0]?.value ?? '').trim()))
        if (subtotal) groupStart = r + 1
        if (detailRows.length < 2) continue
        for (let c = 1; c < headers.length; c++) {
          const header = headers[c] || `col ${c + 1}`
          if (NON_ADDITIVE_HEADER.test(header)) continue
          const totalCell = rows[r][c]
          if (!totalCell || totalCell.formula || typeof totalCell.value !== 'number' || !Number.isFinite(totalCell.value)) continue
          const nums = []
          let nonNumeric = false
          for (const dRow of detailRows) {
            const cell = dRow[c]
            if (!cell || cell.value === null || String(cell.value).trim() === '') continue
            if (typeof cell.value !== 'number' || !Number.isFinite(cell.value)) { nonNumeric = true; break }
            nums.push(cell.value)
          }
          if (nonNumeric || nums.length < 2) continue
          const expected = nums.reduce((a, b) => a + b, 0)
          if (Math.abs(totalCell.value - expected) > Math.max(0.01, Math.abs(expected) * 1e-4)) {
            const shownExp = Number.isInteger(expected) ? expected : Number(expected.toFixed(4))
            mismatches.push(`sheet "${sheetName}" row "${label}" column "${header}" is ${totalCell.value}, but the rows above sum to ${shownExp}`)
          }
        }
      }
    }
    if (!mismatches.length) return null
    return `${path.basename(file)} has arithmetic mismatch(es): ${mismatches.slice(0, 3).join('; ')}. Recalculate with SQL or Excel formulas (=SUM(...)) and regenerate.`
  } catch { return null }
}

/** null when the file is a usable deliverable, otherwise the problem in one sentence. */
export function deliverableProblem(file, { placeholders = false } = {}) {
  const name = path.basename(file), extension = path.extname(file).toLowerCase()
  let stat
  try { stat = fs.statSync(file) } catch { return `${name} does not exist.` }
  if (!stat.size) return `${name} is empty.`
  try {
    if (MAIN_PART[extension]) {
      const parts = officeParts(file, entry => entry === MAIN_PART[extension])
      if (!parts[MAIN_PART[extension]]) return `${name} is not a valid ${extension.slice(1)} file and cannot be opened.`
      if (extension === '.docx') {
        const xml = strFromU8(parts[MAIN_PART[extension]])
        if (!/<w:t[ >]/.test(xml)) return `${name} contains no text.`
        const template = templateProblem(name, (xml.match(/<w:t[^>]*>[^<]*<\/w:t>/g) || []).map(tag => tag.replace(/<[^>]+>/g, '')).join(''), { placeholders })
        if (template) return template
        const repeat = repeatProblem(name, xml)
        if (repeat) return repeat
      }
      if (extension === '.xlsx' || extension === '.xlsm') {
        // Check every data sheet (notes tabs do not count): a workbook whose main sheet is empty is
        // empty even when a 说明 tab has rows (MT-01 r1: 待办 1 row beside 说明 7 rows).
        const sheets = sheetRows(file)
        const dataSheets = sheets.filter(sheet => !NOTES_SHEET.test(sheet.name || ''))
        if (sheets.length && dataSheets.length && dataSheets.every(sheet => sheet.rows <= 1)) return `The data sheet(s) in ${name} have at most one row (${dataSheets.map(sheet => sheet.name).join(', ')}). Add data if they hold only headers. If one row is the complete result, explain that in your reply.`
        if (sheets.length && !dataSheets.length && sheets.every(sheet => sheet.rows <= 1)) return `Every sheet in ${name} has at most one row.`
        const text = deliverableText(file)
        const template = templateProblem(name, text, { placeholders })
        if (template) return template
      }
    } else if (extension === '.pdf') {
      // Sniff the 5-byte signature instead of reading the whole PDF into memory.
      const handle = fs.openSync(file, 'r')
      let header
      try { const buffer = Buffer.alloc(5); fs.readSync(handle, buffer, 0, 5, 0); header = buffer.toString('latin1') } finally { fs.closeSync(handle) }
      if (header !== '%PDF-') return `${name} is not a valid PDF.`
    } else if (['.md', '.csv'].includes(extension)) {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(fs.readFileSync(file))
      if (!text.trim()) return `${name} has no content.`
      const template = templateProblem(name, text, { placeholders })
      if (template) return template
    }
  } catch { return `${name} is corrupt or cannot be opened.` }
  return null
}

/** Deliverable-type files under `root` modified at or after `since` (ms), nearest first. */
export function recentDeliverables(root, since) {
  const found = []
  let seen = 0
  const walk = (directory, depth) => {
    let entries
    try { entries = fs.readdirSync(directory, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (++seen > SCAN_LIMIT || entry.name.startsWith('.')) continue
      const full = path.join(directory, entry.name)
      if (entry.isDirectory()) { if (depth < 4 && !SKIP_DIRECTORIES.has(entry.name)) walk(full, depth + 1); continue }
      if (!entry.isFile() || !DELIVERABLE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) continue
      // Result JSON is intermediate unless it sits under output/ as a deliverable.
      if (path.extname(entry.name).toLowerCase() === '.json' && !OUTPUT_PATH.test(full)) continue
      try { if (fs.statSync(full).mtimeMs >= since) found.push(full) } catch { /* removed meanwhile */ }
    }
  }
  walk(root, 0)
  return found.sort((a, b) => a.split(path.sep).length - b.split(path.sep).length || a.localeCompare(b))
}
