// Deterministic hand-in checks for edge runs, read from the files on disk rather than from what
// the model says. Bees (3-4B local models) refuses empty deliverables at hand-in and found that
// prompts alone do not bind small models; Mingbird's completion gate added +0.10. In the ten-case
// run HR-01 delivered a workbook with an empty sheet and several runs generated files without
// publishing them. Each check names the file and the next action.
import fs from 'node:fs'
import path from 'node:path'
import { unzipSync, strFromU8 } from 'fflate'

export const DELIVERABLE_EXTENSIONS = new Set(['.docx', '.xlsx', '.pptx', '.pdf', '.md', '.csv'])
const MAIN_PART = { '.docx': 'word/document.xml', '.xlsx': 'xl/workbook.xml', '.pptx': 'ppt/presentation.xml' }
const SKIP_DIRECTORIES = new Set(['node_modules', '__pycache__'])
const SCAN_LIMIT = 3000

function officeParts(file, wanted) {
  return unzipSync(Buffer.isBuffer(file) ? file : fs.readFileSync(file), { filter: entry => wanted(entry.name) })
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
    if (extension === '.xlsx') {
      const parts = officeParts(file, name => name === 'xl/sharedStrings.xml' || /^xl\/worksheets\/[^/]+\.xml$/.test(name))
      return Object.values(parts).map(buf => strFromU8(buf).replace(/<[^>]+>/g, ' ')).join(' ')
    }
    if (['.md', '.csv', '.txt'].includes(extension)) return new TextDecoder('utf-8', { fatal: true }).decode(fs.readFileSync(file))
  } catch { return '' }
  return ''
}

// Only deterministic character limits ("不超过 330 字", "under 100 字", "within 500 chars") are parsed;
// English word limits ("within 400 words") are intentionally excluded.
const CHAR_LIMIT = /(?:不(?:得)?超(?:过)?|不(?:得)?多(?:于)?|限|最多|至多|within|max(?:imum)?|under|no more than|at most)\s*(\d{2,5})\s*(?:(?:个)?字|chars?|characters?)|(\d{2,5})\s*(?:个)?字(?:以内|以下|之内)/i
const CHAR_LIMIT_GLOBAL = new RegExp(CHAR_LIMIT.source, 'gi')
const DELIVERABLE_NAME = /(?:[\w\u4e00-\u9fff.-]+[/\\])*(?:[a-z0-9][\w.-]*|[\u4e00-\u9fff][\w\u4e00-\u9fff.-]*)\.(?:docx|md|txt)(?![a-z0-9])/gi
const CLAUSE_PUNCTUATION = /[。！？!?；;\n，,]+|\.(?=\s|$)/g
const CLAUSE_CONJUNCTION = /\b(?:and|while|whereas|but)\b|(?:以及|同时|另外|并且|而且|但是|而|且)/gi
// If a clause names a section or subpart outside a matched filename (for example
// "Keep the 摘要 in report.docx under 100 字"), do not enforce that limit against the whole file
// while section extraction is unavailable.
const SECTION_SCOPE = /(?:摘要|概要|简介|引言|前言|导言|背景|正文|结论|总结|结语|附录|目录|标题|开头|结尾|首段|末段|每段|段落|小节|章节|部分|板块|栏目|条目|要点|概述|提要|第\s*[一二三四五六七八九十百\d]+\s*[章节节段部篇条]|\b(?:abstract|summary|intro(?:duction)?|overview|background|conclusion|appendix|section|chapter|paragraph|heading|title|bullet|body(?:\s+text)?|per\s+(?:section|paragraph|item)|part\s+\d+)\b)/i
const WHOLE_FILE_SCOPE = /(?:全文|整篇|整份|整个(?:文件|文档|报告|说明)|总字数|\b(?:whole|entire|full)\s+(?:file|doc(?:ument)?|report|memo|note|text)\b)/i

export const characterCount = text => (String(text || '').match(/\S/gu) || []).length

const escapeRegex = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const overlapsAny = (start, end, spans) => spans.some(span => start < span.end && end > span.start)

function findDeliverableMatches(text, knownNames = []) {
  const matches = []
  if (knownNames.length) {
    const pattern = new RegExp(`(?:[\\w.-]+[/\\\\])*(?:${knownNames.map(escapeRegex).join('|')})(?![a-z0-9])`, 'gi')
    for (const match of text.matchAll(pattern)) {
      const start = match.index, end = start + match[0].length
      const blockedBefore = /[\u4e00-\u9fff]/.test(match[0][0]) ? /[\w\u4e00-\u9fff._-]/ : /[a-z0-9._-]/i
      if (start > 0 && blockedBefore.test(text[start - 1])) continue
      if (overlapsAny(start, end, matches)) continue
      matches.push({ start, end, text: match[0], key: path.basename(match[0]).toLowerCase() })
    }
  }
  for (const match of text.matchAll(DELIVERABLE_NAME)) {
    const start = match.index, end = start + match[0].length
    if (overlapsAny(start, end, matches)) continue
    matches.push({ start, end, text: match[0], key: path.basename(match[0]).toLowerCase() })
  }
  return matches.sort((a, b) => a.start - b.start)
}

function findCharLimitMatches(text) {
  const results = []
  for (const match of text.matchAll(CHAR_LIMIT_GLOBAL)) {
    const limit = Number(match[1] || match[2])
    if (Number.isFinite(limit) && limit > 0) results.push({ start: match.index, end: match.index + match[0].length, limit })
  }
  return results
}

function splitOutsideDeliverables(text, separator, knownNames) {
  const deliverables = findDeliverableMatches(text, knownNames)
  const parts = []
  let last = 0
  for (const match of text.matchAll(separator)) {
    const start = match.index, end = start + match[0].length
    if (overlapsAny(start, end, deliverables)) continue
    parts.push(text.slice(last, start))
    last = end
  }
  parts.push(text.slice(last))
  return parts
}

function splitConjunctionClauses(clause, knownNames) {
  const deliverables = findDeliverableMatches(clause, knownNames)
  for (const match of clause.matchAll(CLAUSE_CONJUNCTION)) {
    const start = match.index, end = start + match[0].length
    if (overlapsAny(start, end, deliverables)) continue
    const left = clause.slice(0, start), right = clause.slice(end)
    const leftLimits = findCharLimitMatches(left), rightLimits = findCharLimitMatches(right)
    const leftFiles = findDeliverableMatches(left, knownNames), rightFiles = findDeliverableMatches(right, knownNames)
    const rightHasScopedLimit = rightLimits.length > 0 && (SECTION_SCOPE.test(right) || WHOLE_FILE_SCOPE.test(right))
    const shouldSplit = (leftLimits.length > 0 && (rightFiles.length > 0 || rightHasScopedLimit))
      || (leftFiles.length > 0 && rightFiles.length > 0 && rightLimits.length > 0)
    if (shouldSplit) return [...splitConjunctionClauses(left, knownNames), ...splitConjunctionClauses(right, knownNames)]
  }
  return [clause]
}

function bindClauseLimits(clause, files, byName, knownNames, limits) {
  const limitMatches = findCharLimitMatches(clause)
  if (!limitMatches.length) return
  const fileMatches = findDeliverableMatches(clause, knownNames)
  const record = (file, limit) => {
    if (file && (!limits.has(file) || limit < limits.get(file))) limits.set(file, limit)
  }

  if (!fileMatches.length) {
    if (files.length === 1 && !SECTION_SCOPE.test(clause) && WHOLE_FILE_SCOPE.test(clause)) {
      record(files[0], Math.min(...limitMatches.map(item => item.limit)))
    }
    return
  }

  if (fileMatches.length === 1) {
    const target = fileMatches[0]
    const scopeText = `${clause.slice(0, target.start)} ${clause.slice(target.end)}`
    if (SECTION_SCOPE.test(scopeText)) return
    record(byName.get(target.key), Math.min(...limitMatches.map(item => item.limit)))
    return
  }

  // Multiple filenames remain in the same clause (for example space-separated pairs or a source
  // file named alongside a constrained deliverable). Pair each limit strictly with its own
  // adjacent filename and check section scope only on that pair's local segment.
  const tokens = [
    ...fileMatches.map(item => ({ kind: 'file', ...item })),
    ...limitMatches.map(item => ({ kind: 'limit', ...item })),
  ].sort((a, b) => a.start - b.start)

  const usedFiles = new Set()
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]
    if (token.kind !== 'limit') continue
    const prev = i > 0 && tokens[i - 1].kind === 'file' ? tokens[i - 1] : null
    const next = i + 1 < tokens.length && tokens[i + 1].kind === 'file' ? tokens[i + 1] : null
    const nextHasOwnLimit = next && i + 2 < tokens.length && tokens[i + 2].kind === 'limit'

    let chosen = null
    if (prev && next) {
      if (!usedFiles.has(prev) && (nextHasOwnLimit || usedFiles.has(next))) chosen = prev
      else if (usedFiles.has(prev) && !usedFiles.has(next)) chosen = next
      else chosen = (token.start - prev.end) <= (next.start - token.end) ? prev : next
    } else if (prev && !usedFiles.has(prev)) {
      chosen = prev
    } else if (next && !usedFiles.has(next)) {
      chosen = next
    }
    if (!chosen) continue
    usedFiles.add(chosen)

    const pairFirst = chosen === prev ? i - 1 : i
    const pairLast = chosen === next ? i + 1 : i
    const segStart = pairFirst > 0 ? tokens[pairFirst - 1].end : 0
    const segEnd = pairLast + 1 < tokens.length ? tokens[pairLast + 1].start : clause.length
    const scopeText = `${clause.slice(segStart, chosen.start)} ${clause.slice(chosen.end, segEnd)}`
    if (SECTION_SCOPE.test(scopeText)) continue
    record(byName.get(chosen.key), token.limit)
  }
}

/**
 * Extracts whole-file character limits from `prompt` for the published text `files`.
 * Only explicitly whole-file scoped limits are bound:
 *  - a limit paired with its own target deliverable filename with no section/subpart qualifier
 *    outside that filename, or
 *  - an explicit whole-file qualifier ("全文", "whole document", etc.) when exactly one text file exists.
 * Section-scoped limits (e.g. "Keep the 摘要 in report.docx under 100 字") and unscoped limits are skipped.
 */
export function scopedWholeFileCharacterLimits(prompt, files) {
  const limits = new Map()
  if (typeof prompt !== 'string' || !prompt || !Array.isArray(files) || !files.length) return limits
  const byName = new Map(files.map(file => [path.basename(file).toLowerCase(), file]))
  const knownNames = [...byName.keys()].sort((a, b) => b.length - a.length)
  for (const sentence of splitOutsideDeliverables(prompt, CLAUSE_PUNCTUATION, knownNames)) {
    for (const clause of splitConjunctionClauses(sentence, knownNames)) {
      bindClauseLimits(clause, files, byName, knownNames, limits)
    }
  }
  return limits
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
  return repeated.size >= 2 ? `${name} contains ${repeated.size} repeated passages (e.g. “${[...repeated][0].slice(0, 20)}…”). Remove the duplicates and regenerate it.` : null
}

function templateProblem(name, text) {
  const found = [...new Set(text.match(TEMPLATE) || [])]
  return found.length >= 2 ? `${name} still has ${found.length} unfilled placeholders (${found.slice(0, 3).join(', ')}). Compute and insert the actual values.` : null
}

const TOTAL_ROW = /^(?:总计|合计|总体|汇总|小计|total|grand\s+total|overall|sum)$/i
const NON_ADDITIVE_HEADER = /(?:率|比|比例|百分比|占比|rate|pct|%|编号|序号|\bid\b|年|月|日|期|平均|均值|avg|单价|系数|档位|标准|阈值|上限|下限|状态|说明)/i
const EXCEL_ERROR = /^#(?:REF!|DIV\/0!|VALUE!|NAME\?|N\/A|NUM!|NULL!)$/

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
      for (let r = 3; r < rows.length; r++) {
        const label = String(rows[r][0]?.value ?? '').trim()
        if (!TOTAL_ROW.test(label)) continue
        const detailRows = rows.slice(1, r).filter(row => !TOTAL_ROW.test(String(row[0]?.value ?? '').trim()))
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

/**
 * Domain-agnostic OOXML integrity checks for .xlsx deliverables (disk path or Buffer):
 * catches formula error cells, unfilled template placeholders, and formulas missing cached <v>
 * values when workbook calcPr does not enable fullCalcOnLoad.
 */
export function xlsxIntegrityProblem(file, officeBytes) {
  if (path.extname(file).toLowerCase() !== '.xlsx') return null
  const input = officeBytes ?? file
  const name = path.basename(file)
  try {
    const parts = officeParts(input, entry => entry === 'xl/workbook.xml' || entry === 'xl/_rels/workbook.xml.rels' || entry === 'xl/sharedStrings.xml' || /^xl\/worksheets\/[^/]+\.xml$/.test(entry))
    const workbook = strFromU8(parts['xl/workbook.xml'] || new Uint8Array())
    const rels = strFromU8(parts['xl/_rels/workbook.xml.rels'] || new Uint8Array())
    const shared = parseSharedStrings(parts['xl/sharedStrings.xml'] ? strFromU8(parts['xl/sharedStrings.xml']) : '')
    const fullCalcOnLoad = /<calcPr\b[^>]*\bfullCalcOnLoad="(?:1|true)"/i.test(workbook)
    const attribute = (tag, attr) => tag.match(new RegExp(`\\s${attr}="([^"]*)"`))?.[1]
    const targets = Object.fromEntries((rels.match(/<Relationship\b[^>]*>/g) || []).map(tag => [attribute(tag, 'Id'), (attribute(tag, 'Target') || '').replace(/^\/?(xl\/)?/, 'xl/')]))

    const errorCells = []
    const uncachedFormulas = []
    const placeholders = new Set()

    for (const entry of shared) {
      for (const hit of entry.match(TEMPLATE) || []) placeholders.add(hit)
    }

    for (const tag of workbook.match(/<sheet\b[^>]*>/g) || []) {
      const sheetName = attribute(tag, 'name') || 'Sheet', id = attribute(tag, 'r:id')
      const sheetBuf = parts[targets[id]]
      if (!sheetBuf) continue
      const xml = strFromU8(sheetBuf)
      for (const rowTag of xml.match(/<row\b[\s\S]*?<\/row>/g) || []) {
        for (const cTag of rowTag.match(/<c\b[^>]*?(?:\/>|>[\s\S]*?<\/c>)/g) || []) {
          const ref = cTag.match(/\sr="([A-Z]+\d+)"/)?.[1] || '?'
          const type = cTag.match(/\st="([^"]*)"/)?.[1] || ''
          const hasFormula = /<f(?:\s|\/?>)/.test(cTag)
          const vMatch = cTag.match(/<v(?:\s[^>]*)?>([\s\S]*?)<\/v>/)
          let cellText = ''
          if (type === 's') {
            const idx = Number(vMatch?.[1])
            cellText = Number.isInteger(idx) ? (shared[idx] ?? '') : ''
          } else if (type === 'inlineStr') {
            cellText = (cTag.match(/<t\b[^>]*>[\s\S]*?<\/t>/g) || []).map(xmlText).join('')
            for (const hit of cellText.match(TEMPLATE) || []) placeholders.add(hit)
          } else if (type === 'e') {
            errorCells.push(`${sheetName}!${ref} (${xmlText(vMatch?.[1] || 'error')})`)
          } else if (vMatch) {
            cellText = xmlText(vMatch[1])
          }
          if (type !== 'e' && cellText && EXCEL_ERROR.test(cellText.trim())) {
            errorCells.push(`${sheetName}!${ref} (${cellText.trim()})`)
          }
          if (hasFormula && !fullCalcOnLoad) {
            const hasCached = vMatch ? (type === 'str' || vMatch[1].trim() !== '') : (type === 'str' && /<v\s*\/>/.test(cTag))
            if (!hasCached) uncachedFormulas.push(`${sheetName}!${ref}`)
          }
        }
      }
    }

    const issues = []
    if (errorCells.length) issues.push(`${name} contains formula error cell(s) (${errorCells.slice(0, 5).join(', ')}). Fix the formulas and recalculate.`)
    if (uncachedFormulas.length) issues.push(`${name} has ${uncachedFormulas.length} formula cell(s) missing cached <v> values without fullCalcOnLoad (${uncachedFormulas.slice(0, 5).join(', ')}). Evaluate and write cached values, or enable fullCalcOnLoad.`)
    if (placeholders.size) issues.push(`${name} still has ${placeholders.size} unfilled placeholder(s) (${[...placeholders].slice(0, 3).join(', ')}). Compute and insert the actual values.`)
    return issues.length ? issues.join(' ') : null
  } catch { return null }
}

/**
 * Return null for a usable deliverable, otherwise a single diagnostic.
 * Callers preparing Office downloads can supply a Buffer and a display name
 * to run the same checks before any file is written.
 */
export function deliverableProblem(file, officeBytes) {
  const name = path.basename(file), extension = path.extname(file).toLowerCase()
  if (officeBytes !== undefined && (!MAIN_PART[extension] || !Buffer.isBuffer(officeBytes))) {
    throw new TypeError('In-memory checks require an Office file name and a Buffer')
  }
  const input = officeBytes ?? file
  let size
  try { size = input === file ? fs.statSync(file).size : input.length } catch { return `${name} does not exist.` }
  if (!size) return `${name} is empty.`
  try {
    if (MAIN_PART[extension]) {
      const parts = officeParts(input, entry => entry === MAIN_PART[extension])
      if (!parts[MAIN_PART[extension]]) return `${name} is not a valid ${extension.slice(1)} file and cannot be opened.`
      if (extension === '.docx') {
        const xml = strFromU8(parts[MAIN_PART[extension]])
        if (!/<w:t[ >]/.test(xml)) return `${name} contains no text.`
        const template = templateProblem(name, (xml.match(/<w:t[^>]*>[^<]*<\/w:t>/g) || []).map(tag => tag.replace(/<[^>]+>/g, '')).join(''))
        if (template) return template
        const repeat = repeatProblem(name, xml)
        if (repeat) return repeat
      }
      if (extension === '.xlsx') {
        // Only a workbook with no data at all: a one-row sheet (a total, a list without findings) is valid.
        const sheets = sheetRows(input)
        if (sheets.length && sheets.every(sheet => sheet.rows <= 1)) return `Every sheet in ${name} has at most one row. Add data if it has only headers. If one row is the complete result, explain that in your reply.`
        const integrity = xlsxIntegrityProblem(file, officeBytes)
        if (integrity) return integrity
      }
    } else if (extension === '.pdf') {
      if (fs.readFileSync(file).subarray(0, 5).toString('latin1') !== '%PDF-') return `${name} is not a valid PDF.`
    } else if (['.md', '.csv'].includes(extension)) {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(fs.readFileSync(file))
      if (!text.trim()) return `${name} has no content.`
      const template = templateProblem(name, text)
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
      try { if (fs.statSync(full).mtimeMs >= since) found.push(full) } catch { /* removed meanwhile */ }
    }
  }
  walk(root, 0)
  return found.sort((a, b) => a.split(path.sep).length - b.split(path.sep).length || a.localeCompare(b))
}
