/**
 * General-purpose date + metric extraction and periodic aggregation for local knowledge documents.
 * Supports arbitrary business metrics (operations daily reports, sales, finance, engineering)
 * without hardcoding a closed set of domain-specific fields, while keeping common alias normalization.
 */

const CUMULATIVE_OR_RATIO_METRIC = /(累计|截止|总计|余额|存量|留存|率|占比|比例|均价|均值|平均|UV|独立访客|活跃|在线|DAU|MAU|WAU)/i

const METRIC_ALIASES = [
  [/^(?:当日)?(?:新增用户(?:数)?|新增人数|新增)$/i, '新增用户'],
  [/^(?:当日)?(?:UV|独立访客(?:数)?)$/i, 'UV'],
  [/^(?:当日)?(?:活跃用户(?:数)?|活跃UV|活跃|DAU)$/i, '活跃用户'],
  [/^(?:累计用户(?:总数|数量|数)?|截止当日用户(?:数)?|总用户(?:数)?|累计)$/i, '累计用户'],
  [/^(?:当日)?(?:PV|浏览量|页面浏览量)$/i, 'PV'],
]

export function normalizeDateString(value) {
  const str = String(value || '')
  const match = str.match(/(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})/)
    || str.match(/\b(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\b/)
  if (!match) return ''
  const year = Number(match[1])
  const month = Number(match[2])
  const day = Number(match[3])
  if (month < 1 || month > 12 || day < 1 || day > 31) return ''
  return `${year}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`
}

export function normalizeMetricKey(rawKey) {
  const clean = String(rawKey || '')
    .replace(/^[-*•·\d.\s()（）【】[\]]+/, '')
    .replace(/[：:\s]+$/, '')
    .trim()
  if (!clean || clean.length > 24) return ''
  if (/^(?:统计日期|业务日期|日报日期|数据日期|日期|时间|主题|发件人|收件人|抄送|附件|编号|序号|单号|审批单号|状态|备注|说明|版本|页码)$/i.test(clean)) {
    return ''
  }
  for (const [pattern, canonical] of METRIC_ALIASES) {
    if (pattern.test(clean)) return canonical
  }
  return clean
}

function parseNumericToken(rawNum) {
  const clean = String(rawNum || '').replace(/[,，\s]/g, '')
  if (!clean || !/^-?\d+(?:\.\d+)?$/.test(clean)) return null
  const num = Number(clean)
  return Number.isFinite(num) ? num : null
}

/**
 * Extracts structured `(bizDate, metricKey, metricVal, unit)` facts from any document title + body.
 * Recognizes both key-value lines ("指标名：1,234 单位") and Markdown/pipe tables with a date column.
 */
export function extractDocumentMetrics(title, text) {
  const body = String(text || '')
  const out = []
  const seen = new Set()

  const explicitDate = body.match(/(?:统计日期|业务日期|日报日期|数据日期|日期)\s*[：:]\s*(20\d{2}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}|20\d{6})/)
  const docDate = normalizeDateString(explicitDate?.[1]) || normalizeDateString(title)

  const pushMetric = (bizDate, rawKey, rawVal, unit = '') => {
    if (!bizDate) return
    const key = normalizeMetricKey(rawKey)
    const val = parseNumericToken(rawVal)
    if (!key || val === null) return
    const dedup = `${bizDate}|${key}`
    if (seen.has(dedup)) return
    seen.add(dedup)
    out.push({ bizDate, metricKey: key, metricVal: val, unit: String(unit || '').trim().slice(0, 16) })
  }

  // 1. Key-value lines (supports multiple comma/semicolon-separated metrics on one line)
  if (docDate) {
    const lines = body.split(/\r?\n/)
    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed || trimmed.length > 260) continue
      // Ignore quoted email replies
      if (trimmed.startsWith('>')) continue
      const segments = trimmed.split(/[；;｜|]+/)
      for (const seg of segments) {
        const m = seg.match(/^\s*[-*•·]?\s*\*{0,2}([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9_()（）/\-]{0,22}?)\*{0,2}\s*[：:]\s*(-?\d[\d,，]*(?:\.\d+)?)\s*(%|万元|亿元|元|人|次|个|条|件|台|小时|天|ms|s|GB|MB)?\s*$/)
        if (m) {
          pushMetric(docDate, m[1], m[2], m[3] || '')
        }
      }
    }
  }

  // 2. Pipe/CSV tabular rows with explicit Date column
  const lines = body.split(/\r?\n/)
  for (let i = 0; i < lines.length - 1; i += 1) {
    const headerLine = lines[i].trim()
    if (!headerLine.includes('|') && !headerLine.includes(',')) continue
    const sep = headerLine.includes('|') ? '|' : ','
    const cols = headerLine.split(sep).map(c => c.trim()).filter(Boolean)
    if (cols.length < 2 || cols.length > 16) continue
    const dateCol = cols.findIndex(c => /^(?:日期|统计日期|业务日期|日报日期|date)$/i.test(c))
    if (dateCol < 0) continue

    let j = i + 1
    if (j < lines.length && /^[\s|:\-,]+$/.test(lines[j])) j += 1
    for (; j < lines.length; j += 1) {
      const rowLine = lines[j].trim()
      if (!rowLine || !rowLine.includes(sep)) break
      const cells = rowLine.split(sep).map(c => c.trim()).filter((_, idx, arr) => !(sep === '|' && (idx === 0 || idx === arr.length - 1) && !arr[idx]))
      if (cells.length !== cols.length) break
      const rowDate = normalizeDateString(cells[dateCol])
      if (!rowDate) continue
      for (let c = 0; c < cols.length; c += 1) {
        if (c === dateCol) continue
        const vm = cells[c].match(/^(-?\d[\d,，]*(?:\.\d+)?)\s*(%|万元|亿元|元|人|次|个|条|件)?$/)
        if (vm) pushMetric(rowDate, cols[c], vm[1], vm[2] || '')
      }
    }
    i = j
  }

  return out
}

export function isPeriodicStatisticsQuery(query) {
  const text = String(query || '')
  return /(?:日报|周报|月报|逐日|按天|每日|每天|趋势|统计表|汇总表|缺报|冲突|近\s*[0-9０-９]+\s*(?:天|日)|最近\s*[0-9０-９]+\s*(?:天|日)|过去\s*[0-9０-９]+\s*(?:天|日))|(?:(?:新增|UV|活跃|累计|PV|回款|营收|缺陷|完成率).*(?:统计|汇总|趋势|对比|合计|总计|多少))/i.test(text)
}

function parseRelativeDay(offset) {
  const d = new Date()
  d.setDate(d.getDate() + offset)
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

/**
 * Aggregates persisted `doc_metrics` rows into daily series, conflict flags, missing-day counts,
 * and per-metric summaries (first / last / delta / sum for additive metrics).
 */
export function computeMetricStatistics(metricRows, query = '') {
  const text = String(query || '')
  if (!metricRows.length) {
    return { rows: [], metrics: [], summary: [], missingDays: 0, conflicts: 0 }
  }

  // Group raw rows into per-(docId, bizDate) records
  const docDayMap = new Map()
  const allMetricKeys = new Set()
  for (const r of metricRows) {
    const key = `${r.bizDate}|${r.docId}`
    let rec = docDayMap.get(key)
    if (!rec) {
      rec = {
        day: r.bizDate,
        docId: r.docId,
        sourceId: r.sourceId,
        sourceName: r.sourceName,
        title: r.title,
        versionTs: r.versionTs || 0,
        values: {},
        units: {},
      }
      docDayMap.set(key, rec)
    }
    rec.values[r.metricKey] = r.metricVal
    if (r.unit) rec.units[r.metricKey] = r.unit
    allMetricKeys.add(r.metricKey)
  }

  const allKeys = [...allMetricKeys]
  // Match requested metrics mentioned in the query (including alias matching)
  const matchedKeys = allKeys.filter(k => {
    if (text.toLowerCase().includes(k.toLowerCase())) return true
    if (k === '新增用户' && /新增/.test(text)) return true
    if (k === 'UV' && /\bUV\b|独立访客/i.test(text)) return true
    if (k === '活跃用户' && /活跃|DAU/i.test(text)) return true
    if (k === '累计用户' && /累计|截止/.test(text)) return true
    if (k === 'PV' && /\bPV\b|浏览量/i.test(text)) return true
    return false
  })
  const metrics = matchedKeys.length ? matchedKeys : allKeys.slice(0, 8)

  const records = [...docDayMap.values()].filter(rec => metrics.some(m => typeof rec.values[m] === 'number'))
  const dates = [...text.matchAll(/20\d{2}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}/g)].map(m => normalizeDateString(m[0])).filter(Boolean)
  const recentMatch = /(?:近|最近|过去)\s*([0-9０-９]+)\s*(?:天|日)/.exec(text)
  const relativeMatch = /前天|昨天|今日|今天/.exec(text)
  if (!dates.length && !recentMatch && relativeMatch) {
    const offset = relativeMatch[0] === '前天' ? -2 : relativeMatch[0] === '昨天' ? -1 : 0
    dates.push(parseRelativeDay(offset))
  }

  const uniqueDaysSorted = [...new Set(records.map(r => r.day))].sort()
  let selectedDays
  if (dates.length >= 2) {
    const [from, to] = dates[0] <= dates[1] ? [dates[0], dates[1]] : [dates[1], dates[0]]
    selectedDays = new Set(uniqueDaysSorted.filter(d => d >= from && d <= to))
  } else if (dates.length === 1) {
    selectedDays = new Set(uniqueDaysSorted.filter(d => d === dates[0]))
  } else if (recentMatch) {
    const n = Number(recentMatch[1].replace(/[０-９]/g, ch => String(ch.charCodeAt(0) - 0xff10)))
    selectedDays = new Set(uniqueDaysSorted.slice(-Math.max(1, n)))
  } else {
    selectedDays = new Set(uniqueDaysSorted)
  }

  const byDay = new Map()
  for (const rec of records) {
    if (!selectedDays.has(rec.day)) continue
    const list = byDay.get(rec.day) || []
    list.push(rec)
    byDay.set(rec.day, list)
  }

  const ordered = [...byDay.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([day, versions]) => {
      versions.sort((a, b) => (a.versionTs || 0) - (b.versionTs || 0))
      const latest = versions.at(-1)
      const mergedValues = {}
      const mergedUnits = {}
      const conflicts = []
      for (const m of metrics) {
        const distinct = new Set()
        for (const v of versions) {
          if (typeof v.values[m] === 'number') {
            distinct.add(v.values[m])
            mergedValues[m] = v.values[m]
            if (v.units[m]) mergedUnits[m] = v.units[m]
          }
        }
        if (distinct.size > 1) conflicts.push(m)
      }
      return {
        day,
        docId: latest.docId,
        sourceId: latest.sourceId,
        sourceName: latest.sourceName,
        title: latest.title,
        versions: versions.length,
        conflicts,
        values: mergedValues,
        units: mergedUnits,
      }
    })

  const summary = metrics.map(metric => {
    const vals = ordered.map(r => r.values[metric]).filter(v => typeof v === 'number')
    const unit = ordered.find(r => r.units[metric])?.units[metric] || ''
    const entry = { metric, unit, count: vals.length }
    if (vals.length) {
      entry.first = vals[0]
      entry.last = vals.at(-1)
      entry.delta = Number((entry.last - entry.first).toFixed(4))
      if (!CUMULATIVE_OR_RATIO_METRIC.test(metric)) {
        entry.sum = Number(vals.reduce((acc, v) => acc + v, 0).toFixed(4))
      }
    }
    return entry
  })

  let missingDays = 0
  if (ordered.length >= 2) {
    const start = new Date(`${ordered[0].day}T00:00:00Z`)
    const end = new Date(`${ordered.at(-1).day}T00:00:00Z`)
    const seenDays = new Set(ordered.map(r => r.day))
    for (let cursor = new Date(start); cursor <= end; cursor.setUTCDate(cursor.getUTCDate() + 1)) {
      if (!seenDays.has(cursor.toISOString().slice(0, 10))) missingDays += 1
    }
  }

  return {
    rows: ordered,
    metrics,
    summary,
    missingDays,
    conflicts: ordered.filter(r => r.conflicts.length > 0).length,
  }
}

export function formatStatisticsSummary(result) {
  const rows = result.rows || []
  if (!rows.length) return ''
  const first = rows[0]
  const last = rows.at(-1)
  const header = [
    `共覆盖 ${rows.length} 天（${first.day} 至 ${last.day}）`,
    result.missingDays ? `缺报 ${result.missingDays} 天` : '连续无缺报',
    result.conflicts ? `同日冲突 ${result.conflicts} 天` : '无版本冲突',
  ].join('，')
  const details = (result.summary || []).map(item => {
    const u = item.unit || ''
    const parts = [`${item.metric}：有效 ${item.count} 天`]
    if (item.sum !== undefined) parts.push(`合计 ${item.sum}${u}`)
    if (item.last !== undefined) parts.push(`最新 ${item.last}${u}`)
    return parts.join('，')
  })
  return `周期指标统计（本地计算）\n${header}\n${details.join('\n')}`
}
