import { createReadToolDefinition, detectSupportedImageMimeTypeFromFile } from '@earendil-works/pi-coding-agent'
import { constants, readFileSync } from 'node:fs'
import { access, open, readFile } from 'node:fs/promises'
import { isUtf8 } from 'node:buffer'
import path from 'node:path'
import { KEEP_RECENT_IMAGES } from './image-retention.js'

// Images are resent with every request, so a review that reads one page per turn grows slower
// with each page; see image-retention.js for how older images leave the context.
const IMAGE_GUIDELINES = [
  `Images do not stay in context: as they accumulate, all but the ${KEEP_RECENT_IMAGES} most recent ones, and earlier reads of the same file, are replaced by a note. Write down what you observe in an image before moving on, and read the file again if you need to see it.`,
  'To review several pages or screenshots, combine them into one image (for example a contact sheet) or read them in the same response instead of one image per turn. Stop the visual check once the result meets the request.',
]

// Office files are read with the same read the model reaches for first: in the 20261118 runs
// read was called in 14 of 14 tasks and 20 calls hit a .docx or .xlsx, each costing a failed step
// before the model found the evidence skill. Here those files come back as text, one block per line
// with its locator, through the evidence skill's read operation.
const OFFICE = /\.(docx|xlsx|xlsm|pptx|pdf)$/i
const WINDOWS_TEXT = /\.(txt|log|csv|tsv|md|json)$/i
// The kernel shows at most 50 KB of a read, so one page of that size is all it can use: the file is
// extracted once instead of once per small page.
const PAGE_CHARS = 50000

function evidenceReader() {
  const url = process.env.SPARKACEHARNESS_SKILL_BRIDGE_URL, token = process.env.SPARKACEHARNESS_SKILL_BRIDGE_TOKEN, file = process.env.SPARKACEHARNESS_SKILL_TOOLS_FILE
  if (!url || !token || !file) return null
  const tool = JSON.parse(readFileSync(file, 'utf8')).find(item => item._meta?.['sparkaceharness/skill']?.id === 'edge-evidence' && item._meta['sparkaceharness/skill'].operation === 'read')
  if (!tool) return null
  const call = async (args, signal) => {
    const response = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify({ jsonrpc: '2.0', id: `read-${Date.now()}`, method: 'tools/call', params: { name: tool.name, arguments: args } }), signal })
    const payload = await response.json()
    const text = payload.result?.content?.map(item => item.text || '').join('\n') || payload.error?.message || 'Read failed'
    if (!response.ok || payload.error || payload.result?.isError) throw new Error(text)
    return JSON.parse(text)
  }
  return async (file, cwd, signal) => {
    const lines = []
    const result = await call({ file: (path.relative(cwd, file) || file).split(path.sep).join('/'), max_chars: PAGE_CHARS }, signal)
    for (const block of result.blocks || []) lines.push(block.fragment ? block.fragment : `[${block.locator}] ${block.text}`)
    if (result.next_offset !== null && result.next_offset !== undefined) lines.push(`(Showing the first ${result.next_offset}/${result.total_blocks} blocks. Continue with skills_op_edge_evidence_read and offset: ${result.next_offset}.)`)
    return Buffer.from(lines.join('\n'))
  }
}

// Keep the kernel's read tool and only replace its file operations: bytes that are not
// UTF-8 text or a supported image never reach the model as decoded garbage.
export function registerReadTool(kernel, { cwd = process.cwd() } = {}) {
  const office = evidenceReader()
  const definition = createReadToolDefinition(cwd, {
    operations: {
      access: file => access(file, constants.R_OK),
      detectImageMimeType: detectSupportedImageMimeTypeFromFile,
      async readFile(file, options = {}) {
        if (office && OFFICE.test(file)) return office(file, cwd, options?.signal)
        // Sniff the first 8 KB before reading a whole file: large binaries are refused without loading them.
        const handle = await open(file, 'r')
        let sample
        try {
          const buffer = Buffer.alloc(8192)
          const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0)
          sample = buffer.subarray(0, bytesRead)
        } finally { await handle.close() }
        // UTF-16LE with a BOM is text, not a binary file full of NUL bytes.
        if (sample[0] === 0xFF && sample[1] === 0xFE) {
          const text = new TextDecoder('utf-16le').decode(await readFile(file))
          return Buffer.from(text.replace(/^﻿/, ''))
        }
        if (!sample.includes(0)) {
          const buffer = await readFile(file)
          // Text that Excel or Notepad on Chinese Windows saved as GB18030 is decoded, not refused.
          if (isUtf8(buffer)) return buffer
          if (WINDOWS_TEXT.test(file)) {
            try { return Buffer.from(new TextDecoder('gb18030', { fatal: true }).decode(buffer)) } catch { /* invalid encoding */ }
          }
        }
        if (await detectSupportedImageMimeTypeFromFile(file)) return readFile(file)
        const kind = path.extname(file) ? `The ${path.extname(file)} file` : 'The file'
        throw new Error(`read supports UTF-8 text and recognized images${office ? ', as well as Word, PowerPoint, Excel, and PDF' : ''}. ${kind} is binary or has an unrecognized encoding. Use a skill or parser for its format. Changing offset will not fix this.`)
      },
    },
  })
  kernel.registerTool({ ...definition, promptGuidelines: [...definition.promptGuidelines, ...IMAGE_GUIDELINES] })
}
