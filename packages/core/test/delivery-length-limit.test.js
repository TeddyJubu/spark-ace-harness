import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { zipSync, strToU8 } from 'fflate'
import { scopedWholeFileCharacterLimits } from '../src/policy/delivery-check.js'
import { registerDeliveryGate } from '../src/extension/delivery-gate.js'

async function writeDocx(file, text) {
  const xml = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>${text}</w:t></w:r></w:p></w:body></w:document>`
  await fs.writeFile(file, Buffer.from(zipSync({ 'word/document.xml': strToU8(xml) })))
}

function createMockKernel() {
  const handlers = new Map()
  return {
    on(event, handler) { handlers.set(event, handler) },
    getActiveTools: () => ['artifact'],
    emit(event, payload) { return handlers.get(event)?.(payload) },
  }
}

async function runGate(t, { prompt, files }) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'delivery-length-'))
  t.after(() => fs.rm(dir, { recursive: true, force: true }))
  const paths = []
  for (const [name, text] of Object.entries(files)) {
    const file = path.join(dir, name)
    if (name.endsWith('.docx')) await writeDocx(file, text)
    else await fs.writeFile(file, text, 'utf8')
    paths.push(name)
  }
  const kernel = createMockKernel()
  registerDeliveryGate(kernel, { cwd: () => dir })
  kernel.emit('input', { text: prompt, source: 'user' })
  kernel.emit('tool_execution_start', { toolCallId: 'call-1', toolName: 'artifact', args: { paths } })
  kernel.emit('tool_execution_end', { toolCallId: 'call-1', toolName: 'artifact', isError: false, result: { content: [] } })
  return kernel.emit('agent_before_settle', { outcome: 'completed', entries: [] })
}

test('section-scoped limits with a filename (e.g. "Keep the 摘要 in report.docx under 100 字") do not bind to the whole file', async t => {
  const prompt = 'Keep the 摘要 in report.docx under 100 字'
  assert.equal(scopedWholeFileCharacterLimits(prompt, ['/tmp/report.docx']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('report.docx 中的摘要不超过 100 字', ['/tmp/report.docx']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('Keep the executive summary in report.docx under 100 字', ['/tmp/report.docx']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('Section 2 of notes.md at most 80 字', ['/tmp/notes.md']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('每段不超过 50 字', ['/tmp/report.docx']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('不超过 100 字', ['/tmp/report.docx']).size, 0)

  const verdict = await runGate(t, {
    prompt,
    files: { 'report.docx': '摘要：简短概述。' + '正'.repeat(240) },
  })
  assert.equal(verdict, undefined, 'section-scoped limit must not count the full report.docx file')
})

test('explicitly scoped whole-file limits are enforced only on their target deliverable', async t => {
  // Explicit filename targets only that file, not sibling deliverables.
  const verdict1 = await runGate(t, {
    prompt: 'Keep report.docx under 100 字',
    files: { 'report.docx': '报'.repeat(150), 'appendix.md': '附'.repeat(300) },
  })
  assert.ok(verdict1?.continue, 'explicit whole-file limit on report.docx must trigger when exceeded')
  assert.match(verdict1.entries[0].content, /report\.docx/)
  assert.doesNotMatch(verdict1.entries[0].content, /appendix\.md/)

  // A file literally named 摘要.docx with no separate section qualifier IS a whole-file target.
  const verdict2 = await runGate(t, {
    prompt: 'Keep 摘要.docx under 100 字',
    files: { '摘要.docx': '摘'.repeat(140) },
  })
  assert.ok(verdict2?.continue, 'explicit whole-file limit on 摘要.docx must still be enforced')
  assert.match(verdict2.entries[0].content, /摘要\.docx/)

  // Explicit whole-file qualifier applies only when a single text deliverable is published.
  assert.equal(scopedWholeFileCharacterLimits('全文不超过 100 字', ['/tmp/report.docx']).get('/tmp/report.docx'), 100)
  assert.equal(scopedWholeFileCharacterLimits('全文不超过 100 字', ['/tmp/report.docx', '/tmp/notes.md']).size, 0)
  assert.equal(scopedWholeFileCharacterLimits('Keep draft.md under 100 字', ['/tmp/report.docx']).size, 0)

  // Mixed prompt: whole-file 150-char cap applies, section 30-char cap does not override it.
  const mixedPrompt = 'report.docx 全文不超过 150 字，其中摘要不超过 30 字'
  assert.equal(scopedWholeFileCharacterLimits(mixedPrompt, ['/tmp/report.docx']).get('/tmp/report.docx'), 150)
  const okVerdict = await runGate(t, {
    prompt: mixedPrompt,
    files: { 'report.docx': '文'.repeat(120) },
  })
  assert.equal(okVerdict, undefined, 'section limit of 30 must not override whole-file limit of 150')
})
