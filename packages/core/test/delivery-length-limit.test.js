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

test('multi-file prompts bind each character limit strictly to its own filename', async t => {
  const prompt = 'Keep report.txt under 100 chars and notes.txt under 200 chars'
  const limits = scopedWholeFileCharacterLimits(prompt, ['/tmp/report.txt', '/tmp/notes.txt'])
  assert.equal(limits.size, 2)
  assert.equal(limits.get('/tmp/report.txt'), 100)
  assert.equal(limits.get('/tmp/notes.txt'), 200)

  // End-to-end gate: report.txt < 100 and 100 < notes.txt < 200 must pass without rewrite.
  const passVerdict = await runGate(t, {
    prompt,
    files: { 'report.txt': 'r'.repeat(80), 'notes.txt': 'n'.repeat(150) },
  })
  assert.equal(passVerdict, undefined, 'valid notes.txt between 100 and 200 chars must not be rejected')

  // report.txt > 100 triggers rewrite only for report.txt.
  const reportOver = await runGate(t, {
    prompt,
    files: { 'report.txt': 'r'.repeat(120), 'notes.txt': 'n'.repeat(150) },
  })
  assert.ok(reportOver?.continue, 'report.txt over 100 chars must trigger delivery gate')
  assert.match(reportOver.entries[0].content, /report\.txt/)
  assert.doesNotMatch(reportOver.entries[0].content, /notes\.txt/)

  // notes.txt > 200 triggers rewrite only for notes.txt with its own 200-char limit.
  const notesOver = await runGate(t, {
    prompt,
    files: { 'report.txt': 'r'.repeat(80), 'notes.txt': 'n'.repeat(220) },
  })
  assert.ok(notesOver?.continue, 'notes.txt over 200 chars must trigger delivery gate')
  assert.match(notesOver.entries[0].content, /notes\.txt.*limit of 200/)
  assert.doesNotMatch(notesOver.entries[0].content, /report\.txt/)
})

test('multi-file phrasing variants, unconstrained siblings, and strictest-limit precedence', async t => {
  const pair = ['/tmp/report.txt', '/tmp/notes.txt']

  // Punctuation and separate sentences.
  for (const prompt of [
    'Keep report.txt under 100 chars; notes.txt under 200 chars',
    'Keep report.txt under 100 chars, notes.txt under 200 chars',
    'Keep report.txt under 100 chars. Keep notes.txt under 200 chars.',
    'Keep notes.txt under 200 chars and report.txt under 100 chars',
    'Keep under 100 chars for report.txt and under 200 chars for notes.txt',
    'Keep report.txt under 100 chars and under 200 chars for notes.txt',
    'report.txt 不超过100字，notes.txt 不超过200字',
    'report.txt 不超过100字并且notes.txt 不超过200字',
    'report.txt 不超过100字 notes.txt 不超过200字',
  ]) {
    const limits = scopedWholeFileCharacterLimits(prompt, pair)
    assert.equal(limits.get('/tmp/report.txt'), 100, `report.txt limit for: ${prompt}`)
    assert.equal(limits.get('/tmp/notes.txt'), 200, `notes.txt limit for: ${prompt}`)
    assert.equal(limits.size, 2, `size for: ${prompt}`)
  }

  // End-to-end Chinese multi-file gate pass.
  const zhPass = await runGate(t, {
    prompt: 'report.txt 不超过100字，notes.txt 不超过200字',
    files: { 'report.txt': '报'.repeat(80), 'notes.txt': '注'.repeat(150) },
  })
  assert.equal(zhPass, undefined)

  // Unmentioned sibling and file mentioned without its own limit do not inherit another file's limit.
  const withExtra = scopedWholeFileCharacterLimits(
    'Keep report.txt under 100 chars and notes.txt under 200 chars',
    ['/tmp/report.txt', '/tmp/notes.txt', '/tmp/extra.txt'],
  )
  assert.equal(withExtra.size, 2)
  assert.equal(withExtra.has('/tmp/extra.txt'), false)

  const leftUnconstrained = scopedWholeFileCharacterLimits('Write report.txt and keep notes.txt under 200 chars', pair)
  assert.equal(leftUnconstrained.size, 1)
  assert.equal(leftUnconstrained.get('/tmp/notes.txt'), 200)

  const rightUnconstrained = scopedWholeFileCharacterLimits('Keep report.txt under 100 chars and generate notes.txt', pair)
  assert.equal(rightUnconstrained.size, 1)
  assert.equal(rightUnconstrained.get('/tmp/report.txt'), 100)

  const sourceUnconstrained = scopedWholeFileCharacterLimits(
    'From source.txt write report.txt under 100 chars',
    ['/tmp/source.txt', '/tmp/report.txt'],
  )
  assert.equal(sourceUnconstrained.size, 1)
  assert.equal(sourceUnconstrained.get('/tmp/report.txt'), 100)

  const unconstrainedGate = await runGate(t, {
    prompt: 'Write report.txt and keep notes.txt under 200 chars',
    files: { 'report.txt': 'r'.repeat(250), 'notes.txt': 'n'.repeat(150) },
  })
  assert.equal(unconstrainedGate, undefined, 'file mentioned without a limit must not inherit sibling limit')

  // Multiple explicit limits on the same filename keep the strictest (smallest) limit.
  assert.equal(
    scopedWholeFileCharacterLimits('Keep report.txt under 200 chars and keep report.txt under 100 chars', ['/tmp/report.txt']).get('/tmp/report.txt'),
    100,
  )
  assert.equal(
    scopedWholeFileCharacterLimits('Keep report.txt under 200 chars and under 100 chars', ['/tmp/report.txt']).get('/tmp/report.txt'),
    100,
  )

  // Mixed section-scoped + whole-file across "and", plus hyphenated filenames containing "and"/"summary".
  const mixedAnd = scopedWholeFileCharacterLimits(
    'Keep the 摘要 in report.docx under 100 字 and keep notes.txt under 200 字',
    ['/tmp/report.docx', '/tmp/notes.txt'],
  )
  assert.equal(mixedAnd.size, 1)
  assert.equal(mixedAnd.get('/tmp/notes.txt'), 200)

  assert.equal(
    scopedWholeFileCharacterLimits('Keep report.txt under 150 chars and the summary under 50 chars', ['/tmp/report.txt']).get('/tmp/report.txt'),
    150,
  )
  assert.equal(
    scopedWholeFileCharacterLimits('Keep the 摘要 and key points of report.docx under 100 字', ['/tmp/report.docx']).size,
    0,
  )
  assert.equal(
    scopedWholeFileCharacterLimits('Keep notes-and-summary.txt under 100 chars', ['/tmp/notes-and-summary.txt']).get('/tmp/notes-and-summary.txt'),
    100,
  )
  // A longer filename ending with a published basename must not falsely bind the published file.
  assert.equal(
    scopedWholeFileCharacterLimits('Keep my-report.txt under 100 chars', ['/tmp/report.txt']).size,
    0,
  )
  assert.equal(
    scopedWholeFileCharacterLimits('Keep 总摘要.docx under 100 字', ['/tmp/摘要.docx']).size,
    0,
  )
  assert.equal(
    scopedWholeFileCharacterLimits('请将report.txt控制在100字以内', ['/tmp/report.txt']).get('/tmp/report.txt'),
    100,
  )
})
