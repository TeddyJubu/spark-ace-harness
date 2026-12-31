import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'
import { zipSync, strToU8 } from 'fflate'
import { registerDeliveryGate } from '../src/extension/delivery-gate.js'
import { deliverableProblem } from '../src/policy/delivery-check.js'

const archive = files => Buffer.from(zipSync(Object.fromEntries(
  Object.entries(files).map(([name, content]) => [name, strToU8(content)]),
)))

function buildWorkbook({ rowsXml, sharedStrings = null, calcPr = '' }) {
  const files = {
    'xl/workbook.xml': `<workbook>${calcPr}<sheets><sheet name="Summary" r:id="rId1"/></sheets></workbook>`,
    'xl/_rels/workbook.xml.rels': '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
    'xl/worksheets/sheet1.xml': `<worksheet><sheetData>${rowsXml}</sheetData></worksheet>`,
  }
  if (sharedStrings !== null) {
    files['xl/sharedStrings.xml'] = `<sst>${sharedStrings.map(text => `<si><t>${text}</t></si>`).join('')}</sst>`
  }
  return archive(files)
}

function createMockKernel() {
  const handlers = new Map()
  return {
    on(event, fn) {
      if (!handlers.has(event)) handlers.set(event, [])
      handlers.get(event).push(fn)
    },
    getActiveTools: () => ['artifact'],
    emit(event, payload) {
      let last
      for (const fn of handlers.get(event) || []) last = fn(payload)
      return last
    },
  }
}

test('xlsx integrity checks flag errors, templates, and uncached formulas with disk/Buffer parity', async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'xlsx-hardening-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const cases = [
    {
      name: 'error-type-e.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1" t="inlineStr"><is><t>Total</t></is></c></row><row r="2"><c r="A2" t="e"><f>1/0</f><v>#DIV/0!</v></c></row>',
      }),
      match: /formula error cell.*Summary!A2.*#DIV\/0!/,
    },
    {
      name: 'error-literal.xlsx',
      bytes: buildWorkbook({
        sharedStrings: ['Metric', '#REF!'],
        rowsXml: '<row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" t="s"><v>1</v></c></row>',
      }),
      match: /formula error cell.*Summary!A2.*#REF!/,
    },
    {
      name: 'placeholder-shared.xlsx',
      bytes: buildWorkbook({
        sharedStrings: ['Metric', '{total_comp}'],
        rowsXml: '<row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" t="s"><v>1</v></c></row>',
      }),
      match: /unfilled placeholder.*\{total_comp\}/,
    },
    {
      name: 'placeholder-inline.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1" t="inlineStr"><is><t>Metric</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Rate: {overall_rate:.2f}</t></is></c></row>',
      }),
      match: /unfilled placeholder.*\{overall_rate:\.2f\}/,
    },
    {
      name: 'math-braces-ok.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1" t="inlineStr"><is><t>Formula</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Set {x} where y = {a}</t></is></c></row>',
      }),
      match: null,
    },
    {
      name: 'uncached-formula-no-flag.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1"><v>10</v></c></row><row r="2"><c r="A2"><f>SUM(A1:A1)</f></c></row>',
      }),
      match: /missing cached <v> values without fullCalcOnLoad.*Summary!A2/,
    },
    {
      name: 'uncached-formula-fullcalconload.xlsx',
      bytes: buildWorkbook({
        calcPr: '<calcPr fullCalcOnLoad="1"/>',
        rowsXml: '<row r="1"><c r="A1"><v>10</v></c></row><row r="2"><c r="A2"><f>SUM(A1:A1)</f></c></row>',
      }),
      match: null,
    },
    {
      name: 'cached-formula-ok.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1"><v>10</v></c></row><row r="2"><c r="A2"><f>SUM(A1:A1)</f><v>42</v></c></row>',
      }),
      match: null,
    },
    {
      name: 'cached-empty-str-formula-ok.xlsx',
      bytes: buildWorkbook({
        rowsXml: '<row r="1"><c r="A1" t="inlineStr"><is><t>Note</t></is></c></row><row r="2"><c r="A2" t="str"><f>IF(1=1,"","")</f><v></v></c></row>',
      }),
      match: null,
    },
  ]

  for (const item of cases) {
    const file = path.join(dir, item.name)
    const memResult = deliverableProblem(file, item.bytes)
    await writeFile(file, item.bytes)
    const diskResult = deliverableProblem(file)
    assert.equal(diskResult, memResult, `disk/Buffer parity failed for ${item.name}`)
    if (item.match === null) {
      assert.equal(diskResult, null, item.name)
    } else {
      assert.match(diskResult || '', item.match, item.name)
    }
  }
})

test('delivery gate grounds dates from custom read skills and edge_workbook views without self-grounding writers', async t => {
  const workspace = await mkdtemp(path.join(os.tmpdir(), 'delivery-gate-custom-'))
  t.after(() => rm(workspace, { recursive: true, force: true }))
  const report = path.join(workspace, 'report.md')
  await writeFile(report, 'Effective: 2026-11-15. Fabricated: 2025-07-19.\n')

  // 1. Custom read-only skill grounds 2026-11-15, still flags 2025-07-19.
  const k1 = createMockKernel()
  registerDeliveryGate(k1, { cwd: () => workspace })
  k1.emit('input', { text: 'Summarize the contract.', source: 'user' })
  k1.emit('tool_execution_start', { toolCallId: 'c1', toolName: 'skills_op_custom_inspect', args: { data_dir: 'inputs' } })
  k1.emit('tool_execution_end', { toolCallId: 'c1', isError: false, result: { content: 'Contract expires 2026-11-15' } })
  k1.emit('tool_execution_start', { toolCallId: 'c2', toolName: 'artifact', args: { paths: ['report.md'] } })
  k1.emit('tool_execution_end', { toolCallId: 'c2', isError: false })
  const res1 = k1.emit('agent_before_settle', { outcome: 'settled', entries: [] })
  assert.equal(res1?.continue, true)
  const msg1 = res1.entries.at(-1).content
  assert.match(msg1, /2025-07-19/)
  assert.doesNotMatch(msg1, /2026-11-15/)

  // 2. Built-in skills_op_edge_workbook_view grounds source dates.
  const k2 = createMockKernel()
  registerDeliveryGate(k2, { cwd: () => workspace })
  k2.emit('input', { text: 'Check workbook.', source: 'user' })
  k2.emit('tool_execution_start', { toolCallId: 'w1', toolName: 'skills_op_edge_workbook_view', args: { file: 'inputs/source.xlsx' } })
  k2.emit('tool_execution_end', { toolCallId: 'w1', isError: false, result: { content: 'A1: 2026-11-15' } })
  k2.emit('tool_execution_start', { toolCallId: 'w2', toolName: 'artifact', args: { paths: ['report.md'] } })
  k2.emit('tool_execution_end', { toolCallId: 'w2', isError: false })
  const res2 = k2.emit('agent_before_settle', { outcome: 'settled', entries: [] })
  assert.equal(res2?.continue, true)
  const msg2 = res2.entries.at(-1).content
  assert.match(msg2, /2025-07-19/)
  assert.doesNotMatch(msg2, /2026-11-15/)

  // 3. Custom writer returning artifacts[] and built-in writer do NOT self-ground 2025-07-19.
  const k3 = createMockKernel()
  registerDeliveryGate(k3, { cwd: () => workspace })
  k3.emit('input', { text: 'Build report.', source: 'user' })
  k3.emit('tool_execution_start', { toolCallId: 's0', toolName: 'read', args: { path: 'inputs/source.md' } })
  k3.emit('tool_execution_end', { toolCallId: 's0', isError: false, result: { content: 'Real date 2026-11-15' } })
  k3.emit('tool_execution_start', { toolCallId: 's1', toolName: 'skills_op_custom_build', args: { input: 'inputs' } })
  k3.emit('tool_execution_end', {
    toolCallId: 's1',
    isError: false,
    result: { content: JSON.stringify({ artifacts: [path.join(workspace, 'output', 'out.xlsx')], summary: 'Built 2025-07-19' }) },
  })
  k3.emit('tool_execution_start', { toolCallId: 's2', toolName: 'skills_op_edge_word_markdown', args: { output: 'output/out.docx', markdown: '2025-07-19' } })
  k3.emit('tool_execution_end', { toolCallId: 's2', isError: false, result: { content: 'Wrote 2025-07-19' } })
  k3.emit('tool_execution_start', { toolCallId: 's3', toolName: 'artifact', args: { paths: ['report.md'] } })
  k3.emit('tool_execution_end', { toolCallId: 's3', isError: false })
  const res3 = k3.emit('agent_before_settle', { outcome: 'settled', entries: [] })
  assert.equal(res3?.continue, true)
  const msg3 = res3.entries.at(-1).content
  assert.match(msg3, /2025-07-19/)
  assert.doesNotMatch(msg3, /2026-11-15/)

  // 4. Generic *_dir / *_path / *_file source keys ground dates; output_path and output/ input_path do not.
  const k4 = createMockKernel()
  registerDeliveryGate(k4, { cwd: () => workspace })
  k4.emit('input', { text: 'Inspect generic arg keys.', source: 'user' })
  k4.emit('tool_execution_start', { toolCallId: 'g1', toolName: 'skills_op_custom_scan', args: { source_dir: 'inputs', brief_path: 'inputs/brief.md' } })
  k4.emit('tool_execution_end', { toolCallId: 'g1', isError: false, result: { content: 'Signed 2026-11-15' } })
  k4.emit('tool_execution_start', { toolCallId: 'g2', toolName: 'skills_op_custom_export', args: { output_path: 'output/report.xlsx' } })
  k4.emit('tool_execution_end', { toolCallId: 'g2', isError: false, result: { content: 'Exported 2025-07-19' } })
  k4.emit('tool_execution_start', { toolCallId: 'g3', toolName: 'skills_op_custom_read_draft', args: { input_path: 'output/draft.md' } })
  k4.emit('tool_execution_end', { toolCallId: 'g3', isError: false, result: { content: 'Draft 2025-07-19' } })
  k4.emit('tool_execution_start', { toolCallId: 'g4', toolName: 'artifact', args: { paths: ['report.md'] } })
  k4.emit('tool_execution_end', { toolCallId: 'g4', isError: false })
  const res4 = k4.emit('agent_before_settle', { outcome: 'settled', entries: [] })
  assert.equal(res4?.continue, true)
  const msg4 = res4.entries.at(-1).content
  assert.match(msg4, /2025-07-19/)
  assert.doesNotMatch(msg4, /2026-11-15/)
})
