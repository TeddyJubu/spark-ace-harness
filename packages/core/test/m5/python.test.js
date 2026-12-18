// M5 Phase 0/1 red-green regression suite for the Python skill runtime (T08-T13, T27-T28).
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { resources, PYTHON, tempDir, runPython, runPythonWarnings } from './helpers.js'
import { pythonProcess } from '../../src/skills/python-process.js'

const pythonDir = path.join(resources, 'python')
const tablesDir = path.join(resources, 'skills/edge-tables/scripts')
const wordDir = path.join(resources, 'skills/edge-word/scripts')
const evidenceDir = path.join(resources, 'skills/edge-evidence/scripts')
const workbookDir = path.join(resources, 'skills/edge-workbook/scripts')
const filesDir = path.join(resources, 'skills/edge-files/scripts')

test('T08 TAB-02: percent metadata, lossless 18-digit IDs, scientific notation and whitespace-only NULLs', async t => {
  const dir = await tempDir(t)
  const result = await runPython(`import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from openpyxl import Workbook
import tabular, tables
base = Path(sys.argv[3])
wb = Workbook(); ws = wb.active; ws.title = "台账"
ws.append(["事项", "完成率"])
ws.append(["甲", 0.05]); ws.append(["乙", 0.5])
ws["B2"].number_format = "0.00%"; ws["B3"].number_format = "0.00%"
wb.save(base / "业务台账.xlsx")
inspected = tables.inspect_file("业务台账.xlsx", base, sheet="台账")

wb = Workbook(); ws = wb.active; ws.title = "ids"
ws.append(["编号", "值"]); ws.append(["123456789012345678", 1]); ws.append(["987654321098765432", 2])
wb.save(base / "ids.xlsx")
wb = Workbook(); ws = wb.active; ws.title = "sci"
ws.append(["值"]); ws.append(["1e-05"]); ws.append(["2.5e-3"])
wb.save(base / "sci.xlsx")
wb = Workbook(); ws = wb.active; ws.title = "space"
ws.append(["名称", "备注"]); ws.append(["a", " "]); ws.append(["b", "x"])
wb.save(base / "space.xlsx")

connection = tabular.connect()
types, _ = tabular.load_tables(connection, ["ids.xlsx", "sci.xlsx", "space.xlsx"], base)
id_rows = connection.execute('SELECT "编号" FROM ids ORDER BY "值"').fetchall()
space_rows = connection.execute('SELECT "备注" FROM space ORDER BY "名称"').fetchall()
connection.close()
print(json.dumps({
  "column_formats": inspected.get("column_formats"),
  "id_type": types["ids"][0].split()[1],
  "id_values": [r[0] for r in id_rows],
  "sci_type": types["sci"][0].split()[1],
  "space_value": space_rows[0][0],
  "space_type": types["space"][1].split()[1],
}, ensure_ascii=False))
`, { args: [pythonDir, tablesDir, dir] })
  assert.ok(result.column_formats && result.column_formats['完成率'], `inspect must expose percent format metadata: ${JSON.stringify(result.column_formats)}`)
  assert.equal(result.column_formats['完成率'].format, '0.00%')
  assert.match(result.column_formats['完成率'].scale, /0\.\.1/)
  assert.equal(result.id_type, 'VARCHAR', 'an 18-digit ID must stay lossless text')
  assert.deepEqual(result.id_values, ['123456789012345678', '987654321098765432'])
  assert.equal(result.sci_type, 'DOUBLE', 'scientific notation floats must type as DOUBLE')
  assert.equal(result.space_value, null, 'a whitespace-only cell must be NULL')
})

test('T09 TAB-04: SELECT string literals stay literal and templates are not silently discovered', async t => {
  const dir = await tempDir(t)
  const result = await runPython(`import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from openpyxl import Workbook
import tabular
base = Path(sys.argv[3])
wb = Workbook(); ws = wb.active; ws.title = "data"
ws.append(["名称", "备注"]); ws.append(["甲", "原值"]); ws.append(["乙", "二值"])
wb.save(base / "data.xlsx")
(base / "inputs" / "模板").mkdir(parents=True)
(base / "inputs").mkdir(exist_ok=True)
wb = Workbook(); ws = wb.active; ws.title = "模板表"
ws.append(["列", "值"]); ws.append(["a", 1])
wb.save(base / "inputs" / "模板" / "x.xlsx")
wb.save(base / "inputs" / "data.xlsx")
connection = tabular.connect()
tables, _ = tabular.load_tables(connection, ["data.xlsx"], base)
headers, types, rows = tabular.query_rows(connection, tables, "SELECT '备注' AS 备注 FROM data")
connection.close()
found_template = tabular.discover("SELECT * FROM 模板表", base)
found_data = tabular.discover("SELECT * FROM data", base)
print(json.dumps({"values": [r[0] for r in rows], "found_template": found_template, "found_data": found_data}, ensure_ascii=False))
`, { args: [pythonDir, tablesDir, dir] })
  assert.deepEqual(result.values, ['备注', '备注'], "a quoted SELECT literal must stay the literal string, not become the column")
  assert.ok(!result.found_template.includes('inputs/模板/x.xlsx'), `templates must not be silently discovered: ${JSON.stringify(result.found_template)}`)
  assert.ok(result.found_data.some(file => file.endsWith('data.xlsx')), `ordinary data files are still discovered: ${JSON.stringify(result.found_data)}`)
})

test('T10 SKL-01: percent formats are per-cell and stray prose creates no surprise 说明 tab', async t => {
  const dir = await tempDir(t)
  const result = await runPython(`import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from openpyxl import load_workbook
import excel
base = Path(sys.argv[3])
spec = "| 指标 | 值 |\\n| --- | --- |\\n| 完成率 | 85.2% |\\n| 人数 | 120 |\\n\\n一些游离文字说明"
out = base / "out.xlsx"
excel.render_markdown(spec, out, base=base)
wb = load_workbook(out)
sheet = wb[wb.sheetnames[0]]
formats = {str(sheet.cell(r, 2).value): sheet.cell(r, 2).number_format for r in (2, 3)}
print(json.dumps({"sheets": wb.sheetnames, "formats": formats}, ensure_ascii=False))
`, { args: [pythonDir, tablesDir, dir] })
  assert.ok(!result.sheets.includes('说明'), `stray prose must not auto-create a 说明 tab: ${JSON.stringify(result.sheets)}`)
  assert.notEqual(result.formats['120'], '0.00%', `a plain number in a percent column must not be formatted as 12000%: ${JSON.stringify(result.formats)}`)
  assert.equal(result.formats['0.852'], '0.00%')
})

test('T11 SKL-02: word.py handles <br>, reports table-inclusive character totals and a page count', async t => {
  const dir = await tempDir(t)
  const result = await runPython(`import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import word
base = Path(sys.argv[2])
spec = "## 标题\\n第一行<br>第二行内容\\n\\n| 列A | 列B |\\n| --- | --- |\\n| 甲 | 乙 |\\n"
result = word.render_markdown(spec, base / "out.docx")
print(json.dumps(result, ensure_ascii=False))
`, { args: [wordDir, dir] })
  assert.ok(result.characters, 'characters reported')
  assert.ok(Number.isFinite(result.characters['total_chars_incl_tables_and_spaces']), `table-inclusive character count missing: ${JSON.stringify(result.characters)}`)
  assert.ok(result.characters['total_chars_incl_tables_and_spaces'] >= result.characters['全文'])
  assert.ok(Number.isInteger(result.pages) && result.pages >= 1, `estimated page count missing: ${JSON.stringify(result)}`)
})

test('T12 SKL-03/EXE-03: no （空）, cached formula values printed, blank PDF cover tolerated, PPTX keeps reading order', async t => {
  const dir = await tempDir(t)
  const result = await runPython(`import json, sys, zipfile, shutil
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from openpyxl import Workbook
import evidence
base = Path(sys.argv[2])

# xlsx with a blank cell and a formula whose cached result is 42
wb = Workbook(); ws = wb.active; ws.title = "数据"
ws.append(["项目", "值"]); ws.append(["A", 1]); ws.append(["B", None]); ws.append(["合计", "=SUM(B2:B3)"])
xlsx = base / "calc.xlsx"
wb.save(xlsx)
patched = base / "calc2.xlsx"
with zipfile.ZipFile(xlsx) as zin, zipfile.ZipFile(patched, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "xl/worksheets/sheet1.xml":
            text = data.decode("utf-8")
            text = text.replace("<f>SUM(B2:B3)</f>", "<f>SUM(B2:B3)</f><v>42</v>")
            data = text.encode("utf-8")
        zout.writestr(item, data)
shutil.move(patched, xlsx)
blocks = evidence.read(xlsx, max_chars=50000)["blocks"]
xlsx_json = json.dumps(blocks, ensure_ascii=False)
sum_text = " ".join(b.get("text", "") for b in blocks if "合计" in b.get("text", ""))

# two-page PDF with a blank cover page
def pdf(pages):
    objects = []
    def add(body): objects.append(body); return len(objects)
    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    content_ids = []
    for body in pages:
        stream = f"<< /Length {len(body)} >>\\nstream\\n{body}\\nendstream"
        content_ids.append(add(stream))
    pages_id = add("")  # placeholder
    for content in content_ids:
        page_ids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"))
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {len(page_ids)} >>"
    catalog = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")
    out = "%PDF-1.4\\n"
    offsets = []
    for index, body in enumerate(objects, 1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{index} 0 obj\\n{body}\\nendobj\\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\\n0 {len(objects) + 1}\\n0000000000 65535 f \\n"
    for offset in offsets: out += f"{offset:010d} 00000 n \\n"
    out += f"trailer\\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\\nstartxref\\n{xref}\\n%%EOF\\n"
    return out.encode("latin-1")
(base / "cover.pdf").write_bytes(pdf(["", "BT /F1 12 Tf 72 720 Td (Hello Page Two) Tj ET"]))
pdf_result = evidence.read(base / "cover.pdf", max_chars=50000)
pdf_text = " ".join(b.get("text", "") for b in pdf_result["blocks"])

# pptx with a heading paragraph before a table
from pptx import Presentation
from pptx.util import Inches
prs = Presentation(); slide = prs.slides.add_slide(prs.slide_layouts[6])
box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)); box.text_frame.text = "标题在前"
table = slide.shapes.add_table(1, 1, Inches(1), Inches(2), Inches(4), Inches(1)).table
table.cell(0, 0).text = "单元格内容"
prs.save(base / "order.pptx")
pptx_text = "\\n".join(b["text"] for b in evidence.read(base / "order.pptx", max_chars=50000)["blocks"])

print(json.dumps({"xlsx_json": xlsx_json, "sum_text": sum_text, "pdf_text": pdf_text, "pptx_text": pptx_text}, ensure_ascii=False))
`, { args: [evidenceDir, dir] })
  assert.ok(!result.xlsx_json.includes('（空）'), 'blank cells must not be rendered as literal （空）')
  assert.match(result.sum_text, /42/, `the cached formula result must be printed: ${result.sum_text}`)
  assert.match(result.pdf_text, /Hello Page Two/, 'a blank cover page must not crash PDF reading')
  assert.ok(result.pptx_text.indexOf('标题在前') >= 0 && result.pptx_text.indexOf('标题在前') < result.pptx_text.indexOf('单元格内容'), `PPTX must keep heading before table: ${result.pptx_text}`)
})

test('T13 SKL-04: workbook.edit validates before replacing and DuckDB external access is blocked', async t => {
  const dir = await tempDir(t)
  // Build a workbook whose formula has a cached value (as Excel would have saved it).
  await runPython(`import sys, zipfile, shutil
from pathlib import Path
from openpyxl import Workbook
base = Path(sys.argv[1])
wb = Workbook(); ws = wb.active; ws.title = "数据"
ws.append(["项目", "值"]); ws.append(["A", 1]); ws.append(["B", "=B2+1"])
xlsx = base / "book.xlsx"
wb.save(xlsx)
patched = base / "book2.xlsx"
with zipfile.ZipFile(xlsx) as zin, zipfile.ZipFile(patched, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "xl/worksheets/sheet1.xml":
            text = data.decode("utf-8").replace("<f>B2+1</f>", "<f>B2+1</f><v>2</v>")
            data = text.encode("utf-8")
        zout.writestr(item, data)
shutil.move(patched, xlsx)
print('{}')
`, { args: [dir] })
  const original = await fs.readFile(path.join(dir, 'book.xlsx'))
  const spec = '| sheet | address | value |\n| --- | --- | --- |\n| 数据 | B2 | 10 |\n'
  const result = await runPython(`import json, shutil, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import workbook
# Deterministic on any machine: pretend LibreOffice is unavailable.
shutil.which = lambda *a, **k: None
if hasattr(workbook, "soffice"):
    workbook.soffice = lambda: None
base = Path(sys.argv[2])
try:
    workbook.edit("book.xlsx", base, ${JSON.stringify(spec)})
    print(json.dumps({"ok": True}))
except Exception as error:
    print(json.dumps({"ok": False, "error": type(error).__name__, "message": str(error)[:200]}))
`, { args: [workbookDir, dir], env: { PATH: '/usr/bin:/bin' } })
  const after = await fs.readFile(path.join(dir, 'book.xlsx'))
  assert.equal(createHash('sha256').update(after).digest('hex'), createHash('sha256').update(original).digest('hex'),
    'a failed edit must leave the original workbook byte-identical')
  assert.equal(result.ok, false, 'edit without LibreOffice must report the recalculation failure')
  const external = await runPython(`import json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import workbook
try:
    result = workbook.query("book.xlsx", Path(sys.argv[2]), "SELECT * FROM read_text('/etc/hosts')")
    print(json.dumps({"blocked": False, "rows": result.get("row_count")}))
except Exception as error:
    print(json.dumps({"blocked": True, "error": type(error).__name__}))
`, { args: [workbookDir, dir] })
  assert.equal(external.blocked, true, 'DuckDB external file access must be blocked')
})

test('T27 #12/#27/#28/#29: no ResourceWarnings, no WORKBOOKS/NOTES globals and no leaked file handles', async t => {
  const dir = await tempDir(t)
  const { stderr, stdout } = await runPythonWarnings(`import gc, json, sys, zipfile
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[3]); sys.path.insert(0, sys.argv[4])
from openpyxl import Workbook
import tabular, tables, workbook, evidence
base = Path(sys.argv[5])
import excel

# a workbook for edit()
wb = Workbook(); ws = wb.active; ws.title = "数据"
ws.append(["项目", "值"]); ws.append(["A", 1]); ws.append(["B", "=B2+1"])
xlsx = base / "book.xlsx"; wb.save(xlsx)
patched = base / "book2.xlsx"
with zipfile.ZipFile(xlsx) as zin, zipfile.ZipFile(patched, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "xl/worksheets/sheet1.xml":
            data = data.decode("utf-8").replace("<f>B2+1</f>", "<f>B2+1</f><v>2</v>").encode("utf-8")
        zout.writestr(item, data)
patched.replace(xlsx)
try:
    workbook.edit("book.xlsx", base, "| sheet | address | value |\\n| --- | --- | --- |\\n| 数据 | B2 | 10 |\\n")
except Exception:
    pass

# excel.render error path (formula error after recalculation)
try:
    excel.render_markdown("| 列 |\\n| --- |\\n| =1/0 |", base / "err.xlsx", base=base)
except Exception:
    pass

# evidence.read on a 2-page PDF with a blank cover page
def pdf(pages):
    objects = []
    def add(body): objects.append(body); return len(objects)
    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    contents = [add(f"<< /Length {len(body)} >>\\nstream\\n{body}\\nendstream") for body in pages]
    pages_id = add("")
    kids = [add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font} 0 R >> >> /Contents {c} 0 R >>") for c in contents]
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in kids)}] /Count {len(kids)} >>"
    catalog = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")
    out = "%PDF-1.4\\n"; offsets = []
    for index, body in enumerate(objects, 1):
        offsets.append(len(out.encode("latin-1"))); out += f"{index} 0 obj\\n{body}\\nendobj\\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\\n0 {len(objects) + 1}\\n0000000000 65535 f \\n" + "".join(f"{o:010d} 00000 n \\n" for o in offsets)
    out += f"trailer\\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\\nstartxref\\n{xref}\\n%%EOF\\n"
    return out.encode("latin-1")
(base / "cover.pdf").write_bytes(pdf(["", "BT /F1 12 Tf 72 720 Td (Hi) Tj ET"]))
try:
    evidence.read(base / "cover.pdf", max_chars=50000)
except Exception:
    pass

# two sequential calculate() calls; the first fans out a join
wb = Workbook(); ws = wb.active; ws.title = "orders"
ws.append(["工单号", "金额"]); ws.append(["A", 10]); ws.append(["A", 11]); ws.append(["B", 20])
wb.save(base / "orders.xlsx")
wb = Workbook(); ws = wb.active; ws.title = "events"
ws.append(["工单号", "事件"]); ws.append(["A", "x"]); ws.append(["A", "y"]); ws.append(["B", "z"])
wb.save(base / "events.xlsx")
first = tables.calculate(["orders.xlsx", "events.xlsx"], "SELECT o.工单号, e.事件 FROM orders o JOIN events e ON o.工单号 = e.工单号", base)
second = tables.calculate(["orders.xlsx"], "SELECT count(*) AS n FROM orders", base)
for _ in range(4): gc.collect()
print(json.dumps({"has_globals": hasattr(tabular, "WORKBOOKS") or hasattr(tabular, "NOTES"), "second_notes": second.get("notes"), "first_notes": first.get("notes")}, ensure_ascii=False))
`, { args: [pythonDir, tablesDir, workbookDir, evidenceDir, dir, tablesDir] })
  assert.ok(!/ResourceWarning/.test(stderr), `unclosed file handles leaked:\n${stderr.slice(-1500)}`)
  const facts = JSON.parse(stdout.trim().split('\n').pop())
  assert.equal(facts.has_globals, false, `tabular must keep workbook aliases and notes per query, not in module globals: ${JSON.stringify(facts)}`)
  assert.deepEqual(facts.second_notes, [], `stale NOTES leaked into the next calculate: ${JSON.stringify(facts.second_notes)}`)
})

test('T28 #13/#25: pythonProcess kills the process group on EPIPE and the recalc cache stays capped', async t => {
  const dir = await tempDir(t)
  const pidFile = path.join(dir, 'grandchild.pid')
  const script = `import subprocess, sys
from pathlib import Path
child = subprocess.Popen(["sleep", "30"])
Path(${JSON.stringify(pidFile)}).write_text(str(child.pid))
sys.exit(0)`
  const settled = await Promise.race([
    pythonProcess({ python: PYTHON, args: ['-c', script], directory: dir, environment: process.env }, 'x'.repeat(10 * 1024 * 1024)).then(() => 'ok', error => `error:${error.code || error.message}`),
    new Promise(resolve => setTimeout(() => resolve('hung'), 8000)),
  ])
  assert.notEqual(settled, 'hung', 'pythonProcess must settle when the child exits early')
  const pid = Number(await fs.readFile(pidFile, 'utf8'))
  t.after(() => { try { process.kill(pid, 'SIGKILL') } catch {} })
  await new Promise(resolve => setTimeout(resolve, 200))
  let alive = true
  try { process.kill(pid, 0) } catch { alive = false }
  assert.equal(alive, false, `the grandchild process ${pid} must be killed when the python process settles`)

  // #13: recalc cache stays <= 20 files after 30 distinct recalcs (fake soffice makes it fast).
  const bin = path.join(dir, 'bin')
  await fs.mkdir(bin, { recursive: true })
  await fs.writeFile(path.join(bin, 'soffice'), `#!/bin/sh
out=""; src=""; prev=""
for a in "$@"; do
  if [ "$prev" = "--outdir" ]; then out="$a"; fi
  prev="$a"; src="$a"
done
tmp="$out/.copy-$$"
cp "$src" "$tmp" && mv -f "$tmp" "$out/$(basename "$src")"
`, { mode: 0o755 })
  const cacheRoot = path.join(dir, 'tmp')
  await fs.mkdir(cacheRoot, { recursive: true })
  const cache = await runPython(`import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from openpyxl import Workbook
import workbook
base = Path(sys.argv[2])
base.mkdir(parents=True, exist_ok=True)
for index in range(30):
    file = base / f"w{index}.xlsx"
    wb = Workbook(); ws = wb.active; ws.append(["n", index]); wb.save(file)
    target = workbook.recalculated(file)
count = len(list((Path(sys.argv[3]) / "sparkaceharness-workbook-recalc").glob("*")))
print(json.dumps({"count": count}))
`, { args: [workbookDir, path.join(dir, 'books'), cacheRoot], env: { TMPDIR: cacheRoot, PATH: `${bin}:/usr/bin:/bin` } })
  assert.ok(cache.count <= 20, `recalc cache grew to ${cache.count} files (cap 20)`)
})
