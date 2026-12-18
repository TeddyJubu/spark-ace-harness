---
name: edge-workbook
display_name: Edit Existing Excel Workbooks
description: "Inspect and modify cells, ranges, rows, and columns in an existing workbook. Query formulas or references, update values and formatting, resize or copy ranges, then save and recalculate in place."
version: 1.0.0
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-inputs: ".xlsx .xlsm"
  sparkaceharness-route-words: "单元格 工作表 sheet 公式 引用 格式 小数 货币 百分比 列宽 行高 清空 删除 复制 粘贴 区域 隐藏 excel xlsx xlsm"
  sparkaceharness-route-english-words: "workbook workbooks cell cells formula formulas reference format decimal currency percentage width height clear copy paste range hidden"
---

# Edit Existing Excel Workbooks

Use native Excel addresses such as B12, A1:Z1, A:Z, and 3:5. Use edge-tables to aggregate by header or produce a new Excel deliverable. Use the workbook tools to inspect and edit existing workbooks. Their number column includes calculated formula values. A direct openpyxl read can return only the formula string.

## Inspect

- Call `skills_op_edge_workbook_view({"file":"<workbook>"})` for each sheet's visibility, used range, last cell, and counts of numbers, text, and formulas.
- Add `"sheet":"<sheet>"` for one sheet, then `"range":"A1:H12"` for individual cells. Formulas are shown alongside their results.

## Query

Call `skills_op_edge_workbook_query({"file":"<workbook>","query":"SELECT SUM(number) FROM cells WHERE sheet = '<sheet>' AND col IN ('A','C')"})`.

- The cells table has a row per populated cell: sheet, address, row, col, col_no (A=1), number (calculated value for formulas), text, formula (NULL for non-formulas), format, and refs (expanded references). The sheets table has a row per sheet with sheet, hidden, last_cell, and related fields.
- Use SUM(number) and COUNT(*) for arithmetic, formula IS NOT NULL to find formulas, and `list_contains(refs, 'A1')` to find references. References omit dollar signs.
- Filter by row or column number, for example `row % <n> = <remainder>` or `col_no BETWEEN 1 AND 26`.

## Edit

Each SQL block in spec is one step. Return sheet, address, and the fields to change:

| Column | Meaning |
|---|---|
| value | New value. NULL clears a cell. A leading = starts a formula. |
| format | Excel number format, e.g. 0.00, 0.00%, #,##0, or currency formats such as [$$-409]#,##0.00 and [$¥-804]#,##0.00. |
| width | Column width in Excel character units. Use a column address such as A:Z. |
| height | Row height in points. Use a row address such as 3:5. |

Set decimal formatting with:

````
skills_op_edge_workbook_edit({"file":"<workbook>","spec":"```sql\nSELECT sheet, address, '0.00' AS format FROM cells WHERE sheet = '<sheet>' AND row = <row>\n```"})
````

- Set widths using `SELECT '<sheet>' AS sheet, 'A:Z' AS address, <width> AS width`.
- Clear cells with `SELECT sheet, address, NULL AS value FROM cells WHERE <condition>`.
- To copy or move values, compute destination addresses in SQL, for example `col || CAST(row + <offset> AS VARCHAR)`. Use ROW_NUMBER() OVER (PARTITION BY col ORDER BY row) to compact gaps.
- For a few edits, a Markdown table with sheet, address, and value is enough.
- Every step in one edit call reads the pre-edit workbook. Make separate calls for dependent edits.
- Check each step's changed cell count and range. Verify the result with query or view.
